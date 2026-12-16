"""Schema migration and recovery acceptance; all profiles and owners are synthetic."""
import copy
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from qa.tests.test_product import site, input_for, calculate
from src.web.storage import Store


def owner(client, store):
    return store.session(client.cookies.get("immunorisk_session"))[0]


def old_draft(client, store):
    old = input_for(client)
    old["contract_hash"] = "f" * 64
    old["values"] = {"Возраст": 0, "Старое поле QA": 12}
    return store.write_draft(owner(client, store), "sepsis", old, 0)


def migration(client, original):
    current = input_for(client)
    current["case_id"] = original["input"]["case_id"]
    current["values"] = {"Возраст": 0, "Шкала Глазго": 12}
    return {"source": copy.deepcopy(original["input"]), "input": current, "expected_version": original["version"]}


def test_migration_archives_exact_original_and_keeps_zero(site):
    app, client, _ = site
    saved = old_draft(client, app.state.store)
    response = client.post("/api/v1/drafts/sepsis/migrate", json=migration(client, saved))
    assert response.status_code == 200, response.text
    assert response.json()["version"] == 2
    assert response.json()["input"]["values"] == {"Возраст": 0, "Шкала Глазго": 12}
    archives = client.get("/api/v1/drafts/sepsis/archives").json()
    assert len(archives) == 1 and archives[0]["input"] == saved["input"]
    archive_export = f"/api/v1/drafts/sepsis/archives/{archives[0]['id']}/export"
    exported = client.get(archive_export)
    assert exported.json() == archives[0]
    assert "attachment" in exported.headers["content-disposition"]
    current = input_for(client)
    uploaded = client.post("/api/v1/imports/upload", files={"file": ("original.json", exported.content)}).json()
    imported = client.post("/api/v1/imports/select", json={"upload_id": uploaded["upload_id"], "row_index": 0,
        "cohort": "sepsis", "contract_hash": current["contract_hash"], "mapping": {"Старое поле QA": "Шкала Глазго"}})
    assert imported.status_code == 200, imported.text
    assert imported.json()["values"] == {"Возраст": 0, "Шкала Глазго": 12}
    reopened = Store(app.state.store.directory)
    assert reopened.draft_archives(owner(client, reopened), "sepsis") == archives
    with TestClient(app) as other:
        other.post("/api/v1/auth/demo")
        assert other.get("/api/v1/drafts/sepsis/archives").json() == []
        assert other.get(archive_export).status_code == 404


@pytest.mark.parametrize("change,expected", [("version", 409), ("hash", 409), ("unknown", 422), ("cohort", 422)])
def test_invalid_migration_never_changes_original_or_creates_archive(site, change, expected):
    app, client, _ = site
    original = old_draft(client, app.state.store)
    data = migration(client, original)
    if change == "version": data["expected_version"] = 0
    elif change == "hash": data["input"]["contract_hash"] = "c" * 64
    elif change == "unknown": data["input"]["values"]["Unknown QA"] = 42
    else: data["source"]["cohort"] = "ihd"
    assert client.post("/api/v1/drafts/sepsis/migrate", json=data).status_code == expected
    assert client.get("/api/v1/drafts/sepsis").json() == original
    assert client.get("/api/v1/drafts/sepsis/archives").json() == []


def test_migration_is_atomic_when_draft_update_fails(site):
    app, client, _ = site
    original = old_draft(client, app.state.store)
    with app.state.store.connect() as db:
        db.execute("CREATE TRIGGER qa_fail BEFORE UPDATE ON drafts BEGIN SELECT RAISE(ABORT, 'QA storage fault'); END")
    assert client.post("/api/v1/drafts/sepsis/migrate", json=migration(client, original)).status_code == 503
    assert client.get("/api/v1/drafts/sepsis").json() == original
    assert client.get("/api/v1/drafts/sepsis/archives").json() == []


def test_migrating_snapshot_copy_archives_both_source_and_previous_draft(site):
    app, client, _ = site
    saved = old_draft(client, app.state.store)
    data = migration(client, saved)
    data["source"] = copy.deepcopy(data["source"])
    data["source"]["values"]["Возраст"] = 35
    assert client.post("/api/v1/drafts/sepsis/migrate", json=data).status_code == 200
    archives = client.get("/api/v1/drafts/sepsis/archives").json()
    assert len(archives) == 2
    assert sorted(item["input"]["values"]["Возраст"] for item in archives) == [0, 35]


def test_lost_response_recovers_saved_result_without_inference(site, monkeypatch):
    app, client, _ = site
    record = calculate(client, input_for(client), "qa-lost-response")
    monkeypatch.setattr("src.web.app.calculate", lambda *args: pytest.fail("Recovery must not infer"))
    for method, url in ((client.get, "/api/v1/operations/qa-lost-response"), (client.post, "/api/v1/operations/qa-lost-response/retry")):
        result = method(url).json()
        assert result["status"] == "saved" and result["calculation"]["analysis"] == record
    assert len(client.get("/api/v1/analyses").json()["items"]) == 1
    with TestClient(app) as other:
        other.headers["x-csrf-token"] = other.post("/api/v1/auth/demo").json()["csrf_token"]
        assert other.get("/api/v1/operations/qa-lost-response").json() == {"status": "not_found", "calculation": None}
        assert other.post("/api/v1/operations/qa-lost-response/retry").json()["status"] == "not_found"
    with TestClient(app) as anonymous:
        assert anonymous.get("/api/v1/operations/qa-lost-response").status_code == 401


def pending(client, store, monkeypatch):
    original = store._save_analysis
    monkeypatch.setattr(store, "_save_analysis", lambda *args: (_ for _ in ()).throw(sqlite3.OperationalError("QA disk unavailable")))
    response = client.post("/api/v1/analyses", json=input_for(client), headers={"idempotency-key": "qa-pending"})
    assert response.status_code == 200 and response.json()["persistence"] == "pending_retry"
    monkeypatch.setattr(store, "_save_analysis", original)
    return response.json()


def test_pending_recovery_survives_store_restart_and_concurrent_retry(site, monkeypatch):
    app, client, _ = site
    calculation = pending(client, app.state.store, monkeypatch)
    restarted = Store(app.state.store.directory)
    who = owner(client, restarted)
    assert restarted.recover_operation(who, "analysis", "qa-pending")["calculation"] == calculation
    monkeypatch.setattr("src.web.app.calculate", lambda *args: pytest.fail("Recovery must not infer"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: restarted.recover_operation(who, "analysis", "qa-pending", retry=True), range(4)))
    assert {result["calculation"]["calculation_id"] for result in results} == {calculation["calculation_id"]}
    assert all(result["status"] == "saved" for result in results)
    assert len(client.get("/api/v1/analyses").json()["items"]) == 1
    assert client.post("/api/v1/operations/qa-pending/retry", headers={"x-csrf-token": "wrong"}).status_code == 403


def test_expired_pending_recovery_never_recalculates(site, monkeypatch):
    app, client, _ = site
    pending(client, app.state.store, monkeypatch)
    journal = next(app.state.store.journals.glob("*.json"))
    payload = json.loads(journal.read_text(encoding="utf-8"))
    payload["retry_until"] = time.time() - 1
    journal.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr("src.web.app.calculate", lambda *args: pytest.fail("Expired recovery must not infer"))
    assert client.get("/api/v1/operations/qa-pending").status_code == 410
    assert client.post("/api/v1/operations/qa-pending/retry").status_code == 410
    assert client.get("/api/v1/analyses").json()["items"] == []


def test_scenario_recovery_uses_its_original_route(site):
    _, client, _ = site
    data = input_for(client)
    baseline = calculate(client, data)
    preview = client.post(f"/api/v1/analyses/{baseline['id']}/scenarios/preview", json={"input": data}).json()
    result = client.post(f"/api/v1/analyses/{baseline['id']}/scenarios", json={"preview_id": preview["preview_id"]}, headers={"idempotency-key": "qa-scenario-recovery"}).json()
    assert client.get("/api/v1/operations/qa-scenario-recovery").json()["status"] == "not_found"
    recovered = client.get("/api/v1/operations/qa-scenario-recovery", params={"kind": "scenario", "parent_id": baseline["id"]}).json()
    assert recovered["calculation"] == result
    assert client.get("/api/v1/operations/qa-scenario-recovery", params={"kind": "scenario"}).status_code == 422
