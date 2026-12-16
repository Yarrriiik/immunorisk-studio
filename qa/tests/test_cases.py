"""Multiple case drafts, backward compatibility and concurrent writes; synthetic only."""
import copy
import json
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
from qa.tests.test_product import site, input_for
from src.web.storage import Store, encode
from src.web.domain import utcnow


def create(client, inp, version, identifier="a"*32):
    return client.post("/api/v1/cases", json={"id": identifier, "input": inp, "expected_version": version})


def select(client, identifier, version, cohort="sepsis"):
    return client.post(f"/api/v1/cases/{identifier}/select", params={"cohort": cohort}, json={"expected_version": version})


def test_existing_database_gains_one_case_without_changing_original_or_version(site):
    app, client, _ = site
    inp = input_for(client)
    inp["values"] = {"Возраст": 0, "Незавершённый QA": "bad"}
    inp["contract_hash"] = "f"*64
    owner = app.state.store.session(client.cookies.get("immunorisk_session"))[0]
    with app.state.store.connect() as db:
        db.execute("INSERT INTO drafts VALUES(?,?,?,?,?)", (owner, "sepsis", 12, encode(inp), utcnow()))
    first = client.get("/api/v1/cases", params={"cohort": "sepsis"}).json()
    assert len(first["items"]) == 1
    draft = client.get("/api/v1/drafts/sepsis").json()
    assert draft["input"] == inp and draft["version"] == 12 and draft["id"] == first["active_id"]
    assert client.get(f"/api/v1/cases/{draft['id']}").json()["input"] == inp
    assert client.get("/api/v1/cases", params={"cohort": "sepsis"}).json() == first


def test_switching_preserves_independent_incomplete_inputs_and_zero(site):
    _, client, _ = site
    a = input_for(client); a["case_id"] = "QA-A"; a["values"] = {"Возраст": 0}
    saved_a = create(client, a, 0).json()
    b = copy.deepcopy(a); b["case_id"] = "QA-B"; b["values"] = {"Возраст": "", "Шкала Глазго": "bad"}; b["reference"] = {"sofa": None}
    saved_b = create(client, b, saved_a["version"], "b"*32).json()
    assert saved_b["version"] == 2
    back = select(client, saved_a["id"], saved_b["version"]).json()
    assert back["input"] == a and back["version"] == 3
    assert client.get(f"/api/v1/cases/{saved_b['id']}").json()["input"] == b
    a["values"]["Возраст"] = "35"
    client.put("/api/v1/drafts/sepsis", json={"input": a, "expected_version": 3})
    assert client.get(f"/api/v1/cases/{saved_a['id']}").json()["input"] == a
    again = select(client, saved_b["id"], 4).json()
    assert again["input"] == b
    assert client.get("/api/v1/analyses").json()["items"] == []


def test_stale_tab_cannot_overwrite_a_different_selected_case(site):
    _, client, _ = site
    a = input_for(client); a["case_id"] = "QA-A"
    first = create(client, a, 0).json()
    b = copy.deepcopy(a); b["case_id"] = "QA-B"
    second = create(client, b, 1, "b"*32).json()
    a["values"]["Возраст"] = 88
    assert client.put("/api/v1/drafts/sepsis", json={"input": a, "expected_version": first["version"]}).status_code == 409
    assert select(client, first["id"], first["version"]).status_code == 409
    assert create(client, a, first["version"], "c"*32).status_code == 409
    assert client.get("/api/v1/drafts/sepsis").json() == second
    assert len(client.get("/api/v1/cases", params={"cohort": "sepsis"}).json()["items"]) == 2


def test_case_ownership_cohort_and_csrf_are_enforced(site):
    app, client, _ = site
    saved = create(client, input_for(client), 0).json()
    assert select(client, saved["id"], 0, "ihd").status_code == 404
    assert client.post(f"/api/v1/cases/{saved['id']}/select?cohort=sepsis", json={"expected_version": 1}, headers={"x-csrf-token": "wrong"}).status_code == 403
    with TestClient(app) as other:
        other.headers["x-csrf-token"] = other.post("/api/v1/auth/demo").json()["csrf_token"]
        assert other.get("/api/v1/cases?cohort=sepsis").json()["items"] == []
        assert other.get(f"/api/v1/cases/{saved['id']}").status_code == 404
        assert select(other, saved["id"], 0).status_code == 404
    with TestClient(app) as anonymous:
        assert anonymous.get("/api/v1/cases?cohort=sepsis").status_code == 401
        assert anonymous.get(f"/api/v1/cases/{saved['id']}").status_code == 401


def test_creation_retry_is_idempotent_and_does_not_reselect_another_case(site):
    _, client, _ = site
    inp = input_for(client)
    first = create(client, inp, 0).json()
    assert create(client, inp, 0).json() == first
    second = create(client, inp, 1, "b"*32).json()
    assert create(client, inp, 0).status_code == 409
    assert client.get("/api/v1/drafts/sepsis").json() == second


def test_search_pagination_and_direction_keep_cases_separate(site):
    _, client, _ = site
    inp = input_for(client)
    for index in range(5):
        inp["case_id"] = f"ТЕСТ-Ёлка-{index}"
        assert create(client, inp, index, f"{index+1:032x}").status_code == 200
    page = client.get("/api/v1/cases?cohort=sepsis&q=тест-ёлка&limit=2").json()
    ids = [item["id"] for item in page["items"]]
    while page["next_cursor"]:
        page = client.get("/api/v1/cases", params={"cohort": "sepsis", "q": "тест-ёлка", "limit": 2, "cursor": page["next_cursor"]}).json()
        ids.extend(item["id"] for item in page["items"])
    assert len(ids) == len(set(ids)) == 5
    assert client.get("/api/v1/cases?cohort=ihd").json()["items"] == []
    assert client.get("/api/v1/cases?cohort=sepsis&q=%25").json()["items"] == []
    assert client.get("/api/v1/cases?cohort=sepsis&cursor=broken").status_code == 422


def test_switch_failure_rolls_back_active_selection_and_all_inputs(site):
    app, client, _ = site
    a = create(client, input_for(client), 0).json()
    b = create(client, input_for(client), 1, "b"*32).json()
    before = client.get("/api/v1/cases?cohort=sepsis").json()
    with app.state.store.connect() as db:
        db.execute("CREATE TRIGGER qa_fail BEFORE UPDATE ON drafts BEGIN SELECT RAISE(ABORT, 'QA storage fault'); END")
    assert select(client, a["id"], 2).status_code == 503
    assert client.get("/api/v1/drafts/sepsis").json() == b
    assert client.get("/api/v1/cases?cohort=sepsis").json() == before


def test_migration_updates_only_selected_case_and_keeps_other_originals(site):
    app, client, _ = site
    current = input_for(client)
    a = create(client, current, 0).json()
    old = copy.deepcopy(current); old["contract_hash"] = "f"*64; old["values"] = {"Возраст": 0, "Старое QA": 9}
    b = create(client, old, 1, "b"*32).json()
    migrated = client.post("/api/v1/drafts/sepsis/migrate", json={"source": old, "input": current, "expected_version": 2}).json()
    assert migrated["id"] == b["id"]
    assert client.get(f"/api/v1/cases/{a['id']}").json()["input"] == current
    assert client.get(f"/api/v1/cases/{b['id']}").json()["input"] == current
    assert client.get("/api/v1/drafts/sepsis/archives").json()[0]["input"] == old
    store = Store(app.state.store.directory)
    owner = store.session(client.cookies.get("immunorisk_session"))[0]
    assert store.draft(owner, "sepsis") == migrated


def test_concurrent_same_version_creations_have_one_winner(site):
    app, client, _ = site
    store = app.state.store
    owner = store.session(client.cookies.get("immunorisk_session"))[0]
    inp = input_for(client)
    def run(index):
        try:
            return store.create_case(owner, "sepsis", f"{index:032x}", inp, 0)
        except Exception as cause:
            assert cause.status == 409
            return None
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, range(1, 5)))
    assert sum(result is not None for result in results) == 1
    assert len(store.cases(owner, "sepsis", "", None, 20)["items"]) == 1
