"""Acceptance tests use public synthetic data and the real four model artifacts."""
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from auth_service import hash_password
from src.predict import predict_df
from src.web.app import create_app
from src.web.domain import ROOT, Problem, digest
from src.web.importing import parse_file, parse_text
from src.web.storage import Store


@pytest.fixture
def web(tmp_path):
    app = create_app(runtime=tmp_path / "web", users_file=tmp_path / "users.json")
    client = TestClient(app)
    session = client.post("/api/v1/auth/demo").json()
    client.headers["x-csrf-token"] = session["csrf_token"]
    return app, client


def example(client, cohort="sepsis"):
    return client.get("/api/v1/examples", params={"cohort": cohort}).json()[0]["input"]


def run(client, inp, key="calculation"):
    response = client.post("/api/v1/analyses", json=inp, headers={"idempotency-key": key})
    assert response.status_code == 200, response.text
    assert response.json()["persistence"] == "saved"
    return response.json()["analysis"]


@pytest.mark.parametrize("cohort", ["sepsis", "peritonitis", "ihd", "il2_postcovid"])
def test_real_inference_parity_and_exports(web, cohort):
    app, client = web
    inp = example(client, cohort)
    record = run(client, inp)
    prediction = record["snapshot"]["prediction"]
    expected = predict_df(cohort, pd.DataFrame([inp["values"]]))
    if expected["task"] == "regression":
        assert prediction["value"] == pytest.approx(expected["pred"][0])
    elif expected["task"] == "classification":
        assert prediction["positive_probability"] == pytest.approx(expected["proba"][0])
        assert prediction["threshold"] == expected["best_thr"]
    else:
        assert [p["probability"] for p in prediction["probabilities"]] == pytest.approx(expected["proba"][0])
    assert client.get(f"/api/v1/analyses/{record['id']}").json() == record
    for format in ("json", "csv", "pdf"):
        response = client.get(f"/api/v1/analyses/{record['id']}/export", params={"format": format})
        assert response.status_code == 200 and len(response.content)>100
        if format == "pdf":
            assert response.content.startswith(b"%PDF")
        if format == "json":
            assert response.json()["analysis"] == record


def test_canonical_validation_zero_missing_and_unknown(web):
    app, client = web
    inp = example(client)
    first = next(iter(inp["values"]))
    inp["values"] = {first: "0"}
    validation = client.post("/api/v1/inputs/validate", json=inp).json()
    assert validation["valid"] and validation["filled_count"] == 1
    assert validation["normalized_input"]["values"][first] == 0
    inp["values"] = {first: "  "}
    assert not client.post("/api/v1/inputs/validate", json=inp).json()["valid"]
    for value in ("nan", "inf", "1e999", "abc"):
        inp["values"] = {first: value}
        assert not client.post("/api/v1/inputs/validate", json=inp).json()["valid"]
    inp["values"] = {first: "2,5", "unmapped_short_alias": "52"}
    validation = client.post("/api/v1/inputs/validate", json=inp).json()
    assert not validation["valid"]
    assert validation["normalized_input"]["values"][first] == 2.5
    assert client.post("/api/v1/analyses", json=inp, headers={"idempotency-key": "invalid"}).status_code == 422


def test_idempotency_is_durable_and_conflicts(web, tmp_path):
    app, client = web
    inp = example(client)
    original = run(client, inp)
    assert run(client, inp) == original
    inp["case_id"] = "OTHER"
    assert client.post("/api/v1/analyses", json=inp, headers={"idempotency-key": "calculation"}).status_code == 409
    restored = TestClient(create_app(runtime=app.state.store.directory))
    restored.cookies.update(client.cookies)
    assert restored.get(f"/api/v1/analyses/{original['id']}").json() == original


def test_owner_isolation_csrf_and_origin(web):
    app, client = web
    original = run(client, example(client))
    other = TestClient(app)
    session = other.post("/api/v1/auth/demo").json()
    other.headers["x-csrf-token"] = session["csrf_token"]
    assert other.get(f"/api/v1/analyses/{original['id']}").status_code == 404
    assert other.get("/api/v1/analyses").json()["items"] == []
    assert other.post("/api/v1/analyses", json=example(client), headers={"origin": "https://evil.example", "idempotency-key": "x"}).status_code == 403
    client.headers.pop("x-csrf-token")
    assert client.post("/api/v1/auth/logout").status_code == 403


def test_scenario_snapshot_save_without_reinference(web, monkeypatch):
    app, client = web
    inp = example(client)
    parent = run(client, inp)
    inp["values"][next(iter(inp["values"]))] += 1
    response = client.post(f"/api/v1/analyses/{parent['id']}/scenarios/preview", json={"input": inp})
    assert response.status_code == 200
    preview = response.json()
    assert len(preview["changed_features"]) == 1
    def fail(*args, **kwargs):
        raise AssertionError("History, save and export must never run inference")
    monkeypatch.setattr("src.web.app.calculate", fail)
    saved = client.post(f"/api/v1/analyses/{parent['id']}/scenarios", json={"preview_id": preview["preview_id"]}, headers={"idempotency-key": "save"}).json()["analysis"]
    assert saved["snapshot"] == preview["snapshot"]
    package = client.get(f"/api/v1/analyses/{saved['id']}/export").json()
    assert package["parent"] == parent and package["analysis"] == saved
    assert client.get("/api/v1/analyses").json()["items"]


def test_model_change_prevents_scenario(web, monkeypatch):
    app, client = web
    inp = example(client)
    parent = run(client, inp)
    from src.web import domain
    original = domain.identity
    monkeypatch.setattr(domain, "identity", lambda *args: {**original(*args), "id": "new-model"})
    assert client.post(f"/api/v1/analyses/{parent['id']}/scenarios/preview", json={"input": inp}).status_code == 409


def test_draft_cas_and_per_cohort_restore(web):
    app, client = web
    inp = example(client)
    assert client.get("/api/v1/drafts/sepsis").status_code == 404
    response = client.put("/api/v1/drafts/sepsis", json={"input": inp, "expected_version": 0})
    assert response.json()["version"] == 1
    assert client.put("/api/v1/drafts/sepsis", json={"input": inp, "expected_version": 0}).status_code == 409
    assert client.get("/api/v1/drafts/sepsis").json()["input"] == inp
    assert client.get("/api/v1/drafts/ihd").status_code == 404


def test_import_selection_conflicts_duplicates_and_size(web):
    app, client = web
    inp = example(client)
    name = next(iter(inp["values"]))
    content = f'{name};unknown\n0;2\n3,5;8\n'.encode("utf-8-sig")
    uploaded = client.post("/api/v1/imports/upload", files={"file": ("demo.csv", content)}).json()
    request = {"upload_id": uploaded["upload_id"], "cohort": "sepsis", "contract_hash": inp["contract_hash"], "sheet": "Данные", "row_index": 1}
    response = client.post("/api/v1/imports/select", json=request)
    assert response.json()["values"][name] == 3.5
    assert response.json()["unrecognized_columns"] == ["unknown"]
    request["mapping"] = {"unknown": name}
    assert any(i["code"]=="mapping_conflict" for i in client.post("/api/v1/imports/select", json=request).json()["issues"])
    response = client.post("/api/v1/imports/preview", json={"source": "json", "cohort": "sepsis", "contract_hash": inp["contract_hash"], "content": '{"Возраст":1,"Возраст":2}'})
    assert response.status_code == 422
    assert client.post("/api/v1/imports/upload", files={"file": ("huge.csv", b"x"*2_100_001)}).status_code == 413


def test_legacy_login_does_not_change_source_and_errors_do_not_echo_secrets(tmp_path):
    users = tmp_path / "users.json"
    users.write_text(json.dumps({"scientist": {"password_hash": hash_password("correct-password"), "full_name": "Исследователь", "history": [{"private": "old"}]}}, ensure_ascii=False), encoding="utf-8")
    original = users.read_bytes()
    client = TestClient(create_app(runtime=tmp_path / "web", users_file=users))
    response = client.post("/api/v1/auth/login", json={"username": "scientist", "password": "correct-password"})
    assert response.status_code == 200 and "password" not in response.text
    assert users.read_bytes() == original
    assert client.get("/api/v1/analyses").json()["items"] == []
    response = client.post("/api/v1/auth/login", json={"username": "scientist", "password": "secret-invalid", "extra": True})
    assert response.status_code == 422 and "secret-invalid" not in response.text


def test_recovery_reuses_calculation_and_concurrent_keys(tmp_path, monkeypatch):
    store = Store(tmp_path)
    analysis = {"id": "fixed", "kind": "baseline", "parent_id": None, "snapshot": {"input": {"cohort": "sepsis"}, "created_at": "2026-01-01T00:00:00+00:00"}}
    calls = []
    def build():
        calls.append(True)
        return analysis
    original = store._save_analysis
    monkeypatch.setattr(store, "_save_analysis", lambda *args: (_ for _ in ()).throw(sqlite3.OperationalError("disk full")))
    pending = store.operation("owner", "analysis", "key", {}, build)
    assert pending["persistence"] == "pending_retry"
    monkeypatch.setattr(store, "_save_analysis", original)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: store.operation("owner", "analysis", "key", {}, build), range(4)))
    assert len(calls) == 1
    assert all(r["analysis"] == analysis for r in results)
    assert not list(store.journals.glob("*.json"))


def test_xlsx_preview_formula_and_owner_isolation(web):
    from io import BytesIO
    from openpyxl import Workbook
    app, client = web
    inp = example(client)
    book = Workbook()
    sheet = book.active
    sheet.title = "Исследование"
    sheet.append(["Возраст", "Шкала Глазго"])
    sheet.append([0, 12])
    sheet.append(["=1+1", 14])
    stream = BytesIO(); book.save(stream)
    uploaded = client.post("/api/v1/imports/upload", files={"file": ("synthetic.xlsx", stream.getvalue())}).json()
    request = {"upload_id": uploaded["upload_id"], "cohort": "sepsis", "contract_hash": inp["contract_hash"], "sheet": "Исследование", "row_index": 0}
    assert client.post("/api/v1/imports/select", json=request).json()["values"]["Возраст"] == 0
    request["row_index"] = 1
    assert any(i["code"]=="invalid_cell" for i in client.post("/api/v1/imports/select", json=request).json()["issues"])
    other = TestClient(app)
    other.headers["x-csrf-token"] = other.post("/api/v1/auth/demo").json()["csrf_token"]
    assert other.post("/api/v1/imports/select", json=request).status_code == 404


def test_expired_preview_and_mismatched_case_cannot_be_saved(web):
    import time
    app, client = web
    inp = example(client)
    parent = run(client, inp)
    inp["case_id"] = "different-case"
    assert client.post(f"/api/v1/analyses/{parent['id']}/scenarios/preview", json={"input": inp}).status_code == 409
    inp["case_id"] = parent["snapshot"]["input"]["case_id"]
    preview = client.post(f"/api/v1/analyses/{parent['id']}/scenarios/preview", json={"input": inp}).json()
    with app.state.store.connect() as db:
        db.execute("UPDATE documents SET expires=? WHERE id=?", (time.time()-1, preview["preview_id"]))
    assert client.post(f"/api/v1/analyses/{parent['id']}/scenarios", json={"preview_id": preview["preview_id"]}, headers={"idempotency-key": "expired"}).status_code == 410


def test_history_filters_and_cursor(web):
    app, client = web
    a = run(client, example(client), "first")
    b = run(client, example(client,"ihd"), "second")
    page = client.get("/api/v1/analyses?limit=1").json()
    assert page["items"][0] == b and page["next_cursor"]
    page = client.get("/api/v1/analyses", params={"limit": 1, "cursor": page["next_cursor"]}).json()
    assert page["items"] == [a] and page["next_cursor"] is None
    assert client.get("/api/v1/analyses?cohort=sepsis&q=DEMO").json()["items"] == [a]
    assert client.get("/api/v1/analyses?start=2026-01-01").status_code == 422


def test_profile_is_web_owned_and_persists_across_login(tmp_path):
    users = tmp_path / "users.json"
    users.write_text(json.dumps({"a": {"password_hash": hash_password("password"), "full_name": "Original"}}), encoding="utf-8")
    original = users.read_bytes()
    client = TestClient(create_app(runtime=tmp_path / "web", users_file=users))
    session = client.post("/api/v1/auth/login", json={"username": "a", "password": "password"}).json()
    client.headers["x-csrf-token"] = session["csrf_token"]
    response = client.patch("/api/v1/profile", json={"display_name": "Updated", "specialization": "Research"})
    assert response.status_code == 200
    client.post("/api/v1/auth/logout")
    session = client.post("/api/v1/auth/login", json={"username": "a", "password": "password"}).json()
    assert session["user"]["display_name"] == "Updated" and users.read_bytes() == original


def test_csv_export_cannot_start_excel_formula(web):
    app, client = web
    inp = example(client); inp["case_id"] = "=HYPERLINK(\"malicious\")"
    record = run(client, inp)
    import csv, io
    content = client.get(f"/api/v1/analyses/{record['id']}/export?format=csv").content.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(content)))
    assert all(row[2].startswith("'=") for row in rows[1:])


def test_boolean_values_and_contract_changes_rejected(web):
    app, client = web
    inp = example(client)
    inp["contract_hash"] = "f"*64
    assert client.post("/api/v1/inputs/validate", json=inp).status_code == 409
    inp = example(client); inp["values"]["Возраст"] = True
    assert client.post("/api/v1/inputs/validate", json=inp).status_code == 422

@pytest.mark.parametrize("blank", ["", ";", "  ;  "])
def test_import_counts_empty_records_without_substituting_next_case(web, blank):
    _, client = web
    payload = dict(source="text", cohort="sepsis", contract_hash=example(client)["contract_hash"],
                   content=f"Возраст;Шкала Глазго\n11;2\n{blank}\n33;4\n")
    url = "/api/v1/imports/preview"
    empty = client.post(url, json=dict(payload, row_index=1))
    assert empty.status_code == 422 and empty.json()["code"] == "empty_row"
    third = client.post(url, json=dict(payload, row_index=2)).json()
    assert third["record_count"] == 3 and third["values"]["Возраст"] == 33


def test_import_xlsx_gap_and_zero(web):
    from io import BytesIO
    from openpyxl import Workbook

    _, client = web
    book = Workbook()
    book.active["A1"] = "Возраст"
    book.active["A2"] = 0
    book.active["A4"] = 33
    buf = BytesIO()
    book.save(buf)
    upload = client.post("/api/v1/imports/upload", files={"file": ("sample.xlsx", buf.getvalue())}).json()
    assert upload["sheets"][0]["row_count"] == 3
    def select(index):
        return client.post("/api/v1/imports/select", json=dict(upload_id=upload["upload_id"],
            cohort="sepsis", contract_hash=example(client)["contract_hash"], row_index=index))
    assert select(0).json()["values"] == {"Возраст": 0}
    assert select(1).json()["code"] == "empty_row"
    assert select(2).json()["values"] == {"Возраст": 33}


@pytest.mark.parametrize("content", [
    "Возраст: 0,0001\nHGB Гемоглобин: 8,1789",
    "Возраст;HGB Гемоглобин\n0,0001;8,1789",
    'Возраст,HGB Гемоглобин\n"0,0001","8,1789"',
    "Возраст\tHGB Гемоглобин\n0,0001\t8,1789",
])
def test_precise_import_formats(web, content):
    _, client = web
    response = client.post("/api/v1/imports/preview", json=dict(source="text", cohort="sepsis",
        contract_hash=example(client)["contract_hash"], content=content))
    assert response.json()["values"] == {"Возраст": 0.0001, "HGB Гемоглобин": 8.1789}


def test_pasted_mapping_and_empty_hint(web):
    _, client = web
    body = dict(cohort="sepsis", contract_hash=example(client)["contract_hash"], source="text", content="Лет: 4,03")
    url = "/api/v1/imports/preview"
    errors = client.post(url, json=body).json()["issues"]
    assert any("хотя бы один признак" in i["message"] for i in errors)
    mapped = client.post(url, json=dict(body, mapping={"Лет": "Возраст"})).json()
    assert mapped["values"] == {"Возраст": 4.03}


@pytest.mark.parametrize("delimiter, label", [
    (",", 'Комментарий; "А"'),
    (";", "Показатель, ед."),
    (",", "Текст\tс отступом"),
])
def test_quoted_header_does_not_change_delimiter(delimiter, label):
    quoted = label.replace('"', '""')
    text = f'Возраст{delimiter}"{quoted}"\n5{delimiter}"6,25"'
    assert parse_text(text, "text") == [{"Возраст": "5", label: "6,25"}]


@pytest.mark.parametrize("cohort", ["sepsis", "peritonitis", "ihd", "il2_postcovid"])
def test_distributed_csv_example_uses_model_feature_order(cohort):
    file = ROOT / "templates" / f"{cohort}_example.csv"
    row = parse_file(file.name, file.read_bytes())["Данные"][0]
    meta = json.loads((ROOT / "artifacts" / cohort / "meta.json").read_text(encoding="utf-8"))
    assert list(row) == meta["features"]


@pytest.mark.parametrize("retry", [False, True])
def test_journal_cleanup_failure_does_not_hide_committed_analysis(tmp_path, monkeypatch, retry):
    store = Store(tmp_path)
    analysis = {"id": "test", "kind": "baseline", "parent_id": None,
                "snapshot": {"input": {"cohort": "sepsis"}, "created_at": "2026-01-01T00:00:00+00:00"}}
    args = ("owner", "analysis", "key")
    if retry:
        def fail_save(*args):
            raise sqlite3.OperationalError("disk full")
        with monkeypatch.context() as patch:
            patch.setattr(store, "_save_analysis", fail_save)
            assert store.operation(*args, {}, lambda: analysis)["persistence"] == "pending_retry"

    def busy_file(*args, **kwargs):
        raise PermissionError("file in use")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", busy_file)
        if retry:
            result = store.recover_operation(*args, retry=True)["calculation"]
        else:
            result = store.operation(*args, {}, lambda: analysis)
        assert result["persistence"] == "saved"
        assert store.get("owner", "analysis", analysis["id"]) == analysis
    assert store.recover_operation(*args)["calculation"] == result
    assert not list(store.journals.glob("*.json"))


@pytest.mark.parametrize("missing", ["minimal", "extended", "both"])
def test_optional_demo_files_do_not_block_manual_input_or_history(web, tmp_path, monkeypatch, missing):
    _, client = web
    inp = example(client)
    directory = tmp_path / "demo_cases"
    directory.mkdir()
    if missing != "both":
        other = "minimal" if missing == "extended" else "extended"
        filename = f"sepsis_{other}.json"
        (directory / filename).write_bytes((ROOT / "demo_cases" / filename).read_bytes())
    else:
        (directory / "sepsis_minimal.json").write_text("{}", encoding="utf-8")
        (directory / "sepsis_extended.json").write_text("invalid", encoding="utf-8")
    monkeypatch.setattr("src.web.app.ROOT", tmp_path)
    examples = client.get("/api/v1/examples?cohort=sepsis").json()
    assert [item["variant"] for item in examples] == ([] if missing == "both" else [other])
    inp.update(case_id="MANUAL", values={"Возраст": 45})
    result = run(client, inp)
    assert result["snapshot"]["quality"]["profile_total_count"] == 8
    assert client.get("/api/v1/analyses").json()["items"][0]["id"] == result["id"]
    assert client.get(f"/api/v1/analyses/{result['id']}/export?format=pdf").content.startswith(b"%PDF")


@pytest.mark.parametrize("cohort,field,value", [
    ("sepsis", "Возраст", -1), ("sepsis", "Возраст.1", -1), ("ihd", "age", -1),
    ("il2_postcovid", "лет", -1), ("sepsis", "Шкала Глазго", 8.5),
    ("sepsis", "HCT Гематокрит.1", 101), ("ihd", "гематокрит.2", -1),
    ("peritonitis", "CD3+CD4+", 101), ("il2_postcovid", "NK CD8+_2", 101),
    ("sepsis", "Шкала Глазго.1", 16), ("peritonitis", "Количество операций", 0.5),
    ("peritonitis", "Продолжительность ИВЛ (Ч.)", -1), ("ihd", "Возраст старше 75 лет", 50),
    ("il2_postcovid", "Лимфоциты, %_2", 101), ("ihd", "Mon+Tromb%_1", -1),
])
def test_indicator_validation_everywhere(web, cohort, field, value):
    from src.predict import InputDataError
    _, client = web
    inp = example(client, cohort)
    parent = run(client, inp)
    inp["values"][field] = value
    with pytest.raises(InputDataError):
        predict_df(cohort, pd.DataFrame([inp["values"]]))
    responses = [
        client.post("/api/v1/inputs/validate", json=inp),
        client.post("/api/v1/imports/preview", json=dict(source="text", cohort=cohort,
                    contract_hash=inp["contract_hash"], content=f"{field}: {value}")),
        client.post("/api/v1/analyses", json=inp, headers={"idempotency-key": "invalid"}),
        client.post(f"/api/v1/analyses/{parent['id']}/scenarios/preview", json={"input": inp}),
    ]
    assert [r.status_code for r in responses] == [200, 200, 422, 422]
    for response in responses:
        assert any(i["field"] == field and i["code"] == "invalid_value" for i in response.json()["issues"])


def test_duplicate_age_conflict_and_snapshot_units(web):
    _, client = web
    inp = example(client)
    inp["values"] = {"Возраст": "0,5", "age": 2, "Возраст.1": 10}
    check = client.post("/api/v1/inputs/validate", json=inp).json()
    assert not check["valid"] and check["issues"][0]["code"] == "alias_conflict"
    inp["values"]["age"] = 0.5
    record = run(client, inp)
    assert record["snapshot"]["quality"]["units"] == dict.fromkeys(inp["values"], "лет")


def test_export_units_coverage_and_legacy_snapshot(web):
    import csv
    import io
    from src.web.exporting import export, difference_text, percent
    _, client = web
    record = run(client, example(client))
    def rows():
        data, _ = export(record, None, "csv")
        return {r["name"]: r for r in csv.DictReader(io.StringIO(data.decode("utf-8-sig")))}
    content = rows()
    assert content["Возраст"]["unit"] == "лет"
    assert content["Шкала Глазго"]["unit"] == "баллы"
    assert content["HGB Гемоглобин"]["unit"] == ""
    assert content["HCT Гематокрит"]["unit"] == "%"
    assert {r["filled_count"] for r in content.values()} == {"8"}
    assert {r["total_count"] for r in content.values()} == {"74"}
    record["snapshot"]["quality"].pop("units")
    assert rows()["Возраст"]["unit"] == ""
    assert rows()["HCT Гематокрит"]["unit"] == ""
    assert export(record, None, "pdf")[0].startswith(b"%PDF")
    base = record["snapshot"]["prediction"]
    assert difference_text(base, dict(base, value=6.005179234)) == "-0,33 балла"
    assert percent(0.9999999) == ">99,99%" and percent(0.0000001) == "<0,01%"
    binary = dict(task="classification", positive_probability=0.1)
    assert difference_text(binary, dict(binary, positive_probability=0.3)) == "20,00 п. п."


@pytest.mark.parametrize("cohort,key,value,expected", [
    ("sepsis", "Пол", "МУЖСКОЙ", "мужской"),
    ("ihd", "sex", "женский", "Женский"),
    ("peritonitis", "Пол", "1", "1.0"),
    ("il2_postcovid", "пол", "2,0", "2.0"),
])
def test_category_representation_is_canonical_for_profile_and_import(web, cohort, key, value, expected):
    _, client = web
    inp = example(client, cohort)
    inp["values"][key] = value
    checked = client.post("/api/v1/inputs/validate", json=inp).json()
    assert checked["valid"] and checked["normalized_input"]["values"][key] == expected
    assert "category_format" in {i["code"] for i in checked["issues"]}
    imported = client.post("/api/v1/imports/preview", json=dict(source="text", cohort=cohort,
                           contract_hash=inp["contract_hash"], content=f"{key}: {value}")).json()
    assert imported["values"][key] == expected
    snap = run(client, inp)["snapshot"]
    assert snap["input"]["values"][key] == expected
    assert snap["prediction"] == run(client, checked["normalized_input"], "canonical")["snapshot"]["prediction"]


def test_source_warnings_follow_values_without_rewriting_measurements(web):
    _, client = web
    inp = example(client, "ihd")
    inp["values"].update({"MCHC": 32, "MCH": 32, "MCV": 100, "гемоглобин": 128, "гематокрит": 40})
    record = run(client, inp)
    assert record["snapshot"]["input"]["values"]["MCHC"] == 32
    notes = record["snapshot"]["quality"]["issues"]
    assert any(i["code"] == "source_review" and "10 раз" in i["message"] for i in notes)
    inp["values"]["MCHC"] = 320
    updated = client.post(f"/api/v1/analyses/{record['id']}/scenarios/preview", json={"input": inp}).json()
    assert not any(i["code"] == "source_review" for i in updated["snapshot"]["quality"]["issues"])


def test_il2_never_guesses_sex_from_letters(web):
    _, client = web
    inp = example(client, "il2_postcovid")
    inp["values"]["пол"] = "ж"
    checked = client.post("/api/v1/inputs/validate", json=inp).json()
    assert checked["normalized_input"]["values"]["пол"] == "ж"
    assert any(i["field"] == "пол" and i["code"] == "source_review" for i in checked["issues"])


@pytest.mark.parametrize("cohort,expected", [
    ("sepsis", "Прогноз по шкале SOFA"),
    ("peritonitis", "Прогноз по шкале SOFA"),
    ("ihd", "Резистентность при втором измерении"),
    ("il2_postcovid", "Медицинская расшифровка групп не подтверждена"),
])
def test_pdf_saved_results_by_cohort(web, cohort, expected, monkeypatch, install_candidate):
    from reportlab.platypus import Paragraph
    from src.web import versions
    from src.web.pdf_report import headline, models

    # Keep exercising installed bundles locally. Never replace a failing bundle.
    if not (versions.DIRECTORY / f"{cohort}.joblib").exists():
        install_candidate(cohort)

    _, client = web
    text = []
    draw = Paragraph.draw

    def capture(paragraph):
        text.append(paragraph.getPlainText())
        return draw(paragraph)

    monkeypatch.setattr(Paragraph, "draw", capture)
    for mode in ("original", "both", "experimental"):
        text.clear()
        record = run(client, dict(example(client, cohort), model_mode=mode), mode + "-pdf-test")
        response = client.get(f"/api/v1/analyses/{record['id']}/export?format=pdf")
        assert response.headers["content-type"] == "application/pdf"
        assert response.content.startswith(b"%PDF")
        rendered = " ".join(text)
        assert expected in rendered
        limits = json.loads((ROOT / "frontend/src/studyLimits.json").read_bytes())[cohort]
        assert text.count("Ограничения исследования") == 1
        assert limits["headline"] in rendered and limits["evidence"] in rendered
        assert limits["meaning"] in rendered
        for name, prediction, used, total in models(record["snapshot"]):
            assert name in rendered and headline(prediction)[0] in text
            assert f"Использовано полей: {used} из {total}" in text
        assert ("Сравнение моделей" in text) == (mode == "both")
        assert ("Исходная  /  CatBoost" in rendered or "Исходная / CatBoost" in rendered) == (mode != "experimental")
        assert text.index("Устойчивость прогноза") < text.index("Сведения о расчёте")
        assert record["id"] in text


def test_pdf_scenario_first_and_paginated_values(web, monkeypatch):
    from copy import deepcopy
    from reportlab.platypus import Paragraph
    from src.web.exporting import export

    _, client = web
    base = run(client, example(client))
    child = deepcopy(base)
    child.update(kind="scenario", id="new-case")
    data = child["snapshot"]["input"]
    data["case_id"] = "A&B <test>"
    data["reference"]["sofa"] = 0
    data["values"].update({f"Показатель {i}": i for i in range(761)})
    saved = deepcopy(child)
    lines = []
    original = Paragraph.draw

    def capture(p):
        lines.append(p.getPlainText())
        return original(p)

    monkeypatch.setattr(Paragraph, "draw", capture)
    pdf, _ = export(child, base, "pdf")
    assert pdf.startswith(b"%PDF") and child == saved
    assert lines.count("Ограничения исследования") == 1
    assert lines.index("Что изменилось в сценарии") < lines.index("new-case") < lines.index("Показатель", lines.index("new-case"))
    assert any("Наблюдаемая SOFA: 0,00" in line for line in lines)
    assert any("A&B <test>" in line for line in lines)
    assert lines.count("Сценарий") > 5
    assert all(f"Показатель {i}" in lines for i in range(761))
