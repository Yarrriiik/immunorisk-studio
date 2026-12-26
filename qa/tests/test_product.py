"""Product QA regression: public synthetic inputs and disposable owner databases."""
import copy
import csv
import io
import json
import time
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook

from auth_service import hash_password
from src.predict import predict_df
from src.web.app import create_app
from src.web.domain import ROOT

COHORTS = ("sepsis", "peritonitis", "ihd", "il2_postcovid")


@pytest.fixture
def site(tmp_path):
    users = tmp_path / "users.json"
    users.write_text(json.dumps({"qa": {"password_hash": hash_password("qa-test-password"),
                                        "full_name": "QA"}}), encoding="utf-8")
    frontend = tmp_path / "frontend"
    frontend.mkdir()
    (frontend / "index.html").write_bytes((ROOT / "frontend" / "index.html").read_bytes())
    app = create_app(runtime=tmp_path / "runtime", users_file=users, frontend=frontend)
    with TestClient(app) as client:
        session = client.post("/api/v1/auth/demo").json()
        client.headers["x-csrf-token"] = session["csrf_token"]
        yield app, client, users


def input_for(client, cohort="sepsis", variant=0):
    return client.get("/api/v1/examples", params={"cohort": cohort}).json()[variant]["input"]


def calculate(client, data, key="qa-baseline"):
    response = client.post("/api/v1/analyses", json=data, headers={"idempotency-key": key})
    assert response.status_code == 200, response.text
    return response.json()["analysis"]


def text_preview(client, content, source="text", row_index=0):
    data = input_for(client)
    return client.post("/api/v1/imports/preview", json={"cohort": data["cohort"],
        "contract_hash": data["contract_hash"], "source": source, "content": content,
        "row_index": row_index})


@pytest.mark.parametrize("cohort", COHORTS)
@pytest.mark.parametrize("variant", [0, 1])
def test_all_eight_profiles_scenarios_and_roundtrip(site, cohort, variant):
    _, client, _ = site
    data = input_for(client, cohort, variant)
    baseline = calculate(client, data)
    direct = predict_df(cohort, pd.DataFrame([data["values"]]))
    answer = baseline["snapshot"]["prediction"]
    if answer["task"] == "regression":
        assert answer["value"] == pytest.approx(direct["pred"][0])
    elif answer["task"] == "classification":
        assert answer["positive_probability"] == pytest.approx(direct["proba"][0])
        assert answer["predicted_label"] == int(answer["positive_probability"] >= answer["threshold"])
    else:
        assert [p["label"] for p in answer["probabilities"]] == direct["class_labels"]
        assert [p["probability"] for p in answer["probabilities"]] == pytest.approx(direct["proba"][0])
        assert answer["predicted_label"] == direct["pred"][0]
        assert sum(p["probability"] for p in answer["probabilities"]) == pytest.approx(1)
        assert answer["top3"] == sorted(answer["probabilities"], key=lambda p: p["probability"], reverse=True)[:3]
    package = client.get(f"/api/v1/analyses/{baseline['id']}/export").json()
    preview = client.post("/api/v1/imports/preview", json={"cohort": cohort,
        "contract_hash": data["contract_hash"], "source": "json", "content": json.dumps(package)}).json()
    assert preview["values"] == baseline["snapshot"]["input"]["values"]
    data["values"][next(iter(data["values"]))] = 0
    scenario = client.post(f"/api/v1/analyses/{baseline['id']}/scenarios/preview", json={"input": data})
    assert scenario.status_code == 200, scenario.text
    saved = client.post(f"/api/v1/analyses/{baseline['id']}/scenarios",
        json={"preview_id": scenario.json()["preview_id"]}, headers={"idempotency-key": "qa-save"}).json()["analysis"]
    assert saved["snapshot"] == scenario.json()["snapshot"]
    exported = client.get(f"/api/v1/analyses/{saved['id']}/export").json()
    assert exported["parent"] == baseline and exported["analysis"] == saved


@pytest.mark.parametrize("path", ["/auth/session", "/profile", "/analyses", "/drafts/sepsis",
                                     "/analyses/0123456789abcdef/export"])
def test_private_routes_reject_anonymous(site, path):
    app, _, _ = site
    with TestClient(app) as anonymous:
        # There is no profile GET endpoint; PATCH is protected separately.
        response = anonymous.patch("/api/v1/profile", json={"display_name": "No"}) if path == "/profile" else anonymous.get("/api/v1" + path)
        assert response.status_code == 401


def test_login_logout_expiry_throttle_and_private_storage(site):
    app, client, users = site
    original = users.read_bytes()
    response = client.post("/api/v1/auth/login", json={"username": "qa", "password": "qa-test-password"})
    assert response.status_code == 200
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    client.headers["x-csrf-token"] = response.json()["csrf_token"]
    record = calculate(client, input_for(client))
    assert client.post("/api/v1/auth/logout").status_code == 204
    assert client.get("/api/v1/auth/session").status_code == 401
    response = client.post("/api/v1/auth/login", json={"username": "qa", "password": "qa-test-password"})
    assert client.get(f"/api/v1/analyses/{record['id']}").status_code == 200
    with app.state.store.connect() as db:
        db.execute("UPDATE sessions SET expires=?", (time.time()-1,))
    assert client.get("/api/v1/auth/session").status_code == 401
    for _ in range(13):
        assert client.post("/api/v1/auth/login", json={"username": "qa", "password": "wrong"}).status_code == 401
    assert client.post("/api/v1/auth/login", json={"username": "qa", "password": "wrong"}).status_code == 429
    assert users.read_bytes() == original


def test_owner_isolation_covers_every_private_resource(site):
    app, client, _ = site
    data = input_for(client)
    record = calculate(client, data)
    client.put("/api/v1/drafts/sepsis", json={"input": data, "expected_version": 0})
    preview = client.post(f"/api/v1/analyses/{record['id']}/scenarios/preview", json={"input": data}).json()
    with TestClient(app) as other:
        other.headers["x-csrf-token"] = other.post("/api/v1/auth/demo").json()["csrf_token"]
        for suffix in ("", "/export?format=pdf", "/export?format=json", "/export?format=csv"):
            assert other.get(f"/api/v1/analyses/{record['id']}" + suffix).status_code == 404
        assert other.get("/api/v1/drafts/sepsis").status_code == 404
        assert other.post(f"/api/v1/analyses/{record['id']}/scenarios",
            json={"preview_id": preview["preview_id"]}, headers={"idempotency-key": "steal"}).status_code == 404
        assert other.get("/api/v1/analyses").json()["items"] == []


@pytest.mark.parametrize("content,source", [
    ('{"Возраст":NaN}', "json"), ('{"Возраст": [1]}', "json"),
    ('{"Возраст": true}', "json"), ('{"Возраст": {"nested": 1}}', "json"),
    ("", "json"), ("[]", "json"), ('[{"Возраст":0},null]', "json"),
    ("Возраст;Возраст\n1;2", "text"), ("Возраст;Глазго\n1;2;3", "text"),
    ('["' + "x"*200 + '"]', "json"), ("["*1500 + "0" + "]"*1500, "json"),
])
def test_bad_import_is_controlled_and_never_calculates(site, content, source, monkeypatch):
    _, client, _ = site
    monkeypatch.setattr("src.web.app.calculate", lambda *args: pytest.fail("Import must not infer"))
    response = text_preview(client, content, source)
    assert response.status_code in (200, 422), response.text
    if response.status_code == 200:
        assert any(i["severity"] == "error" for i in response.json()["issues"])
    else:
        assert response.json()["code"] != "internal_error"
    assert client.get("/api/v1/analyses").json()["items"] == []


@pytest.mark.parametrize("content,source,expected", [
    ("Возраст\n0\n35\n", "text", {"Возраст": 0}),
    ('"Возраст"\n"35,5"\n', "text", {"Возраст": 35.5}),
    ("Возраст: 0\nШкала Глазго: 14", "text", {"Возраст": 0, "Шкала Глазго": 14}),
    ("Возраст;Шкала Глазго\n0;\n35,5;14\n", "text", {"Возраст": 0, "Шкала Глазго": None}),
    ('{"Возраст":0,"_private_metadata":"ignored"}', "json", {"Возраст": 0}),
])
def test_import_preserves_zero_blank_and_single_column(site, content, source, expected):
    _, client, _ = site
    response = text_preview(client, content, source)
    assert response.status_code == 200, response.text
    assert response.json()["values"] == expected


@pytest.mark.parametrize("filename,content", [("broken.xlsx", b"not a ZIP"),
    ("unsupported.exe", b"123"), ("broken.txt", b"\x98\x81"),
    ("broken.json", b"{\"age\": \x98}")])
def test_corrupt_uploads_have_user_errors(site, filename, content):
    _, client, _ = site
    response = client.post("/api/v1/imports/upload", files={"file": (filename, content)})
    assert response.status_code == 422, response.text


def test_xlsx_blank_header_only_sheets_do_not_hide_valid_sheet(site):
    _, client, _ = site
    book = Workbook()
    book.active.title = "Пустой"
    book.create_sheet("Только заголовки").append(["Возраст"])
    sheet = book.create_sheet("Данные")
    sheet.append(["Возраст", "Шкала Глазго"])
    sheet.append([0, None])
    stream = io.BytesIO()
    book.save(stream)
    response = client.post("/api/v1/imports/upload", files={"file": ("public.xlsx", stream.getvalue())})
    assert response.status_code == 200, response.text
    assert response.json()["sheets"] == [{"name": "Данные", "row_count": 1}]


def test_history_exact_time_boundaries_and_same_timestamp_cursor(site):
    app, client, _ = site
    created = "2026-10-03T00:00:00+00:00"
    records = [calculate(client, input_for(client, cohort), cohort) for cohort in COHORTS]
    with app.state.store.connect() as db:
        for r in records:
            db.execute("UPDATE documents SET created=? WHERE id=?", (created, r["id"]))
    ids, cursor = [], None
    while True:
        params = {"limit": 1, "start": "2026-10-03T07:00:00+07:00", "end": created}
        if cursor:
            params["cursor"] = cursor
        page = client.get("/api/v1/analyses", params=params).json()
        ids.extend(r["id"] for r in page["items"])
        cursor = page["next_cursor"]
        if not cursor:
            break
    assert len(ids) == len(set(ids)) == 4
    assert set(ids) == {r["id"] for r in records}
    assert client.get("/api/v1/analyses", params={"q": "%"}).json()["items"] == []


def test_security_headers_static_assets_and_safe_errors(site):
    _, client, _ = site
    response = client.get("/")
    assert response.status_code == 200 and 'lang="ru"' in response.text
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
    for path in ("/api/v1/health", "/api/v1/cohorts", "/api/v1/analyses"):
        assert client.get(path).headers["cache-control"] == "no-store"
    for path in ("/users_db.local.json", "/.web-runtime/studio.sqlite3", "/artifacts/sepsis/model.cbm", "/../auth_service.py"):
        assert client.get(path).status_code == 404
    denied = client.post("/api/v1/auth/demo", headers={"sec-fetch-site": "cross-site"})
    assert denied.status_code == 403
    bad = client.post("/api/v1/auth/login", content=b'{"username":"qa","password":', headers={"content-type": "application/json"})
    assert bad.status_code == 422 and "password" not in bad.json()["message"]


def test_sofa_reference_survives_all_export_formats(site):
    _, client, _ = site
    data = input_for(client)
    data["reference"]["sofa"] = 0
    with_reference = calculate(client, data, "reference")
    no_reference = copy.deepcopy(data)
    no_reference["reference"]["sofa"] = None
    without = calculate(client, no_reference, "no-reference")
    assert with_reference["snapshot"]["prediction"] == without["snapshot"]["prediction"]
    package = client.get(f"/api/v1/analyses/{with_reference['id']}/export").json()
    assert package["analysis"]["snapshot"]["input"]["reference"]["sofa"] == 0
    content = client.get(f"/api/v1/analyses/{with_reference['id']}/export?format=csv").content.decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(content)))
    assert next(r for r in rows if r["section"] == "reference")["value"] == "0.0"
    # PDF completeness is also checked by the separate visual/export audit.


def test_failed_calculation_does_not_poison_key(site):
    _, client, _ = site
    data = input_for(client)
    data["values"][next(iter(data["values"]))] = "not-a-number"
    response = client.post("/api/v1/analyses", json=data, headers={"idempotency-key": "retry"})
    assert response.status_code == 422
    assert client.get("/api/v1/analyses").json()["items"] == []
    data = input_for(client)
    assert calculate(client, data, "retry")["kind"] == "baseline"


def test_russian_case_identifier_search_is_case_insensitive(site):
    _, client, _ = site
    data = input_for(client)
    data["case_id"] = "ТЕСТ-Ёлка-001"
    record = calculate(client, data)
    assert client.get("/api/v1/analyses", params={"q": "тест-ёлка"}).json()["items"] == [record]


@pytest.mark.parametrize("encoding", ["utf-8-sig", "cp1251", "utf-16"])
def test_csv_upload_supported_encodings(site, encoding):
    _, client, _ = site
    content = "Возраст;Шкала Глазго\n0;12\n".encode(encoding)
    response = client.post("/api/v1/imports/upload", files={"file": ("synthetic.csv", content)})
    assert response.status_code == 200, response.text
    uploaded = response.json()
    data = input_for(client)
    result = client.post("/api/v1/imports/select", json={"upload_id": uploaded["upload_id"],
        "cohort": "sepsis", "contract_hash": data["contract_hash"], "row_index": 0}).json()
    assert result["values"] == {"Возраст": 0, "Шкала Глазго": 12}


@pytest.mark.parametrize("cohort", COHORTS)
def test_complete_schema_profile_keeps_every_feature(site, cohort):
    _, client, _ = site
    data = input_for(client, cohort)
    schema = client.get(f"/api/v1/cohorts/{cohort}/schema").json()
    # Technical stress fixture, not physiologically plausible patient data.
    data["values"] = {f["name"]: 0 if f["type"] == "numeric" else "QA" for f in schema["features"]}
    if cohort == "sepsis":
        data["values"].update({"Шкала Глазго": 3, "Шкала Глазго.1": 15})
    record = calculate(client, data)
    snapshot = record["snapshot"]
    assert snapshot["quality"]["filled_count"] == len(schema["features"])
    assert snapshot["input"]["values"] == data["values"]
    assert not any(i["code"] == "partial_input" for i in snapshot["quality"]["issues"])


def test_xlsx_expansion_limit_is_checked_before_parsing(site):
    import zipfile
    _, client, _ = site
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("xl/worksheets/sheet1.xml", b"x"*20_000_001)
    response = client.post("/api/v1/imports/upload", files={"file": ("synthetic-expansion.xlsx", stream.getvalue())})
    assert response.status_code == 413
    assert response.json()["code"] == "expanded_file_too_large"


@pytest.mark.parametrize("rows,expected", [(1000, 200), (1001, 422)])
def test_csv_row_limit_counts_nonempty_profiles(site, rows, expected):
    _, client, _ = site
    response = text_preview(client, "Возраст\n" + "0\n"*rows + "\n\n")
    assert response.status_code == expected, response.text
    if expected == 200:
        assert response.json()["record_count"] == rows


@pytest.mark.parametrize("size,expected", [(2_000_000, 200), (2_000_001, 413)])
def test_exact_upload_size_boundary(site, size, expected):
    _, client, _ = site
    content = '{"Возраст":0}'.encode("utf-8")
    content += b" "*(size-len(content))
    response = client.post("/api/v1/imports/upload", files={"file": ("size.json", content)})
    assert response.status_code == expected, response.text


def test_preview_cannot_be_attached_to_another_baseline(site):
    _, client, _ = site
    data = input_for(client)
    original = calculate(client, data, "a")
    another = calculate(client, data, "b")
    preview = client.post(f"/api/v1/analyses/{original['id']}/scenarios/preview", json={"input": data}).json()
    response = client.post(f"/api/v1/analyses/{another['id']}/scenarios", json={"preview_id": preview["preview_id"]}, headers={"idempotency-key": "wrong-parent"})
    assert response.status_code == 409 and response.json()["code"] == "preview_mismatch"
    assert len(client.get("/api/v1/analyses").json()["items"]) == 2
