"""Model modes, persistence, trusted local artifacts and cross-version parity."""
import csv
import hashlib
import io
import json

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.pipeline.selection import Candidate, Recipe
from src.web import versions
from src.web.app import create_app
from src.web.domain import NAMES


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(runtime=tmp_path / "runtime", users_file=tmp_path / "users.json")) as session:
        session.headers["x-csrf-token"] = session.post("/api/v1/auth/demo").json()["csrf_token"]
        yield session


def profile(client, cohort="sepsis"):
    data = client.get("/api/v1/examples", params={"cohort": cohort}).json()[0]["input"]
    return dict(data, model_mode="both")


def submit(client, data, key="qa-version"):
    return client.post("/api/v1/analyses", json=data, headers={"idempotency-key": key})


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    folder = tmp_path / "models"
    folder.mkdir()
    monkeypatch.setattr(versions, "DIRECTORY", folder)
    model = Candidate(Recipe("dense_ridge", .9), "regression")
    model.fit(pd.DataFrame({"Возраст": range(20)}), list(range(20)))
    path = folder / "sepsis.joblib"
    joblib.dump(model, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setitem(versions.BUNDLES, "sepsis", (digest, *versions.BUNDLES["sepsis"][1:]))
    return path


def test_modes_snapshot_replay_scenario_and_exports(client, synthetic):
    data = profile(client)
    original = submit(client, dict(data, model_mode="original"), "origin").json()["analysis"]["snapshot"]
    assert "experiment" not in original and "model_mode" not in original["input"]
    result = submit(client, data).json()["analysis"]
    url = "/api/v1/analyses/" + result["id"]
    snapshot = result["snapshot"]
    exp = snapshot["experiment"]
    assert exp["used"] == ["Возраст"] and exp["total"] == 1
    assert snapshot["prediction"] == original["prediction"]
    single = dict(data, model_mode="experimental")
    assert submit(client, single).status_code == 409
    experiment = submit(client, single, "single").json()["analysis"]["snapshot"]
    assert experiment["prediction"] == exp["prediction"]
    assert experiment["model"]["id"] == exp["id"] != original["model"]["id"]
    assert client.post(url + "/scenarios/preview", json={"input": single}).status_code == 409
    data["values"]["Возраст"] = 17
    preview = client.post(url + "/scenarios/preview", json={"input": data}).json()
    assert preview["snapshot"]["experiment"]["prediction"] != exp["prediction"]
    saved = client.post(url + "/scenarios", json={"preview_id": preview["preview_id"]},
                        headers={"idempotency-key": "scenario-versions"}).json()["analysis"]
    assert saved["snapshot"] == preview["snapshot"]
    synthetic.unlink()
    assert client.get(url).json() == result
    assert client.get(url + "/export?format=json").json()["analysis"] == result
    csv_data = client.get(url + "/export?format=csv").content.decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(csv_data)))
    assert {r["model_id"] for r in rows} == {exp["id"], original["model"]["id"]}
    assert [json.loads(r["value"]) for r in rows if r["section"] == "input_quality"] == snapshot["quality"]["reports"]
    assert [json.loads(r["value"]) for r in rows if r["section"] == "stability"] == snapshot["stability"]
    assert [c["source"] for c in experiment["stability"]] == ["experimental"]
    assert experiment["stability"][0] == snapshot["stability"][1]
    assert "stability" in preview["snapshot"]
    assert json.loads(next(r["value"] for r in rows if r["section"] == "experimental_output")) == exp["prediction"]
    assert client.get(f"/api/v1/analyses/{saved['id']}/export?format=pdf").content.startswith(b"%PDF")
    assert submit(client, data, "missing").status_code == 503


def test_refuse_unverified_files_and_no_silent_fallback(client, synthetic, monkeypatch):
    data = profile(client)
    synthetic.write_bytes(b"unknown")
    monkeypatch.setattr(joblib, "load", lambda *_: pytest.fail("unverified payload"))
    assert submit(client, data).json()["code"] == "experiment_unavailable"
    assert submit(client, dict(data, model_mode="original"), "legacy").status_code == 200
    assert submit(client, dict(data, model_mode="path")).status_code == 422


def test_empty_overlap_and_zero(client, synthetic):
    data = dict(profile(client), values={"Шкала Глазго": 7})
    check = client.post("/api/v1/inputs/validate", json=data).json()
    assert not check["valid"] and any(i["code"] == "no_shared_features" for i in check["issues"])
    assert submit(client, data).status_code == 422
    data["values"]["Возраст"] = 0
    assert submit(client, data, "zero").status_code == 200


@pytest.mark.parametrize("cohort", NAMES)
def test_local_model_parity(client, cohort):
    if not (versions.DIRECTORY / f"{cohort}.joblib").exists():
        pytest.skip("Optional private bundle")
    item = next(x for x in client.get("/api/v1/cohorts").json() if x["cohort"] == cohort)
    info = item["versions"]
    assert info["unavailable"] is None
    model = versions._load_verified(cohort, (versions.DIRECTORY / f"{cohort}.joblib").read_bytes())
    for example in client.get("/api/v1/examples", params={"cohort": cohort}).json():
        data = dict(example["input"], model_mode="both")
        snap = submit(client, data, example["id"]).json()["analysis"]["snapshot"]
        exp = snap["experiment"]
        assert snap["explanation"]["method"] == "shap"
        assert exp["explanation"]["method"] == ("path" if cohort == "sepsis" else "linear")
        for record in [snap, exp]:
            check_score(record)
        shared = submit(client, dict(data, shared_only=True), "shared-" + example["id"]).json()["analysis"]["snapshot"]
        assert shared["prediction"] == snap["other_scope"]
        assert shared["other_scope"] == snap["prediction"]
        assert shared["experiment"] == exp
        assert snap["stability"][1] == shared["stability"][1]
        assert shared["stability"][0]["omissions"] == len(exp["used"])
        assert [r["source"] for r in snap["stability"]] == ["original", "experimental"]
        for report in snap["stability"]:
            assert report["status"] == "ready" and report["max_shift"] is not None
            expected = data["values"] if report["source"] == "original" else exp["used"]
            assert report["omissions"] == len(expected)
            for item in report["examples"]:
                modified = {**snap["input"]["values"], **dict.fromkeys(item["fields"], item["value"])}
                if report["source"] == "original":
                    from src.web.domain import _predict, ROOT
                    actual = _predict(cohort, ROOT / "artifacts", modified)
                else:
                    actual = versions.infer(model, modified)
                from src.web.stability import shift
                assert shift(actual, item["prediction"]) < 1e-8
                assert actual.get("predicted_label") == item["prediction"].get("predicted_label")
        assert shared["input"]["values"] == snap["input"]["values"]
        check_score(shared)
        assert exp["id"] == info["id"] and exp["total"] == len(info["features"])
        assert set(exp["used"]) == set(info["features"]) & data["values"].keys()
        frame = pd.DataFrame([snap["input"]["values"]])
        prediction = exp["prediction"]
        if model.task == "regression":
            assert prediction["value"] == pytest.approx(model.predict(frame)[0], abs=1e-12)
        else:
            assert prediction["predicted_label"] == model.predict(frame)[0]
            if model.task == "classification":
                assert prediction["threshold"] == .6
                assert prediction["positive_probability"] == pytest.approx(model.scores(frame)[0, 1])
            else:
                assert [v["probability"] for v in prediction["probabilities"]] == pytest.approx(model.scores(frame)[0])


def test_model_mode_survives_draft_and_refuses_empty_experimental_profile(client, synthetic):
    data = profile(client)
    url = "/api/v1/drafts/sepsis"
    saved = client.put(url, json={"input": data, "expected_version": 0})
    assert saved.status_code == 200 and client.get(url).json()["input"]["model_mode"] == "both"
    data["model_mode"] = "experimental"
    data["values"] = {"Возраст": 0, "Шкала Глазго": 10}
    record = submit(client, data).json()["analysis"]
    assert record["snapshot"]["experiment"]["used"] == ["Возраст"]
    assert not record["snapshot"]["quality"]["issues"]
    assert client.get("/api/v1/analyses/" + record["id"] + "/export?format=pdf").content.startswith(b"%PDF")
    synthetic.unlink()
    assert client.get(url).json()["input"]["model_mode"] == "both"
    assert submit(client, dict(data, model_mode="original"), "fallback").status_code == 200


def test_unknown_experimental_code_is_not_counted(client, synthetic, monkeypatch):
    candidate = Candidate(Recipe("dense_ridge", .9), "regression")
    candidate.fit(pd.DataFrame({"Пол": ["Ж", "М"] * 8}), list(range(16)))
    joblib.dump(candidate, synthetic)
    digest = hashlib.sha256(synthetic.read_bytes()).hexdigest()
    monkeypatch.setitem(versions.BUNDLES, "sepsis", (digest, *versions.BUNDLES["sepsis"][1:]))
    invalid = dict(profile(client), values={"Пол": "unknown"})
    response = submit(client, invalid)
    assert response.status_code == 422
    assert response.json()["issues"][0]["code"] == "unknown_category"
    assert submit(client, dict(invalid, values={"Пол": "Ж"}), "known").status_code == 200


def check_score(record):
    import math
    expl, answer = record["explanation"], record["prediction"]
    assert expl["base"] + math.fsum(expl["contributions"].values()) == pytest.approx(expl["score"], abs=1e-7)
    if answer["task"] == "regression":
        assert max(0, min(24, expl["score"])) == pytest.approx(answer["value"])
    elif answer["task"] == "classification":
        assert expl["label"] == "1"
        assert 1 / (1 + math.exp(-expl["score"])) == pytest.approx(answer["positive_probability"])
    else:
        assert expl["label"] == answer["predicted_label"]


def test_common_fields_keep_original_profile_and_lock_scenario_scope(client, synthetic):
    data = dict(profile(client), shared_only=True, values={"Возраст": 0, "Шкала Глазго": 15})
    record = submit(client, data).json()["analysis"]
    snap = record["snapshot"]
    assert snap["input"]["values"] == data["values"] and snap["experiment"]["used"] == ["Возраст"]
    assert snap["prediction"] == submit(client, dict(data, model_mode="original", shared_only=False,
        values={"Возраст": 0}), "reference").json()["analysis"]["snapshot"]["prediction"]
    check_score(snap)
    check_score(snap["experiment"])
    url = "/api/v1/analyses/" + record["id"]
    assert client.post(url + "/scenarios/preview", json={"input": dict(data, shared_only=False)}).status_code == 409
    assert submit(client, dict(data, model_mode="experimental"), "invalid").status_code == 422
    assert submit(client, dict(data, shared_only="false"), "bad").status_code == 422
    synthetic.unlink()
    assert client.get(url + "/export?format=json").json()["analysis"] == record


def test_inconsistent_decomposition_omitted(client, monkeypatch):
    from src.web import explanations
    def fail(*args):
        raise ValueError("unverified")
    monkeypatch.setattr(explanations, "catboost_explanation", fail)
    result = submit(client, dict(profile(client), model_mode="original")).json()["analysis"]["snapshot"]
    assert "prediction" in result and "explanation" not in result


@pytest.mark.parametrize("cohort", NAMES)
def test_graph_matches_normal_calculations(client, cohort):
    if not (versions.DIRECTORY / f"{cohort}.joblib").exists():
        pytest.skip("Optional private bundle")
    data = client.get("/api/v1/examples", params={"cohort": cohort}).json()[-1]["input"]
    for mode, shared in [("original", False), ("experimental", False), ("both", False), ("both", True)]:
        inp = dict(data, model_mode=mode, shared_only=shared)
        saved = submit(client, inp, f"{cohort}-{mode}-{shared}").json()["analysis"]
        path = f"/api/v1/analyses/{saved['id']}/sensitivity"
        response = client.post(path, json={})
        assert response.status_code == 200, response.text
        graph = response.json()
        xs = [p["x"] for p in graph["points"]]
        assert xs == sorted(set(xs)) and 2 <= len(xs) <= 22
        for i in [0, xs.index(graph["baseline"]), -1]:
            point = graph["points"][i]
            values = {**inp["values"], **dict.fromkeys([graph["feature"], *graph["linked"]], point["x"])}
            check = submit(client, dict(inp, values=values), f"{cohort}-{mode}-{shared}-{i}").json()["analysis"]["snapshot"]
            for answer, expected in [(point["primary"], check["prediction"]),
                                     (point["secondary"], check["experiment"]["prediction"] if mode == "both" else None)]:
                if expected is None:
                    assert answer is None
                elif expected["task"] == "multiclass":
                    assert [p["label"] for p in answer["probabilities"]] == [p["label"] for p in expected["probabilities"]]
                    assert [p["probability"] for p in answer["probabilities"]] == pytest.approx(
                        [p["probability"] for p in expected["probabilities"]])
                else:
                    k = "value" if expected["task"] == "regression" else "positive_probability"
                    assert answer[k] == pytest.approx(expected[k])
        assert client.get(path.removesuffix("/sensitivity")).json() == saved


def test_graph_bounds_aliases_and_ownership(client):
    data = dict(profile(client), model_mode="original", values={"Возраст": 35, "age": 35, "Шкала Глазго": 8})
    saved = submit(client, data).json()["analysis"]
    path = f"/api/v1/analyses/{saved['id']}/sensitivity"
    assert client.post(path, json={"feature": "Возраст"}).json()["linked"] == ["age"]
    default = client.post(path, json={"feature": "Шкала Глазго"}).json()
    assert (default["minimum"], default["maximum"], default["integer"]) == (3, 15, True)
    assert [p["x"] for p in default["points"]] == list(range(3, 16))
    body = {"feature": "Шкала Глазго", "low": 7, "high": 10}
    assert [p["x"] for p in client.post(path, json=body).json()["points"]] == [7, 8, 9, 10]
    for override in [{"low": 7.5}, {"high": 16}, {"low": 9}, {"low": 10}, {"feature": "unknown"}, {"low": True}]:
        assert client.post(path, json={**body, **override}).status_code == 422
    client.headers["x-csrf-token"] = client.post("/api/v1/auth/demo").json()["csrf_token"]
    assert client.post(path, json={}).status_code == 404


@pytest.mark.parametrize("cohort,rows", [("sepsis", 55), ("peritonitis", 50), ("ihd", 101), ("il2_postcovid", 59)])
def test_quality_across_modes(client, cohort, rows):
    from src.web import input_quality
    if not (versions.DIRECTORY / f"{cohort}.joblib").exists() or not (input_quality.DIRECTORY / f"{cohort}.parquet").exists():
        pytest.skip("Optional private data")
    data = profile(client, cohort)
    full = client.post("/api/v1/inputs/validate", json=data).json()
    snap = submit(client, data).json()["analysis"]["snapshot"]
    assert full == snap["quality"]
    cat, candidate = full["reports"]
    assert cat["used"] == full["filled_count"]
    assert candidate["used"] == len(snap["experiment"]["used"])
    assert candidate["total"] == snap["experiment"]["total"]
    for report in [cat, candidate]:
        assert report["reference_rows"] == rows
        assert len(report["priority"]) == 5
        assert set(report["missing"]) == set(report["priority"]) - set(full["filled_feature_names"])
        assert report["used"] > len(report["unchecked"])
        assert not set(report["below"]) & set(report["above"])
    shared = client.post("/api/v1/inputs/validate", json=dict(data, shared_only=True)).json()["reports"]
    assert shared[1] == candidate
    assert shared[0]["used"] == candidate["used"]
    assert shared[0]["excluded"] == cat["used"] - candidate["used"]
    assert not set(shared[0]["missing"]) & set(shared[0]["withheld"])
    for key in ["above", "below", "unchecked"]:
        assert set(shared[0][key]) == set(cat[key]) & set(snap["experiment"]["used"])
    for mode, expected in [("original", cat), ("experimental", candidate)]:
        assert client.post("/api/v1/inputs/validate", json=dict(data, model_mode=mode)).json()["reports"] == [expected]


def test_input_limits_and_invalid_references(client, monkeypatch, tmp_path):
    from src.web import input_quality
    monkeypatch.setattr(input_quality, "DIRECTORY", tmp_path)
    data = dict(profile(client), model_mode="original", values={"Возраст": 0})
    for file_missing in [True, False]:
        if not file_missing:
            (tmp_path / "sepsis.parquet").write_bytes(b"wrong")
        q = client.post("/api/v1/inputs/validate", json=data).json()
        report = q["reports"][0]
        assert q["valid"] and report["reference_rows"] is None
        assert report["unchecked"] == ["Возраст"] and not report["above"] and not report["below"]
    limits = input_quality._limits(pd.DataFrame({"Возраст": [10, 20, 30, 40, 50],
                                               "rare": [1, 2, 3, 4, None], "code": list("abcde")}))
    assert limits == {"Возраст": (10, 50)}
    monkeypatch.setattr(input_quality, "reference", lambda *args: (5, limits))
    for value, below, above in [(0, True, False), (10, False, False), (50, False, False), (51, False, True)]:
        data["values"]["Возраст"] = value
        q = client.post("/api/v1/inputs/validate", json=data).json()
        report = q["reports"][0]
        assert q["valid"] and bool(report["below"]) == below and bool(report["above"]) == above
        assert report["used"] == 1 and not report["unchecked"]
    data["values"]["Возраст"] = -1
    invalid = client.post("/api/v1/inputs/validate", json=data).json()
    assert not invalid["valid"] and "reports" not in invalid
