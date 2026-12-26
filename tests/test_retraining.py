import json
import shutil

import pytest

import scripts.retrain_models as retrain
from src.predict import ArtifactError, load_artifacts

from scripts.retrain_models import compare_metrics, promote_candidates


def test_regression_gate_allows_small_degradation_only():
    baseline = {"task": "regression", "mae": 2.0, "rmse": 3.0}
    accepted = compare_metrics(baseline, {"task": "regression", "mae": 2.03, "rmse": 3.05})
    rejected = compare_metrics(baseline, {"task": "regression", "mae": 2.2, "rmse": 3.0})
    assert accepted["passed"]
    assert not rejected["passed"]


def test_classification_gate_checks_f1_and_accuracy():
    baseline = {"task": "classification", "f1": 0.8, "accuracy": 0.9}
    assert compare_metrics(
        baseline, {"task": "classification", "f1": 0.79, "accuracy": 0.89}
    )["passed"]
    assert not compare_metrics(
        baseline, {"task": "classification", "f1": 0.7, "accuracy": 0.9}
    )["passed"]


def test_promotion_requires_explicit_feature_contract_permission(tmp_path):
    comparison = {
        "passed": True,
        "cohorts": [{"cohort": "demo", "feature_contract_equal": False}],
    }
    with pytest.raises(RuntimeError, match="контракт признаков"):
        promote_candidates(
            tmp_path / "candidate",
            tmp_path / "candidate_reports",
            comparison,
            artifacts_root=tmp_path / "artifacts",
            reports_root=tmp_path / "reports",
        )

@pytest.fixture
def publication(tmp_path, monkeypatch):
    monkeypatch.setattr(retrain, "PROJECT_ROOT", tmp_path)
    live, candidate, reports, changes = [tmp_path / name for name in ("live", "new", "reports", "changes")]
    shutil.copytree(retrain.ARTIFACTS / "sepsis", live / "sepsis")
    shutil.copytree(live, candidate)
    for name in ("meta", "metrics", "schema"):
        path = candidate / "sepsis" / f"{name}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["input_contract"]["min_present_features"] = 2
        path.write_text(json.dumps(data), encoding="utf-8")
    reports.mkdir()
    changes.mkdir()
    (reports / "summary.csv").write_bytes(b"old")
    (changes / "summary.csv").write_bytes(b"new")
    (changes / "added.csv").write_bytes(b"added")
    comparison = retrain.build_comparison(live, candidate, ["sepsis"])
    assert comparison["passed"]
    assert not comparison["cohorts"][0]["feature_contract_equal"]

    def publish(allow=True):
        return promote_candidates(candidate, changes, comparison, artifacts_root=live,
                                  reports_root=reports, allowed_feature_contract_changes={"sepsis"} if allow else set())

    return publish, live, candidate, reports


def test_promotion_switches_schema_and_keeps_old_bundle(publication):
    publish, live, _, reports = publication
    with pytest.raises(RuntimeError, match="контракт"):
        publish(False)
    backup = publish()
    assert load_artifacts("sepsis", live).min_present_features == 2
    assert load_artifacts("sepsis", backup / "artifacts").min_present_features == 1
    assert (reports / "summary.csv").read_bytes() == b"new"
    assert (backup / "reports" / "summary.csv").read_bytes() == b"old"


def test_invalid_model_is_rejected_before_publication(publication):
    publish, live, candidate, _ = publication
    (candidate / "sepsis/model.cbm").write_bytes(b"broken")
    with pytest.raises(ArtifactError):
        publish()
    assert load_artifacts("sepsis", live).min_present_features == 1


@pytest.mark.parametrize("position", range(1, 6))
def test_publication_rolls_back_every_rename(publication, monkeypatch, position):
    publish, live, _, reports = publication
    replace = retrain.os.replace
    calls = 0

    def fail_once(source, target):
        nonlocal calls
        calls += 1
        if calls == position:
            raise OSError("interrupted")
        replace(source, target)

    monkeypatch.setattr(retrain.os, "replace", fail_once)
    with pytest.raises(OSError, match="interrupted"):
        publish()
    assert load_artifacts("sepsis", live).min_present_features == 1
    assert (reports / "summary.csv").read_bytes() == b"old"
    assert not (reports / "added.csv").exists()


def test_new_model_cannot_pass_on_historical_scores_without_split(publication):
    _, live, candidate, _ = publication
    (candidate / "sepsis/model.cbm").write_bytes(b"different model")
    result = retrain.build_comparison(live, candidate, ["sepsis"])
    assert not result["passed"] and not result["cohorts"][0]["comparable_split"]
