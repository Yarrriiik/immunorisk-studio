import pytest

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
