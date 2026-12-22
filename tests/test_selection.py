import joblib
import numpy as np
import pandas as pd
import pytest

from src.pipeline.selection import Candidate, Recipe, decisions, inner_splits, recipes, tune
from scripts.improve_models import evaluate


def profiles(n=48):
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(n, 28)))
    X.columns = [f"field-{i}" for i in X]
    X["Пол"] = pd.Series(["a", "b"] * (n // 2), dtype="string")
    X["Причина перитонита"] = np.arange(n) % 4
    X["empty"] = np.nan
    X["constant"] = 1.
    X.iloc[:6, 0] = np.nan
    return X


@pytest.mark.parametrize("task", ["regression", "classification", "multiclass"])
def test_candidate_roundtrip_and_missing_inputs(task, tmp_path):
    X = profiles()
    y = pd.Series(np.arange(len(X)) % (2 if task == "classification" else 4))
    if task == "multiclass":
        y = ("group" + y.astype(str)).astype("string")
    for recipe in recipes(task):
        fit = Candidate(recipe, task).fit(X, y)
        assert not {"empty", "constant"}.intersection(fit.features)
        assert "Причина перитонита" in fit.categories
        if recipe.limit:
            assert len(fit.features) <= recipe.limit
        path = tmp_path / "test.joblib"
        joblib.dump(fit, path)
        loaded = joblib.load(path)
        np.testing.assert_array_equal(loaded.predict(X[fit.features[::-1]]), fit.predict(X))
        scores = loaded.scores(pd.DataFrame([{"Пол": "unseen"}, {}]))
        assert np.isfinite(scores).all()
        if task != "regression":
            np.testing.assert_allclose(scores.sum(axis=1), 1)


def test_statistics_are_not_fitted_on_future_profiles():
    X = profiles()
    X.loc[:35, "constant"] = np.nan
    X.loc[36:, "constant"] = range(12)
    model = Candidate(Recipe("ridge", .5, 6), "regression").fit(X.iloc[:36], np.arange(36))
    assert "constant" not in model.columns
    assert model.medians["field-0"] == X["field-0"].iloc[:36].median()
    expected = model.predict(X.iloc[[36]])[0]
    X.iloc[37:, :28] = 1e6
    assert model.predict(X.iloc[36:])[0] == pytest.approx(expected)


def test_inner_folds_are_exclusive_and_complete():
    groups = pd.Series(np.repeat(range(18), 2))
    labels = pd.Series(np.tile([0, 1], 18))
    splits = inner_splits(labels, groups, True, 42)
    assert sorted(np.concatenate([v for _, v in splits])) == list(range(36))
    for train, val in splits:
        assert set(groups.iloc[train]).isdisjoint(groups.iloc[val])
        assert set(labels.iloc[val]) == {0, 1}
    with pytest.raises(ValueError, match="three groups per class"):
        inner_splits(pd.Series([0, 1, 0, 0]), pd.Series(range(4)), True, 42)


def test_positive_label_threshold_and_multiclass_decisions():
    scores = np.array([[.3, .7], [.29, .71]])
    assert decisions(scores, [1, 0], .3).tolist() == [1, 0]
    assert decisions(np.array([[.2, .4, .4]]), ["x", "y", "z"], .1).tolist() == ["y"]
    with pytest.raises(ValueError):
        decisions(scores, ["a", "b"], .5)


def test_grouped_search_is_deterministic(monkeypatch):
    import src.pipeline.selection as selection
    monkeypatch.setattr(selection, "recipes", lambda task: (Recipe("dense_logit", .9), Recipe("logit", .5, 3)))
    X = profiles(60)
    y = pd.Series(np.arange(len(X)) % 2)
    groups = pd.Series(np.arange(len(X)))
    first = tune(X, y, groups, "classification", 42)
    assert first == tune(X, y, groups, "classification", 42)
    result = evaluate(X, y, groups, "classification", 42)
    assert sum(r["n"] for r in result["folds"]) == len(y)
    assert np.sum(result["scores"]["nested"]["confusion"]) == len(y)
    assert 0 <= result["stress_mean"] <= 1


def test_matched_control_excludes_outer_validation_rows(monkeypatch):
    import scripts.improve_models as experiment
    from src.pipeline.quality import partitions

    X = profiles(60)
    y = pd.Series(np.arange(len(X)) % 5)
    groups = pd.Series(np.arange(len(X)))
    training_sets = []

    def choose(frame, target, ids, task, seed):
        training_sets.append(set(frame.index))
        recipe = Recipe("dense_ridge", .9)
        return recipe, {recipe: .5}

    monkeypatch.setattr(experiment, "tune", choose)
    evaluate(X, y, groups, "regression", 42, train_only=True)
    for i, observed in enumerate(training_sets):
        train, val, test, _ = partitions(y, groups, False, 42, .2, .2, i)
        assert observed == set(train)
        assert observed.isdisjoint(np.r_[val, test])


def test_summary_uses_positive_f1_and_rejects_other_splits():
    from scripts.selection_summary import primary, summarize
    from src.pipeline.train_all import COHORT_TARGETS

    assert primary({"f1": [.98, .21]}, "classification") == .21
    key = next(iter(COHORT_TARGETS))
    with pytest.raises(ValueError, match="protocol"):
        summarize({key: {"n": 2, "runs": []}}, {"cohorts": {key: {"n": 1}}})
