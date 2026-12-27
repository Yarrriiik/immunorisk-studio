import numpy as np
import pandas as pd
import pytest

from scripts import scientific_review as audit
from src.pipeline.selection import Candidate, Recipe, recipes, tune


@pytest.mark.parametrize("task", ["classification", "multiclass", "regression"])
def test_blend_is_opt_in_and_respects_training_schema(task):
    X = pd.DataFrame({"first": np.arange(60), "unseen": [np.nan] * 48 + list(range(12))})
    y = pd.Series(np.arange(60) % (2 if task == "classification" else 4))
    if task == "multiclass":
        y = "class_" + y.astype(str)
    blend = Recipe(audit.BLENDS[task], .8)
    assert blend not in recipes(task)
    model = Candidate(blend, task).fit(X.iloc[:48], y.iloc[:48])
    assert model.features == ["first"]
    held = X.iloc[48:]
    np.testing.assert_allclose(model.scores(held), model.scores(held.assign(unseen=-1)))
    if task != "regression":
        np.testing.assert_allclose(model.scores(held).sum(axis=1), 1)
    if task == "classification":
        chosen, cuts = tune(X, y, pd.Series(range(60)), task, 42, candidates=[blend])
        assert chosen == blend and list(cuts) == [blend]


def test_repeated_ids_never_cross_folds():
    groups = pd.Series(np.repeat(np.arange(30), 2))
    y = pd.Series(np.arange(len(groups)) % 2)
    plan = audit.folds(y, groups, True, 42)
    assert len(plan) == 5
    assert sorted(np.concatenate([test for _, test, _ in plan])) == list(range(len(y)))
    for train, test, _ in plan:
        assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])


@pytest.mark.parametrize("task", ["classification", "multiclass", "regression"])
def test_paired_resampling_preserves_groups_and_delta_sign(task):
    y = pd.Series([0, 1, 0, 1])
    groups = pd.Series([1, 1, 2, 2])
    if task == "multiclass":
        y = pd.Series(["a", "b", "c", "d"])
    truth = y.to_numpy()
    predictions = {"blend": truth, "nested": np.roll(truth, 1)}
    result = audit.paired_uncertainty(y, groups, [predictions] * 3, task)
    if task == "multiclass":
        assert 0 < result["complete"] < result["draws"]
    else:
        assert result["complete"] == result["draws"]
    expected = -1 if task == "regression" else 1
    assert result["blend_minus_nested_p025_p975"] == [expected, expected]
    assert audit.paired_uncertainty(y, groups, [predictions], task) == result


def test_reject_incomplete_group_ids():
    with pytest.raises(ValueError, match="Missing groups"):
        audit.paired_uncertainty(pd.Series([0, 1]), pd.Series([0, None]), [], "classification")


def test_postcovid_controls_use_training_only(monkeypatch):
    labels = pd.Series(["a", "b", "c", "d"] * 15)
    groups = pd.Series(np.arange(len(labels)))
    frame = pd.DataFrame({"first": groups, "partial": groups.astype(float)})
    plan = audit.folds(labels, groups, True, 42)
    frame.loc[plan[0][1][0], "partial"] = np.nan
    fitted = []
    original = Candidate.fit

    def observe(self, X, y):
        original(self, X, y)
        if self.recipe.coverage == 1:
            fitted.append(self.features)
        return self

    def fixed(*args, **kwargs):
        choice = Recipe("blend_multi", .8)
        return choice, {choice: .5}

    monkeypatch.setattr(Candidate, "fit", observe)
    monkeypatch.setattr(audit, "tune", fixed)
    scores, preds = audit.compare(frame, labels, groups, "il2_postcovid", 42, plan)
    assert fitted[0] == ["first", "partial"]
    assert fitted[1:] == [["first"]] * 4
    assert "complete_train" in scores
    test = plan[0][1]
    np.testing.assert_array_equal(preds["missing_only"][test], preds["reference"][test])
