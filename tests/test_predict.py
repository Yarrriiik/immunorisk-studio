from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.predict import (
    ArtifactError,
    Artifacts,
    InputDataError,
    load_artifacts,
    predict_df,
    prepare_features,
)


class BinaryModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, frame):
        return np.array([[0.25, 0.75]] * len(frame))


class MulticlassModel:
    classes_ = np.array(["a", "b", "c", "d"])

    def predict_proba(self, frame):
        return np.array([[0.1, 0.5, 0.3, 0.1]] * len(frame))


def artifacts(task="regression", model=None):
    return Artifacts(
        cohort="demo",
        task=task,
        target_col="target",
        features=["age", "sex", "value"],
        cat_features=["sex"],
        model=model,
        metrics={"best_thr": 0.7},
        meta={},
        min_present_features=1,
    )


def test_prepare_features_aligns_columns_and_coerces_numeric_values():
    frame, validation = prepare_features(
        pd.DataFrame([{"value": "12,5", "sex": None, "extra": 1}]), artifacts()
    )
    assert list(frame.columns) == ["age", "sex", "value"]
    assert np.isnan(frame.loc[0, "age"])
    assert frame.loc[0, "sex"] == "NA"
    # Decimal comma is invalid in a raw model column and is safely converted to NaN.
    assert np.isnan(frame.loc[0, "value"])
    assert validation.missing_columns == ["age"]
    assert validation.extra_columns == ["extra"]


def test_prepare_features_strict_mode_rejects_missing_columns():
    with pytest.raises(InputDataError, match="Не хватает 2 колонок"):
        prepare_features(pd.DataFrame([{"age": 30}]), artifacts(), strict_missing=True)


def test_prepare_features_rejects_empty_rows():
    with pytest.raises(InputDataError, match="меньше 1"):
        prepare_features(pd.DataFrame([{"extra": 1}]), artifacts())


def test_binary_prediction_uses_saved_threshold(monkeypatch):
    art = artifacts("classification", BinaryModel())
    monkeypatch.setattr("src.predict.load_artifacts", lambda *args, **kwargs: art)
    result = predict_df("demo", pd.DataFrame([{"age": 42}]))
    assert result["pred"] == [1]
    assert result["proba"] == [0.75]
    assert result["best_thr"] == 0.7


def test_multiclass_prediction_returns_ranked_top_three(monkeypatch):
    art = artifacts("multiclass", MulticlassModel())
    monkeypatch.setattr("src.predict.load_artifacts", lambda *args, **kwargs: art)
    result = predict_df("demo", pd.DataFrame([{"age": 42}]))
    assert result["pred"] == ["b"]
    assert [label for label, _ in result["top3"][0]] == ["b", "c", "d"]


def test_load_artifacts_reports_missing_contract_files(tmp_path: Path):
    with pytest.raises(ArtifactError, match="отсутствуют артефакты"):
        load_artifacts("unknown", tmp_path)


@pytest.mark.parametrize("cohort", ["sepsis", "peritonitis", "ihd", "il2_postcovid"])
def test_committed_artifacts_load(cohort):
    loaded = load_artifacts(cohort)
    assert loaded.features
    assert set(loaded.cat_features).issubset(loaded.features)
