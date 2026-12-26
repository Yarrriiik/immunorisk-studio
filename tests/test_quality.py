import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_quality import classification_scores
from src.cohorts.targets import COHORT_TARGETS
from src.pipeline import convert_all
from src.pipeline.quality import FIRST, partitions, prepare_table
from src.pipeline.train_all import train_one
from src.predict import load_artifacts, predict_df


def sample(cohort, n=60):
    cfg = COHORT_TARGETS[cohort]
    data = pd.DataFrame(np.nan, index=range(n), columns=FIRST[cohort])
    data["patient_id"] = [f"qa-{i}" for i in range(n)]
    data[cfg.target_col] = np.arange(n) % 8
    return data


@pytest.mark.parametrize("cohort,excluded", [
    ("sepsis", {"Шкала SOFA.1", "Возраст.1", "WBC Лейкоциты", "age", "sex"}),
    ("peritonitis", {"Исход", "Количество операций", "Точка исследования.1", "пал/яд %.1"}),
    ("ihd", {"СРБ2", "СРБ3", "Р в 2 точках", "гемоглобин.1", "гемоглобин.2"}),
    ("il2_postcovid", {"Точка", "лет", "пол", "sex", "Группы", "Общие лейкоциты_2"}),
])
def test_reviewed_first_measurements(cohort, excluded):
    names = FIRST[cohort]
    assert len(names) == len(set(names))
    assert not set(names) & (excluded | {"patient_id", "ФИО", COHORT_TARGETS[cohort].target_col})


def test_cleaning_accounts_for_every_row_and_never_mutates_source():
    cfg = COHORT_TARGETS["peritonitis"]
    frame = sample(cfg.cohort, 8)
    frame["Лейкоциты"] = [1, 2, 3, 4, 5, np.nan, 7, 7]
    frame["fag_neut_low%"] = [101, np.inf, np.nan, np.nan, np.nan, np.nan, 0, 0]
    frame[cfg.target_col] = [1, 2, 25, np.nan, 4, 5, 6, 6]
    frame.loc[4, "patient_id"] = " "
    frame.loc[7, "patient_id"] = " qa-6 "
    original = frame.copy()
    X, y, groups, audit = prepare_table(frame, cfg, frame[cfg.target_col])
    pd.testing.assert_frame_equal(original, frame)
    assert y.tolist() == [1, 2, 6] and groups.nunique() == 3
    assert X["fag_neut_low%"].isna().sum() == 2 and X["fag_neut_low%"].iloc[-1] == 0
    assert audit["masked_cells"] == {"fag_neut_low%": 2}
    for key in ("missing_target", "invalid_target", "missing_id_with_target", "empty_profiles", "duplicates"):
        assert audit[key] == 1
    with pytest.raises(ValueError, match="patient_id"):
        prepare_table(frame.drop(columns="patient_id"), cfg, frame[cfg.target_col])


def test_grouped_cv_has_one_test_appearance_and_all_classes():
    groups = pd.Series(np.repeat(np.arange(30), 2))
    y = pd.Series([0, 1] * 30)
    seen = []
    for fold in range(5):
        a, b, c, info = partitions(y, groups, True, 42, .2, .2, fold)
        assert not set(groups.iloc[a]) & set(groups.iloc[b])
        assert not set(groups.iloc[c]) & set(groups.iloc[np.r_[a, b]])
        assert all(set(y.iloc[idx]) == {0, 1} for idx in (a, b, c))
        assert info["n_test"] == len(c)
        seen.extend(c)
    assert sorted(seen) == list(range(len(y)))


def test_train_only_selection_and_model_reload(tmp_path):
    cfg = COHORT_TARGETS["sepsis"]
    data = sample(cfg.cohort)
    data["Возраст"] = np.arange(len(data))
    train, val, test, _ = partitions(data[cfg.target_col], data.patient_id, False, 42, .2, .2)
    data["HGB Гемоглобин"] = 1.0
    data.loc[np.r_[val, test], "HGB Гемоглобин"] = 2.0
    data["Шкала SOFA.1"] = data[cfg.target_col]
    data.to_parquet(tmp_path / "sepsis.parquet")
    output = tmp_path / "models"
    row = train_one(cfg, data_dir=tmp_path, artifacts_dir=output,
                    reports_dir=tmp_path / "reports", iterations=4)
    assert row["features"] == ["Возраст"]
    assert row["split"]["n_train"] == len(train)
    assert row["baseline"]["type"] == "dummy_median"
    assert load_artifacts(cfg.cohort, output).features == row["features"]
    assert len(predict_df(cfg.cohort, data[["Возраст"]], output)["pred"]) == len(data)


def test_class_metrics_include_never_predicted_class():
    score = classification_scores([[8, 0], [2, 0]])
    assert score["accuracy"] == .8 and score["balanced_accuracy"] == .5
    assert score["recall"] == [1., 0.] and score["precision"] == [.8, 0.]


def test_conversion_preserves_mixed_codes_and_cannot_replace_model_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(convert_all, "DATA_PARQUET", tmp_path / "prepared")
    monkeypatch.setattr(convert_all, "CONVERSION_REPORTS", tmp_path / "conversion")
    source = tmp_path / "sample.xlsx"
    pd.DataFrame({"№": range(4), "пол": [1, 2, 1, "Ж"],
                  "x": ["1,5", "2", "3", "1-3"]}).to_excel(source, index=False)
    report = convert_all.convert_one("sample", source)
    table = pd.read_parquet(tmp_path / "prepared/sample.parquet")
    assert table["sex"].notna().all() and table["sex"].iloc[-1] == "Ж"
    assert report["conversion_summary"]["numeric_conversion_losses"] == {"x": 1}
    assert not list(tmp_path.rglob("schema.json"))


def test_published_evaluation_matches_active_registry():
    path = Path(__file__).resolve().parents[1] / "reports/grouped_evaluation.json"
    results = json.loads(path.read_text(encoding="utf-8"))["cohorts"]
    assert results.keys() == COHORT_TARGETS.keys()
    for entry in results.values():
        assert sum(entry["test_sizes"]) == entry["n"] == entry["quality"]["eligible_rows"]
        assert len(entry["test_sizes"]) == 5
        if "labels" in entry:
            assert np.sum(entry["model"]["confusion"]) == entry["n"]


def test_binary_resistance_does_not_accept_unrelated_outcomes():
    from src.pipeline.train_all import _clean_binary_target
    parsed = _clean_binary_target(pd.Series(["да", "нет", "1.0", "умер", "жив"]))
    assert parsed[:3].tolist() == [1, 0, 1]
    assert parsed[3:].isna().all()


def test_dense_control_ignores_holdout_coverage():
    from scripts.check_dense_features import dense_numeric
    frame = pd.DataFrame({"dense": list(range(10)) + [None] * 10,
                          "sparse": [None] * 5 + list(range(15))})
    assert list(dense_numeric(frame, range(10))) == ["dense"]


def test_audit_distinguishes_unparsed_ranges_from_changed_numbers():
    from scripts.audit_sources import compare_column
    assert compare_column(pd.Series(["1,5", "70-80", "2"]), pd.Series([1.5, np.nan, 3])) == (1, 1)
