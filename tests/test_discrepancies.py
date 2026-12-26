import numpy as np
import pandas as pd
import pytest

from scripts.check_prediction_impact import compare
from src.cohorts.targets import COHORT_TARGETS
from src.pipeline import convert_all
from src.pipeline.discrepancies import scale_conflict, source_advice
from src.pipeline.quality import FIRST, prepare_table
from src.web.input_quality import _limits


def test_only_corroborated_mchc_is_masked_in_research_copy():
    row = {"MCHC": 32, "MCH": 32, "MCV": 100, "гемоглобин": 128, "гематокрит": 40}
    assert scale_conflict(row)
    for name in row:
        assert not scale_conflict({**row, name: None})
        assert not scale_conflict({**row, name: 0})
    assert not scale_conflict({**row, "гемоглобин": 70})
    assert not scale_conflict({**row, "MCH": 21})
    assert not scale_conflict({**row, "MCHC": 320})
    cfg = COHORT_TARGETS["ihd"]
    raw = pd.DataFrame([row] * 6).reindex(columns=FIRST["ihd"])
    raw["patient_id"] = range(6)
    raw[cfg.target_col] = [1, 0] * 3
    raw.loc[1:, "MCHC"] = 320
    reviewed, _, _, audit = prepare_table(raw, cfg, raw[cfg.target_col])
    assert reviewed["MCHC"].isna().sum() == 1
    assert audit["masked_cells"] == {"MCHC": 1}
    assert _limits(raw, "ihd")["MCHC"] == (320, 320)
    assert raw.at[0, "MCHC"] == 32
    historical, *_ = prepare_table(raw, cfg, raw[cfg.target_col], review_scale=False)
    assert historical.at[0, "MCHC"] == 32


def test_invalid_cells_do_not_extend_reference():
    frame = pd.DataFrame({"fag_neut_low%": [0, 5, 15, 20, 100, 101],
                          "fag_neutr%": [0, 5, 15, 20, None, 101]})
    assert _limits(frame, "peritonitis") == {"fag_neut_low%": (0, 100)}
    assert frame.iloc[-1, 0] == 101


def test_pq_conversion_is_column_scoped_and_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(convert_all, "DATA_PARQUET", tmp_path / "prepared")
    monkeypatch.setattr(convert_all, "CONVERSION_REPORTS", tmp_path / "reports")
    c = "Интервал PQ мс."
    table = pd.DataFrame({c: ["`123", 150, 135, 125, "110-135", "12m2"]})
    path = tmp_path / "sample.xlsx"
    table.to_excel(path, index=False)
    summary = convert_all.convert_one("ihd", path)["conversion_summary"]
    output = pd.read_parquet(tmp_path / "prepared/ihd.parquet")
    assert output.at[0, c] == 123 and output[c].isna().sum() == 2
    assert summary["formatting_repairs"] == {c: 1}
    assert summary["numeric_conversion_losses"] == {c: 2}
    assert convert_all.clean_source_cell("ihd", "other", "`123") == "`123"
    assert convert_all.clean_source_cell("other", c, "`123") == "`123"


def test_legend_boundaries_and_partial_profiles():
    assert not list(source_advice("peritonitis", {"Причина перитонита": 5}))
    assert list(source_advice("peritonitis", {"Причина перитонита": 6}))
    assert not list(source_advice("ihd", {}))


def test_effect_units_and_flips():
    before, after = np.array([.19, .2]), np.array([.2, .25])
    assert compare(before, after, "classification", .2) == {
        "changed": 2, "mean": 3, "max": 5, "flips": 1}
    assert compare(before, after, "regression")["max"] == .05
    assert compare(np.array([[.4, .6]]), np.array([[.8, .2]]), "multiclass")["flips"] == 1
    with pytest.raises(ValueError):
        compare(before, np.array([.2]), "regression")


def test_published_impact_pairs_cover_all_registered_models():
    import json
    from pathlib import Path

    result = json.loads((Path(__file__).resolve().parents[1] / "reports" /
                         "discrepancy_impact.json").read_text(encoding="utf-8"))
    assert set(result["grouped"]) == set(result["frozen"]) == set(COHORT_TARGETS)
    for cohort, bundle in result["frozen"].items():
        assert "baseline" in result["grouped"][cohort]
        assert all(len(series) == len(result["seeds"]) for series in result["grouped"][cohort].values())
        for version in ("catboost", "experimental"):
            for check in bundle[version].values():
                assert 0 <= check.get("flips", 0) <= check["changed"] <= bundle["rows"]
                assert 0 <= check["mean"] <= check["max"]
