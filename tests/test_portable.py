import json

import pandas as pd
import pytest

from run_web import verify_features
from src.web import input_quality as quality
from src.web.models import InputReport


def test_portable_limits_are_coarser_and_suppress_sparse_and_constant_fields(tmp_path, monkeypatch):
    frame = pd.DataFrame({"normal": range(-5, 5), "rare": [None] + list(range(9)),
                          "same": [5]*10, "private": range(10)})
    meta = {"features": ["normal", "same", "rare"], "data_source": {"sha256": "test"}}
    monkeypatch.setattr(quality, "DIRECTORY", tmp_path)
    (tmp_path / "test.parquet").touch()
    monkeypatch.setattr(quality, "_reference",
                        lambda *args: (10, quality._limits(frame, minimum=args[-1])))
    summary = quality.portable_ranges("test", meta, False)
    assert set(summary["bounds"]) == {"normal"}
    low, high = summary["bounds"]["normal"]
    assert low < -5 and high > 4
    path = tmp_path / "test-0.json"
    path.write_text(json.dumps(summary))
    monkeypatch.setattr(quality, "PORTABLE", tmp_path)
    assert quality.reference("test", meta, False) == (10, summary["bounds"])
    assert quality.reference("test", meta, True) is None
    with pytest.raises(ValueError):
        quality.read_ranges(path, "wrong", False)
    with pytest.raises(ValueError):
        quality.read_ranges(path, "test", True)
    summary["bounds"]["normal"] = [5, -2]
    path.write_text(json.dumps(summary))
    assert quality.reference("test", meta, False) is None


def test_portable_range_flag_roundtrips_and_legacy_reports_stay_unchanged():
    old = dict(name="CatBoost", method="catboost", used=1, total=3, excluded=0, priority=[],
               missing=[], withheld=[], reference_rows=10, unchecked=[], below=[], above=[])
    assert InputReport(**old).model_dump() == old
    assert InputReport(**old, approximate=True).model_dump()["approximate"] is True


def test_full_check_rejects_missing_ranges_or_incomplete_comparison():
    with pytest.raises(ValueError, match="диапазоны"):
        verify_features({"quality": {"reports": [{"reference_rows": None}]}}, "original")
    with pytest.raises(ValueError, match="диапазоны"):
        verify_features({"quality": {"reports": [{"reference_rows": 10}]}}, "both")


def test_qa_cleanup_retries_only_temporary_sharing_errors(monkeypatch):
    from unittest.mock import Mock
    from qa import check_portable

    temp = Mock()
    temp.cleanup.side_effect = [PermissionError(), None]
    monkeypatch.setattr(check_portable.time, "sleep", lambda _: None)
    check_portable.cleanup(temp)
    assert temp.cleanup.call_count == 2
    temp.cleanup.side_effect = PermissionError()
    with pytest.raises(PermissionError):
        check_portable.cleanup(temp)


def test_distribution_rejects_working_database(tmp_path):
    from scripts.build_portable import package

    runtime = tmp_path / ".web-runtime"
    runtime.mkdir()
    (runtime / "cases.sqlite3").write_bytes(b"synthetic test")
    archive = tmp_path / "reject.zip"
    with pytest.raises(RuntimeError, match="Unexpected file"):
        package(tmp_path, archive)
    assert not archive.exists()
