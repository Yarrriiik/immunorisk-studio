"""Release checks run without access to any private data."""
import pytest

from scripts import check_project as checks
from src.predict import ArtifactError


def test_public_check_runs_predictions_without_training_files(monkeypatch):
    def forbidden(*args):
        pytest.fail("the public check accessed training data")

    monkeypatch.setattr(checks, "verify_training_data", forbidden)
    result = checks.check_project(run_predictions=True)
    assert result["status"] == "ok", result["checks"]
    rows = [r for r in result["checks"] if r["enabled"]]
    assert len(rows) == 4
    for row in rows:
        assert row["prediction_smoke"]
        assert row["examples"] == ["minimal", "extended"]
        assert row["training_data"] == "not_checked"


def test_strict_check_reports_missing_sources_after_inference(monkeypatch):
    def missing(*args):
        raise ArtifactError("missing parquet")

    monkeypatch.setattr(checks, "verify_training_data", missing)
    result = checks.check_project(run_predictions=True, verify_training=True)
    assert result["errors"] == 4
    for row in result["checks"]:
        if row["enabled"]:
            assert row["prediction_smoke"]
            assert row["training_data"] == "error"
            assert row["error"] == "missing parquet"


def test_training_source_must_match_metadata(tmp_path):
    source = tmp_path / "training.parquet"
    source.write_bytes(b"synthetic test fixture")
    meta = {"data_source": {"path": source.name, "sha256": checks.file_sha256(source)}}
    checks.verify_training_data(meta, tmp_path)
    source.write_bytes(b"changed")
    with pytest.raises(ArtifactError, match="SHA-256"):
        checks.verify_training_data(meta, tmp_path)
    source.unlink()
    with pytest.raises(ArtifactError, match="Parquet"):
        checks.verify_training_data(meta, tmp_path)
