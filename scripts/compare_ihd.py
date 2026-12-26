"""Replay the previous IHD training protocol across the same three grouped splits."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.check_project import verify_training_data
from scripts.evaluate_quality import aggregate
from src.pipeline.train_all import COHORT_TARGETS, DEFAULT_PRIVATE_DATA_DIR, PROJECT_ROOT, train_one
from src.predict import load_artifacts


def compare():
    verify_training_data(load_artifacts("ihd").meta, PROJECT_ROOT, DEFAULT_PRIVATE_DATA_DIR)
    previous = json.loads((PROJECT_ROOT / "reports/grouped_evaluation.json").read_text("utf-8"))
    report = []
    with TemporaryDirectory(dir=DEFAULT_PRIVATE_DATA_DIR.parent) as tmp:
        for seed in (42, 43, 44):
            rows = [train_one(COHORT_TARGETS["ihd"], seed=seed, fold=fold,
                              iterations=previous["iterations"], early_stopping_rounds=previous["patience"],
                              artifacts_dir=Path(tmp) / "models", reports_dir=Path(tmp) / "reports")
                    for fold in range(5)]
            summary = aggregate(rows)
            if seed == 42 and summary["model"] != previous["cohorts"]["ihd"]["model"]:
                raise ValueError("Reference results differ")
            report.append({"seed": seed, "test_sizes": summary["test_sizes"],
                           "thresholds": summary["thresholds"], **summary["model"]})
    return report


if __name__ == "__main__":
    path = PROJECT_ROOT / "reports/ihd_repeat.json"
    path.write_bytes((json.dumps(compare(), indent=2, allow_nan=False) + "\n").encode())
