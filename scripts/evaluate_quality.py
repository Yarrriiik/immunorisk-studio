"""Grouped out-of-fold evaluation on verified private inputs. No row-level exports."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_project import verify_training_data
from src.pipeline.train_all import (
    ARTIFACTS, COHORT_TARGETS, DEFAULT_PRIVATE_DATA_DIR, PROJECT_ROOT, train_one,
)
from src.predict import load_artifacts, predict_df
from src.synthetic import build_record
import pandas as pd


def classification_scores(matrix):
    cm = np.asarray(matrix)
    actual, predicted, hits = cm.sum(1), cm.sum(0), cm.diagonal()
    recall = hits / actual
    precision = hits / np.maximum(predicted, 1)
    f1 = 2 * hits / (actual + predicted)
    return dict(confusion=cm.tolist(), accuracy=float(hits.sum() / cm.sum()),
                balanced_accuracy=float(recall.mean()), recall=recall.tolist(),
                precision=precision.tolist(), f1=f1.tolist(), macro_f1=float(f1.mean()))


def aggregate(rows):
    n = sum(r["split"]["n_test"] for r in rows)
    if n != rows[0]["n_rows"] or len({r["split"]["split_seed"] for r in rows}) != 1:
        raise ValueError("Incomplete outer partition")
    summary = {"quality": rows[0]["quality"], "n": n,
               "feature_counts": [r["n_features"] for r in rows],
               "test_sizes": [r["split"]["n_test"] for r in rows]}
    if rows[0]["task"] != "regression":
        summary["labels"] = rows[0]["class_labels"]
        if any(r["class_labels"] != summary["labels"] for r in rows):
            raise ValueError("Inconsistent labels")
        if rows[0]["task"] == "classification":
            summary["thresholds"] = [r["best_thr"] for r in rows]
    for key in ("model", "baseline", "missing_only"):
        scores = [r if key == "model" else r[key] for r in rows]
        if rows[0]["task"] == "regression":
            values = [r["mae"] for r in scores]
            result = {"mae_by_fold": values, "mae": float(np.average(values, weights=summary["test_sizes"]))}
            if key != "missing_only":
                result["rmse"] = float(np.sqrt(np.average(
                    [r["rmse"] ** 2 for r in scores], weights=summary["test_sizes"])))
        else:
            result = classification_scores(np.sum([r["confusion"] for r in scores], axis=0))
        summary[key] = result
    return summary


def evaluate(output: Path):
    for cohort in COHORT_TARGETS:
        verify_training_data(load_artifacts(cohort).meta, PROJECT_ROOT, DEFAULT_PRIVATE_DATA_DIR)
    output.mkdir(parents=True, exist_ok=False)
    report = {"iterations": 500, "patience": 60, "seed": 42, "folds": 5, "cohorts": {}}
    for cohort, cfg in COHORT_TARGETS.items():
        rows = []
        for fold in [None, *range(5)]:
            root = output / ("holdout" if fold is None else f"fold-{fold}")
            row = train_one(cfg, fold=fold, iterations=report["iterations"],
                            early_stopping_rounds=report["patience"], seed=report["seed"],
                            artifacts_dir=root / "artifacts", reports_dir=root / "reports")
            if row["status"] != "ok":
                raise ValueError(f"{cohort}: {row['status']}")
            for variant in ("minimal", "extended"):
                predict_df(cohort, pd.DataFrame([build_record(row, variant)]), root / "artifacts")
            if fold is not None:
                rows.append(row)
        report["cohorts"][cohort] = aggregate(rows)
        print(cohort, "verified", flush=True)
    (output / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                       allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for private candidates")
    evaluate(parser.parse_args().output)
