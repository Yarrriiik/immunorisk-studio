"""Generate a small aggregate report. Never publish fitted models or row-level data."""
import argparse
import json
from pathlib import Path

import numpy as np

from src.pipeline.train_all import COHORT_TARGETS


def primary(scores, task):
    if task == "regression":
        return scores["mae"]
    if task == "classification":
        return scores["f1"][1]
    return scores["macro_f1"]


def summarize(results, reference):
    report = {}
    for cohort, cfg in COHORT_TARGETS.items():
        data = results[cohort]
        old = reference["cohorts"][cohort]
        runs = data["runs"]
        if (data["n"] != old["n"] or data["task"] != cfg.task
                or [r["seed"] for r in runs] != [42, 43, 44]
                or [f["n"] for f in runs[0]["folds"]] != old["test_sizes"]):
            raise ValueError(f"{cohort}: inconsistent evaluation protocol")
        scores = {key: [primary(r["scores"][key], cfg.task) for r in runs] for key in runs[0]["scores"]}
        shared = set.intersection(*(set(r["always_selected"]) for r in runs))
        row = {
            "n": data["n"], "groups": data["groups"], "seeds": [r["seed"] for r in runs],
            "metric": {"regression": "MAE", "classification": "F1 positive",
                       "multiclass": "macro F1"}[cfg.task],
            "stage4_seed42": primary(old["model"], cfg.task),
            "same_train_rows_seed42": primary(data["matched_train"], cfg.task),
            "values_by_seed": scores,
            "nested_mean": float(np.mean(scores["nested"])),
            "masked_20pct_mean": float(np.mean([r["stress_mean"] for r in runs])),
            "inputs_in_all_15_fits": sorted(shared),
            "chosen_by_fold": [[f["recipe"] for f in r["folds"]] for r in runs],
            "refit_recipe": data["refit"]["recipe"],
            "refit_inputs": len(data["refit"]["features"]),
        }
        if cfg.task != "regression":
            row["labels"] = data["labels"]
            row["confusions"] = [r["scores"]["nested"]["confusion"] for r in runs]
            row["matched_confusion"] = data["matched_train"]["confusion"]
        if cfg.task == "classification":
            row["thresholds"] = [[f["threshold"] for f in r["folds"]] for r in runs]
            row["average_precision"] = [r["scores"]["nested"]["average_precision"] for r in runs]
            row["refit_threshold"] = data["refit"]["threshold"]
        report[cohort] = row
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    reports = Path(__file__).resolve().parents[1] / "reports"
    previous = json.loads((reports / "grouped_evaluation.json").read_text("utf-8"))
    report = summarize(json.loads(args.results.read_text("utf-8")), previous)
    (reports / "model_selection.json").write_bytes(
        (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
