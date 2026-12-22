"""Nested group validation and private research refits for the four cohorts."""
import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, mean_absolute_error, root_mean_squared_error
from threadpoolctl import threadpool_limits

from scripts.check_project import verify_training_data
from scripts.evaluate_quality import classification_scores
from src.pipeline.quality import partitions, prepare_table
from src.pipeline.selection import Candidate, tune
from src.pipeline.train_all import (
    COHORT_TARGETS, DEFAULT_PRIVATE_DATA_DIR, PROJECT_ROOT, _clean_binary_target, _clean_multiclass_target,
)
from src.predict import load_artifacts


def metrics(y, pred, task):
    if task == "regression":
        return {"mae": float(mean_absolute_error(y, pred)), "rmse": float(root_mean_squared_error(y, pred))}
    return classification_scores(confusion_matrix(y, pred, labels=sorted(y.unique())))


def evaluate(X, y, groups, task, seed):
    pooled, folds, selected = {}, [], Counter()
    dtype = float if task == 'regression' else y.to_numpy().dtype
    seen = np.zeros(len(y), dtype=int)
    rng = np.random.default_rng(seed)
    for fold in range(5):
        a, b, test, _ = partitions(y, groups, task != "regression", seed, .2, .2, fold)
        pool = np.sort(np.r_[a, b])
        if set(groups.iloc[pool]) & set(groups.iloc[test]):
            raise ValueError("Group overlap")
        seen[test] += 1
        train = X.iloc[pool]
        chosen, thresholds = tune(train, y.iloc[pool], groups.iloc[pool], task, seed + fold)
        for recipe, threshold in thresholds.items():
            model = Candidate(recipe, task).fit(train, y.iloc[pool])
            model.threshold = threshold
            holdout = X.iloc[test]
            pred = model.predict(holdout)
            pooled.setdefault(recipe.name, np.empty(len(y), dtype=dtype))[test] = pred
            if recipe != chosen:
                continue
            pooled.setdefault("nested", np.empty(len(y), dtype=dtype))[test] = pred
            selected.update(model.features)
            detail = {"recipe": recipe.name, "inputs": len(model.features), "n": len(test),
                      "metrics": metrics(y.iloc[test], pred, task)}
            if task == "classification":
                detail["threshold"] = threshold
            folds.append(detail)
            for i in range(10):
                masked = holdout.mask(rng.random(holdout.shape) < .20)
                pooled.setdefault(f"stress_{i}", np.empty(len(y), dtype=dtype))[test] = model.predict(masked)
    if not (seen == 1).all():
        raise ValueError("Invalid outer coverage")
    results = {key: metrics(y, pred, task) for key, pred in pooled.items()}
    key = "mae" if task == "regression" else "f1" if task == "classification" else "macro_f1"
    values = [results.pop(f"stress_{i}")[key] for i in range(10)]
    if key == "f1":
        values = [v[1] for v in values]
    return {"seed": seed, "folds": folds, "scores": results, "stress_mean": float(np.mean(values)),
            "always_selected": sorted(k for k, n in selected.items() if n == 5)}


def run(cohort, folder, seeds):
    cfg = COHORT_TARGETS[cohort]
    meta = load_artifacts(cohort).meta
    verify_training_data(meta, PROJECT_ROOT, DEFAULT_PRIVATE_DATA_DIR)
    raw = pd.read_parquet(DEFAULT_PRIVATE_DATA_DIR / f"{cohort}.parquet")
    target = raw[cfg.target_col]
    if cfg.task == "classification":
        target = _clean_binary_target(target)
    elif cfg.task == "multiclass":
        target = _clean_multiclass_target(target)
    X, y, groups, audit = prepare_table(raw, cfg, target)
    results = [evaluate(X, y, groups, cfg.task, seed) for seed in seeds]
    choice, thresholds = tune(X, y, groups, cfg.task, seeds[0])
    model = Candidate(choice, cfg.task).fit(X, y)
    model.threshold = thresholds[choice]
    path = folder / f"{cohort}.joblib"
    joblib.dump(model, path, compress=3)
    # Only reopen the file just created in this private, new directory.
    restored = joblib.load(path)
    np.testing.assert_allclose(model.scores(X), restored.scores(X[model.features]))
    np.testing.assert_array_equal(model.predict(X), restored.predict(X[model.features]))
    return {"n": len(y), "groups": audit["groups"], "runs": results, "task": cfg.task,
            "refit": {"recipe": choice.name, "features": model.features,
                      "threshold": model.threshold if cfg.task == "classification" else None}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="New directory name under private_data/validation")
    parser.add_argument("--cohort", action="append", choices=list(COHORT_TARGETS))
    args = parser.parse_args()
    if not args.name.replace("-", "").replace("_", "").isalnum():
        parser.error("Use letters, digits, hyphens or underscores")
    folder = PROJECT_ROOT / "private_data" / "validation" / args.name
    folder.mkdir(parents=True, exist_ok=False)
    report = {}
    with threadpool_limits(limits=1):
        for cohort in args.cohort or COHORT_TARGETS:
            result = run(cohort, folder, [42, 43, 44])
            report[cohort] = result
            print(cohort, result["refit"]["recipe"], len(result["refit"]["features"]), flush=True)
            (folder / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                            allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
