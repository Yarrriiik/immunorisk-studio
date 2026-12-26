"""Exploratory sensitivity check, using the same outer splits as evaluate_quality."""
import json

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.check_project import verify_training_data
from scripts.evaluate_quality import classification_scores
from src.pipeline.quality import partitions, prepare_table
from src.pipeline.train_all import COHORT_TARGETS, DEFAULT_PRIVATE_DATA_DIR, PROJECT_ROOT, _clean_binary_target, _clean_multiclass_target
from src.predict import load_artifacts


def dense_numeric(X, train):
    numeric = X.select_dtypes(include="number")
    sample = numeric.iloc[train]
    keep = (sample.notna().mean() >= 0.9) & (sample.nunique() > 1)
    if not keep.any():
        raise ValueError("No dense numeric features")
    return numeric.loc[:, keep]


def check(cohort):
    cfg = COHORT_TARGETS[cohort]
    verify_training_data(load_artifacts(cohort).meta, PROJECT_ROOT, DEFAULT_PRIVATE_DATA_DIR)
    raw = pd.read_parquet(DEFAULT_PRIVATE_DATA_DIR / f"{cohort}.parquet")
    target = raw[cfg.target_col]
    if cfg.task == "classification":
        target = _clean_binary_target(target)
    elif cfg.task == "multiclass":
        target = _clean_multiclass_target(target)
    X, y, groups, _ = prepare_table(raw, cfg, target)
    classification = cfg.task != "regression"
    predictions, truth, counts = [], [], []
    for fold in range(5):
        train, _, test, _ = partitions(y, groups, classification, 42, .2, .2, fold)
        dense = dense_numeric(X, train)
        counts.append(dense.shape[1])
        estimator = (LogisticRegression(class_weight="balanced", max_iter=2000, C=1)
                     if classification else Ridge(alpha=1))
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)
        model.fit(dense.iloc[train], y.iloc[train])
        predictions.extend(model.predict(dense.iloc[test]))
        truth.extend(y.iloc[test])
    metrics = (classification_scores(confusion_matrix(truth, predictions, labels=sorted(y.unique())))
               if classification else {"mae": float(mean_absolute_error(truth, predictions))})
    return {"feature_counts": counts, **metrics}


if __name__ == "__main__":
    print(json.dumps({c: check(c) for c in COHORT_TARGETS}, allow_nan=False, indent=2))
