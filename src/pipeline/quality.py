"""Rules for the four reviewed coursework tables. No data-dependent feature selection here."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, GroupShuffleSplit

from src.indicators import rule
from src.pipeline.discrepancies import conflicting_mchc

FIRST = json.loads(Path(__file__).with_name("first_measurements.json").read_text("utf-8"))
PROTOCOL = "first-block-grouped-v1"


def prepare_table(df, cfg, target, *, review_scale=True):
    """Preserve raw data. Never impute an unknown outcome or patient identifier."""
    if not df.columns.is_unique or "patient_id" not in df:
        raise ValueError("Expected unique headers and patient_id")
    names = FIRST[cfg.cohort]
    if cfg.target_col in names or not set(names) <= set(df):
        raise ValueError("Source schema changed. Review first_measurements.json before training.")
    if cfg.task == "regression":
        valid = target.between(0, 24) & (target % 1 == 0)
    elif cfg.task == "classification":
        valid = target.isin([0, 1])
    else:
        valid = target.isin([f"ПостКовид_{i}" for i in range(4)])
    valid = valid.fillna(False)
    groups = df["patient_id"].astype("string").str.strip().replace("", pd.NA)
    eligible = valid & groups.notna()
    X = df.loc[eligible, names].copy()
    y = target.loc[eligible].copy()
    groups = groups.loc[eligible]
    invalid = {}
    for name in X:
        if name in cfg.cat_candidates:
            X[name] = X[name].astype("string").str.strip().replace("", pd.NA)
            continue
        values = pd.to_numeric(X[name], errors="coerce").astype(float)
        bounds = rule(cfg.cohort, name)
        bad = X[name].notna() & (~np.isfinite(values) | values.map(lambda v: bool(bounds.error(v))))
        if bad.any():
            invalid[name] = int(bad.sum())
        X[name] = values.mask(bad)
    if review_scale and cfg.cohort == "ihd":
        conflicts = conflicting_mchc(X)
        if conflicts.any():
            invalid["MCHC"] = invalid.get("MCHC", 0) + int(conflicts.sum())
            X.loc[conflicts, "MCHC"] = np.nan
    empty = X.isna().all(axis=1)
    repeated = X.assign(_id=groups, _target=y).duplicated() & ~empty
    keep = ~(empty | repeated)
    audit = {
        "source_rows": len(df), "missing_target": int(df[cfg.target_col].isna().sum()),
        "invalid_target": int((~valid & df[cfg.target_col].notna()).sum()),
        "missing_id_with_target": int((valid & ~eligible).sum()),
        "scale_review": review_scale, "masked_cells": invalid, "empty_profiles": int(empty.sum()), "duplicates": int(repeated.sum()),
        "eligible_rows": int(keep.sum()), "groups": int(groups[keep].nunique()),
    }
    return X[keep], y[keep], groups[keep], audit


def partitions(y, groups, classification, seed, validation_size, test_size, fold=None):
    """Plan by group and label only. Reject splits without each expected class."""
    labels = set(y) if classification else set()
    if not 0 < validation_size < 1 or not 0 < test_size < 1:
        raise ValueError("Invalid split sizes")
    if len(y) != len(groups) or groups.isna().any() or groups.nunique() < 3:
        raise ValueError("Insufficient independent groups")
    if fold is not None and (fold not in range(5) or test_size != 0.2):
        raise ValueError("Expected one of five outer folds")

    def covered(indices):
        return not classification or set(y.iloc[indices]) == labels

    for offset in range(100):
        state = seed + offset
        if fold is not None:
            splitter = (StratifiedGroupKFold if classification else GroupKFold)(
                n_splits=5, shuffle=True, random_state=state)
            splits = list(splitter.split(y, y, groups))
            if not all(covered(test) for _, test in splits):
                continue
            pool, test = splits[fold]
        else:
            splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=state)
            pool, test = next(splitter.split(y, y, groups))
            if not covered(test):
                continue
        inner = GroupShuffleSplit(n_splits=100, test_size=validation_size, random_state=state + 1)
        for a, b in inner.split(pool, groups=groups.iloc[pool]):
            train, val = pool[a], pool[b]
            if covered(train) and covered(val):
                parts = {"train": train, "validation": val, "test": test}
                meta = {"strategy": "grouped_5fold" if fold is not None else "patient_group_shuffle_split",
                        "group_column": "patient_id", "n_groups": int(groups.nunique()),
                        "fold": fold, "split_seed": state, "protocol": PROTOCOL}
                for key, idx in parts.items():
                    meta[f"n_{key}"] = len(idx)
                    meta[f"n_{key}_groups"] = int(groups.iloc[idx].nunique())
                    if classification:
                        meta[f"{key}_counts"] = {str(k): int(n) for k, n in y.iloc[idx].value_counts().items()}
                meta["partition_sha256"] = hashlib.sha256(json.dumps(
                    [idx.tolist() for idx in parts.values()]).encode()).hexdigest()
                return train, val, test, meta
        if fold is not None:
            break
    raise ValueError("No complete grouped partition. Check independent groups per class.")
