"""Paired sensitivity checks. Outputs are aggregate counts and metrics only."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.check_project import verify_training_data
from scripts.improve_models import metrics
from src.pipeline.convert_all import COHORT_FILES, DATA_RAW, clean_cell, clean_source_cell, normalize_colname, pick_main_sheet
from src.pipeline.discrepancies import conflicting_mchc
from src.pipeline.quality import partitions, prepare_table
from src.pipeline.selection import Candidate, tune
from src.pipeline.train_all import (
    COHORT_TARGETS, DEFAULT_PRIVATE_DATA_DIR, PROJECT_ROOT, _clean_binary_target, _clean_multiclass_target,
)
from src.predict import load_artifacts

CODES_UNCERTAIN = ["Причина перитонита", "Сопутствующая патология",
                   "Продолжительность заболевания до госпитализации"]


def load(cohort):
    cfg = COHORT_TARGETS[cohort]
    art = load_artifacts(cohort)
    verify_training_data(art.meta, PROJECT_ROOT, DEFAULT_PRIVATE_DATA_DIR)
    raw = pd.read_parquet(DEFAULT_PRIVATE_DATA_DIR / f"{cohort}.parquet")
    target = raw[cfg.target_col]
    if cfg.task == "classification":
        target = _clean_binary_target(target)
    elif cfg.task == "multiclass":
        target = _clean_multiclass_target(target)
    X, y, groups, _ = prepare_table(raw, cfg, target, review_scale=False)
    return art, raw.loc[X.index].copy(), X, y, groups


def pq_repair(raw):
    """Align the formatting repair with the verified training export before scoring."""
    column = "Интервал PQ мс."
    path = DATA_RAW / COHORT_FILES["ihd"]
    source = pd.read_excel(path, sheet_name=pick_main_sheet(path))
    source.columns = [normalize_colname(c) for c in source]
    source = source.loc[raw.index]
    ids = next(c for c in ["№", "Пор.№", "Л №", "ID", "№ баз.", "номер", "patient_id"] if c in source)
    if not source[ids].eq(raw.patient_id).fillna(False).all():
        raise ValueError("Source order changed")
    old = source[column].map(clean_cell)
    if not np.allclose(pd.to_numeric(old, errors="coerce"), raw[column], equal_nan=True):
        raise ValueError("PQ baseline changed")
    cleaned = old.map(lambda v: clean_source_cell("ihd", column, v))
    return pd.to_numeric(cleaned, errors="coerce")


def variations(cohort, raw, X):
    yield "baseline", X
    if cohort == "ihd":
        masked = X.copy()
        masked.loc[conflicting_mchc(X), "MCHC"] = np.nan
        yield "mask_scale_conflict", masked
        yield "reviewed_ihd", masked.assign(**{"Интервал PQ мс.": pq_repair(raw)})
    elif cohort == "peritonitis":
        yield "omit_disputed_codes", X.drop(columns=CODES_UNCERTAIN)
        yield "omit_cd4", X.drop(columns=["CD3+CD4+", "CD3+CD4+abs"])
    elif cohort == "sepsis":
        yield "omit_mchc", X.drop(columns=[c for c in X if c.startswith("MCHC ")])
    else:
        # Diagnostic only. Do not reintroduce the age/missingness proxy in production.
        yield "add_age", X.assign(age=raw["лет"])


def grouped(X, y, groups, task, seed):
    predictions = np.empty(len(y), dtype=float if task == "regression" else y.to_numpy().dtype)
    seen = np.zeros(len(y), dtype=int)
    for fold in range(5):
        a, b, test, _ = partitions(y, groups, task != "regression", seed, .2, .2, fold)
        pool = np.sort(np.r_[a, b])
        if set(groups.iloc[pool]) & set(groups.iloc[test]):
            raise ValueError("Group overlap")
        train, labels = X.iloc[pool], y.iloc[pool]
        choice, thresholds = tune(train, labels, groups.iloc[pool], task, seed + fold)
        fitted = Candidate(choice, task).fit(train, labels)
        fitted.threshold = thresholds[choice]
        predictions[test] = fitted.predict(X.iloc[test])
        seen[test] += 1
    if not (seen == 1).all():
        raise ValueError("Incomplete test coverage")
    result = metrics(y, predictions, task)
    if task == "classification":
        return result["f1"][1]
    return result["mae" if task == "regression" else "macro_f1"]


def evaluate(cohort):
    art, raw, X, y, groups = load(cohort)
    return {name: [round(float(grouped(frame, y, groups, art.task, seed)), 6)
                   for seed in (42, 43, 44)]
            for name, frame in variations(cohort, raw, X)}


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        for cohort in COHORT_TARGETS:
            print(json.dumps({cohort: evaluate(cohort)}, allow_nan=False), flush=True)
