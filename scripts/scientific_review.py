"""Paired, grouped evaluation. Only aggregate outputs, no deployed model changes."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.evaluate_discrepancies import CODES_UNCERTAIN, load, pq_repair
from scripts.improve_models import metrics
from src.pipeline.quality import partitions, prepare_table
from src.pipeline.selection import Candidate, Recipe, decisions, tune
from src.pipeline.train_all import COHORT_TARGETS, PROJECT_ROOT

COHORTS = ("ihd", "il2_postcovid", "sepsis", "peritonitis")
BLENDS = {"classification": "blend_binary", "multiclass": "blend_multi", "regression": "blend_reg"}
SOFA_INPUTS = ["Шкала Глазго", "PLT Тромбоциты", "Креатинин", "Билирубин общий"]


def reviewed(cohort):
    _, raw, _, target, groups = load(cohort)
    if cohort == "ihd":
        raw["Интервал PQ мс."] = pq_repair(raw)
    X, y, ids, _ = prepare_table(raw, COHORT_TARGETS[cohort], target)
    if not ids.equals(groups) or not y.equals(target):
        raise ValueError("Reviewed inputs changed the study population")
    return X, y, ids


def folds(y, groups, classification, seed):
    seen = np.zeros(len(y), dtype=int)
    result = []
    for i in range(5):
        a, b, test, meta = partitions(y, groups, classification, seed, .2, .2, i)
        train = np.sort(np.r_[a, b])
        if set(groups.iloc[train]) & set(groups.iloc[test]):
            raise ValueError("Group leakage")
        seen[test] += 1
        result.append((train, test, meta["split_seed"]))
    if not (seen == 1).all() or len({s for _, _, s in result}) != 1:
        raise ValueError("Inconsistent outer folds")
    return result


def compare(X, y, groups, cohort, seed, plan):
    task = COHORT_TARGETS[cohort].task
    reg = task == "regression"
    labels = [] if reg else sorted(y.unique())
    blend = Recipe(BLENDS[task], .8)
    variants = {"nested": X, "blend": X, "missing_only": X.isna().astype(float)}
    if cohort == "il2_postcovid":
        variants["complete_train"] = X
    if cohort == "sepsis":
        variants["without_sofa_inputs"] = X.drop(columns=SOFA_INPUTS)
    if cohort == "peritonitis":
        variants["without_codes"] = X.drop(columns=CODES_UNCERTAIN)
    scores, preds = {}, {}
    thresholds = []
    for fold, (train, test, _) in enumerate(plan):
        yt, gt = y.iloc[train], groups.iloc[train]
        rates = yt.value_counts(normalize=True)
        reference = np.median(yt) if reg else rates.reindex(labels).to_numpy()
        for key in ["reference", *variants]:
            value, cutoff = reference, .5
            if key != "reference":
                frame = variants[key].iloc[train]
                # With no variable missingness, keep the training prior.
                if key != "missing_only" or frame.nunique().gt(1).any():
                    if key == "complete_train":
                        choice = Recipe(blend.name, 1.)
                    elif key == "nested" or (task == "classification" and key != "missing_only"):
                        choice, cuts = tune(frame, yt, gt, task, seed + fold,
                                            candidates=None if key == "nested" else [blend])
                        cutoff = cuts[choice]
                    else:
                        choice = blend
                    model = Candidate(choice, task).fit(frame, yt)
                    if not reg and list(model.model.classes_) != labels:
                        raise ValueError("Unexpected class order")
                    value = model.scores(variants[key].iloc[test])
            shape = len(y) if reg else (len(y), len(labels))
            arr = scores.setdefault(key, np.full(shape, np.nan))
            arr[test] = value
            pred = preds.setdefault(key, np.empty(len(y), dtype=float if reg else y.to_numpy().dtype))
            pred[test] = arr[test] if reg else decisions(arr[test], labels, cutoff)
            if task == "classification" and key in ("nested", "blend"):
                thresholds.append((key, cutoff))
    summary = {}
    for key, arr in scores.items():
        if not np.isfinite(arr).all():
            raise ValueError("Missing out-of-fold predictions")
        row = metrics(y, preds[key], task)
        if reg:
            row["bias"] = float(np.mean(arr - y.to_numpy()))
        else:
            truth = y.to_numpy()[:, None] == np.asarray(labels)
            row["brier"] = float(np.mean(((arr - truth) ** 2).sum(axis=1)) / (2 if len(labels) == 2 else 1))
            row["mean_probability"] = arr.mean(axis=0).tolist()
            if task == "classification":
                row["average_precision"] = float(average_precision_score(y, arr[:, 1]))
                row["auc"] = float(roc_auc_score(y, arr[:, 1]))
                row["thresholds"] = [t for k, t in thresholds if k == key]
        summary[key] = row
    return summary, preds


def paired_uncertainty(y, groups, repeats, task, draws=2000):
    """Conditional sensitivity to case mix, keeping fitted OOF predictions fixed."""
    truth = y.to_numpy()
    ids, unique = pd.factorize(groups)
    if (ids < 0).any() or not len(unique):
        raise ValueError("Missing groups")
    n = len(unique)
    weights = np.random.default_rng(2026).multinomial(n, np.full(n, 1 / n), size=draws)[:, ids]
    if task != "regression":
        labels = sorted(y.unique())
        keep = np.logical_and.reduce([weights[:, truth == label].sum(1) > 0 for label in labels])
        weights = weights[keep]
        if not len(weights):
            raise ValueError("No complete resamples")

    def metric(pred):
        if task == "regression":
            return (weights @ np.abs(truth - pred)) / weights.sum(1)
        values = []
        for label in ([1] if task == "classification" else labels):
            actual, chosen = truth == label, pred == label
            denom = weights @ actual + weights @ chosen
            values.append(2 * (weights @ (actual & chosen)) / denom)
        return np.mean(values, axis=0)

    delta = np.mean([metric(p["blend"]) - metric(p["nested"]) for p in repeats], axis=0)
    return {"draws": draws, "complete": len(weights),
            "blend_minus_nested_p025_p975": np.quantile(delta, [.025, .975]).tolist()}


def run(cohort):
    X, y, groups = reviewed(cohort)
    task = COHORT_TARGETS[cohort].task
    runs, used, repeats = [], set(), []
    seed = 42
    while len(runs) < 3:
        if seed > 342:
            raise ValueError("Could not obtain three distinct partitions")
        plan = folds(y, groups, task != "regression", seed)
        actual = plan[0][2]
        signature = frozenset(frozenset(test) for _, test, _ in plan)
        if signature not in used:
            used.add(signature)
            result, preds = compare(X, y, groups, cohort, actual, plan)
            repeats.append(preds)
            runs.append({"seed": actual, "scores": result})
            print(cohort, actual, flush=True)
        seed = actual + 1
    report = {"rows": len(y), "groups": groups.nunique(), "inputs": X.shape[1], "runs": runs}
    report["paired"] = paired_uncertainty(y, groups, repeats, task)
    if cohort == "il2_postcovid":
        contrast = [{"blend": p["blend"], "nested": p["missing_only"]} for p in repeats]
        report["paired"]["blend_minus_missing_p025_p975"] = paired_uncertainty(
            y, groups, contrast, task)["blend_minus_nested_p025_p975"]
    if task == "classification":
        report["always_positive_f1"] = metrics(y, np.ones(len(y)), task)["f1"][1]
    if task != "regression":
        report["counts"] = {str(k): int(n) for k, n in y.value_counts().sort_index().items()}
    return report


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        output = {cohort: run(cohort) for cohort in COHORTS}
    (PROJECT_ROOT / "reports" / "scientific_review.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
