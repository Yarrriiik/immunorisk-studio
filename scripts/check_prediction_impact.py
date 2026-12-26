"""Sensitivity of the eight installed models on the same historical profiles.

This intentionally replays historical values (including rejected cells) offline.
It never calls a write API and exports no profile, label or individual prediction.
"""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.evaluate_discrepancies import CODES_UNCERTAIN, load, pq_repair
from src.pipeline.discrepancies import conflicting_mchc
from src.pipeline.feature_cleaning import sanitize_for_catboost
from src.web import domain, versions


def changed_inputs(cohort, df):
    def without(names, rows=None):
        changed = df.copy()
        changed.loc[slice(None) if rows is None else rows, names] = np.nan
        return changed

    if cohort == "sepsis":
        mch = "MCH Среднее содержание гемоглобина в эритр..1"
        yield "negative_mch", without([mch], df[mch] < 0)
        yield "omit_unverified_sex_repeat", without(["Пол.1"])
        name = "MCHC Средняя концентрация гемоглобина в эритр."
        yield "stress_wrong_scale", df.assign(**{name: df[name] * 10})
    elif cohort == "peritonitis":
        yield "invalid_percent", without(["fag_neut_low%"], df["fag_neut_low%"] > 100)
        yield "omit_disputed_codes", without(CODES_UNCERTAIN)
        for name in CODES_UNCERTAIN + ["SIRS", "MIP", "Степень тяжести", "Количество операций"]:
            yield "omit_" + name, without([name])
        yield "omit_cd4", without(["CD3+CD4+", "CD3+CD4+abs"])
    elif cohort == "ihd":
        mask = conflicting_mchc(df)
        yield "mask_scale_conflict", without(["MCHC"], mask)
        changed = df.copy()
        changed.loc[mask, "MCHC"] *= 10
        yield "stress_rescale_flagged", changed
        yield "stress_wrong_scale", df.assign(MCHC=df["MCHC"] / 10)
        changed = df.copy()
        for suffix in ("", ".1", ".2"):
            hct = "гематокрит" + suffix
            expected = df["гемоглобин" + suffix] * df["MCV" + suffix] / df["MCH" + suffix] / 10
            changed.loc[(df[hct] - expected).abs() > .5, hct] = np.nan
        yield "mask_discordant_hct", changed
        yield "stress_sex_case", df.assign(sex=df.sex.str.lower())
    else:
        yield "omit_sex", without(["пол", "sex"])
        yield "omit_age", without(["лет"])
        yield "omit_unnamed", without(["Пусто_2"])


def compare(before, after, task, threshold=None):
    if not np.isfinite(before).all() or not np.isfinite(after).all() or before.shape != after.shape:
        raise ValueError("Invalid prediction pairs")
    delta = np.abs(after - before)
    if task == "multiclass":
        delta = delta.max(axis=1)
    if task != "regression":
        delta *= 100
    result = {"changed": int((delta > 1e-8).sum()), "mean": round(float(delta.mean()), 6),
              "max": round(float(delta.max()), 6)}
    if task == "classification":
        result["flips"] = int(((before >= threshold) != (after >= threshold)).sum())
    if task == "multiclass":
        result["flips"] = int((before.argmax(axis=1) != after.argmax(axis=1)).sum())
    return result


def run(cohort):
    art, raw, _, _, _ = load(cohort)
    root = domain.ROOT / "artifacts"
    _, candidate = versions.resolve(cohort, domain.identity(cohort, root), domain.schema(cohort, root))
    if candidate is None:
        raise RuntimeError("Registered candidate is required")

    def predict(frame, experimental):
        if experimental:
            output = candidate.scores(frame[candidate.features])
            model = candidate.model
        else:
            model = art.model
            X = sanitize_for_catboost(frame[art.features], art.cat_features)
            method = model.predict if art.task == "regression" else model.predict_proba
            output = method(X, thread_count=1)
        if art.task == "classification":
            return output[:, list(model.classes_).index(1)]
        return np.asarray(output)

    result = {"rows": len(raw)}
    frame = raw[art.features]
    scenarios = dict(changed_inputs(cohort, frame))
    if cohort == "ihd":
        pq = pq_repair(raw)
        scenarios["repair_pq"] = frame.assign(**{"Интервал PQ мс.": pq})
        scenarios["reviewed_ihd"] = scenarios["mask_scale_conflict"].assign(**{"Интервал PQ мс.": pq})
    for experimental in (False, True):
        base = predict(frame, experimental)
        threshold = candidate.threshold if experimental else art.metrics.get("best_thr")
        checks = {}
        for label, changed in scenarios.items():
            if label == "stress_sex_case" and experimental:
                # The web validator already refused unknown candidate categories.
                continue
            after = predict(changed, experimental)
            checks[label] = compare(base, after, art.task, threshold)
        result["experimental" if experimental else "catboost"] = checks
    return result


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        print(json.dumps({c: run(c) for c in domain.NAMES}, ensure_ascii=False, allow_nan=False, indent=2))
