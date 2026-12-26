"""Local deterministic sensitivity of one prediction. No inference about accuracy."""
import logging
import math
from dataclasses import dataclass

import pandas as pd

from src.indicators import ALIASES, rule
from . import versions
from .models import Stability

LOG = logging.getLogger("immunorisk.web")


@dataclass(frozen=True)
class Trial:
    fields: tuple[str, ...]
    value: float | None = None


def trials(cohort, values, minimum, required, categories):
    """Treat filled aliases as one measurement. Preserve repeat measurements."""
    aliases = {key: pair for pair in ALIASES[cohort] for key in pair}
    seen = set()
    for key in sorted(values):
        if key in seen:
            continue
        fields = tuple(k for k in aliases.get(key, (key,)) if k in values)
        seen.update(fields)
        if len(values) - len(fields) >= minimum and required.isdisjoint(fields):
            yield Trial(fields)

        spec = rule(cohort, key)
        if not spec.unit or not categories.isdisjoint(fields):
            continue
        base = values[key]
        step = 1 if spec.integer else abs(base) * .1
        for value in (base - step, base + step):
            if (value != base and math.isfinite(value)
                    and all(not rule(cohort, k).error(value) for k in fields)):
                yield Trial(fields, value)


def shift(base, answer):
    """Absolute SOFA difference or probability difference on a fixed label."""
    if base["task"] != answer["task"]:
        raise ValueError("Incompatible tasks")
    if base["task"] == "regression":
        return abs(answer["value"] - base["value"])
    if base["task"] == "classification":
        return abs(answer["positive_probability"] - base["positive_probability"])
    label = base["predicted_label"]

    def probability(item):
        return next(v["probability"] for v in item["probabilities"] if v["label"] == label)

    return abs(probability(answer) - probability(base))


def summarize(source, baseline, plan, answers):
    examples = []
    for trial, answer in zip(plan, answers, strict=True):
        difference = shift(baseline, answer)
        if not math.isfinite(difference):
            raise ValueError("Nonfinite shift")
        examples.append(dict(fields=list(trial.fields), value=trial.value, prediction=answer,
                             shift=difference, flipped=baseline.get("predicted_label") != answer.get("predicted_label")))
    # Always keep a changed class even when another check has a larger shift.
    ranked = sorted(examples, key=lambda x: -x["shift"])
    highlights = []
    for group in ([x for x in ranked if x["flipped"]],
                  [x for x in ranked if x["value"] is None],
                  [x for x in ranked if x["value"] is not None]):
        if group and group[0] not in highlights and (group[0]["shift"] > 1e-12 or group[0]["flipped"]):
            highlights.append(group[0])
    omissions = sum(t.value is None for t in plan)
    return Stability(source=source, status="ready" if plan else "insufficient",
                     omissions=omissions, variations=len(plan) - omissions,
                     flips=sum(x["flipped"] for x in examples),
                     max_shift=ranked[0]["shift"] if ranked else None, examples=highlights)


def evaluate(source, snapshot, contract, candidate, predict):
    exp = snapshot.get("experiment")
    experimental = source == "experimental"
    inp = snapshot["input"]
    active = (exp["used"] if experimental or inp.get("shared_only")
              else snapshot["quality"]["filled_feature_names"])
    values = {k: inp["values"][k] for k in active}
    baseline = (exp if experimental else snapshot)["prediction"]
    required = {f["name"] for f in contract["features"] if f["required"]}
    categories = {f["name"] for f in contract["features"] if f["type"] == "categorical"}
    if experimental:
        categories.update(candidate.categories)
    plan = list(trials(inp["cohort"], values, contract["min_present_features"], required, categories))
    if not plan:
        return summarize(source, baseline, [], [])

    # One batch per version including a control row. Use the same category
    # encoding, threshold and preprocessing as the displayed prediction.
    frame = versions.candidate_frame(candidate, values) if experimental else pd.DataFrame([values])
    batch = frame.loc[[0] * (len(plan) + 1)].reset_index(drop=True)
    for i, trial in enumerate(plan, 1):
        for key in trial.fields:
            batch.at[i, key] = trial.value
    if experimental:
        results = [versions.score_answer(candidate, x) for x in candidate.scores(batch)]
    else:
        results = predict(batch)
    if shift(baseline, results[0]) > 1e-8 or baseline.get("predicted_label") != results[0].get("predicted_label"):
        raise ValueError("Base prediction changed")
    return summarize(source, baseline, plan, results[1:])


def attach(snapshot, contract, candidate, predict):
    mode = snapshot["input"].get("model_mode", "original")
    reports = []
    for source in (("original", "experimental") if mode == "both" else (mode,)):
        try:
            report = evaluate(source, snapshot, contract, candidate, predict)
        except Exception as exc:
            LOG.warning("Stability check failed for %s (%s)", source, type(exc).__name__)
            report = Stability(source=source, status="unavailable")
        reports.append(report.model_dump())
    snapshot["stability"] = reports
