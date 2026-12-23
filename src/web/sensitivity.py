"""Read-only, bounded single-indicator sweeps on a saved analysis."""
import math

import pandas as pd

from src.indicators import ALIASES, CODES, rule
from . import versions
from .domain import Problem, identity, predict_rows, schema


def grid(base, spec, low, high):
    if low is None and high is None:
        if (spec.integer and spec.minimum is not None and spec.maximum is not None
                and spec.maximum - spec.minimum <= 20):
            return list(range(spec.minimum, spec.maximum + 1))
        step = abs(base) * .25 or 1
        if spec.integer:
            step = max(1, round(step))
        low, high = max(0 if base >= 0 else -math.inf, base - step), base + step
        if spec.minimum is not None:
            low = max(low, spec.minimum)
        if spec.maximum is not None:
            high = min(high, spec.maximum)
        low, high = min(base, float(f"{low:.12g}")), max(base, float(f"{high:.12g}"))
    if low is None or high is None or not low <= base <= high or low >= high:
        raise Problem(422, "invalid_range", "Укажите возрастающий диапазон, включающий исходное значение.")
    for x in (low, high):
        if reason := spec.error(x):
            raise Problem(422, "invalid_range", reason)
    xs = {low, base, high}
    for i in range(1, 20):
        x = low + (high - low) * (i / 20)
        x = float(round(x)) if spec.integer else float(f"{x:.14g}")
        if low < x < high and not math.isclose(x, base, rel_tol=1e-14):
            xs.add(x)
    return sorted(xs)


def sweep(snapshot, request, artifacts):
    inp = snapshot["input"]
    cohort, values = inp["cohort"], inp["values"]
    single = inp.get("model_mode") == "experimental"
    source = identity(cohort, artifacts)
    contract = schema(cohort, artifacts)
    changed = Problem(409, "model_changed", "Версия модели изменилась. Рассчитайте копию профиля.")
    exp = snapshot.get("experiment")
    if exp:
        info, candidate = versions.resolve(cohort, source, contract)
        if not candidate or exp["id"] != info["id"]:
            raise changed
    if snapshot["model"] != ({**source, "id": exp["id"]} if single else source):
        raise changed

    active = exp["used"] if single or inp.get("shared_only") else snapshot["quality"]["filled_feature_names"]
    numeric = {f["name"] for f in contract["features"] if f["type"] == "numeric"}
    features = [k for k in active if k in numeric and k not in CODES and rule(cohort, k).maximum != 1
                and not (exp and k in candidate.categories)]
    if not features:
        raise Problem(422, "no_numeric", "В расчёте нет заполненных числовых показателей для графика.")
    if exp:
        features.sort(key=lambda k: k not in exp["used"])
    key = request.feature if request.feature is not None else features[0]
    if key not in features:
        raise Problem(422, "invalid_feature", "Выберите числовой показатель из этого расчёта.")
    linked = [k for pair in ALIASES[cohort] if key in pair for k in pair if k != key and k in active]
    base = values[key]
    spec = rule(cohort, key)
    xs = grid(base, spec, request.low, request.high)
    fixed = {k: values[k] for k in active}
    rows = [dict(fixed, **dict.fromkeys([key, *linked], x)) for x in xs]
    original = None if single else predict_rows(cohort, artifacts, rows)
    experimental = None
    if exp:
        frame = versions.candidate_frame(candidate, fixed)
        batch = pd.concat([frame] * len(xs), ignore_index=True)
        for k in [key, *linked]:
            if k in batch:
                batch[k] = xs
        try:
            experimental = [versions.score_answer(candidate, score) for score in candidate.scores(batch)]
        except Exception as exc:
            raise Problem(422, "experiment_failed", "Не удалось рассчитать график для этого диапазона.") from exc
    if identity(cohort, artifacts) != source:
        raise changed
    points = [{"x": x, "primary": (original or experimental)[i],
               "secondary": experimental[i] if original and experimental else None} for i, x in enumerate(xs)]
    return dict(features=features, feature=key, linked=linked, baseline=base, points=points,
                minimum=spec.minimum, maximum=spec.maximum, integer=spec.integer)
