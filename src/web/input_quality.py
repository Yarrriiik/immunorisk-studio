"""Descriptive coverage and range flags. Never export reference rows or extrema."""
from functools import lru_cache
import hashlib
import json
import math
from io import BytesIO
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.indicators import CODES, rule
from src.pipeline.discrepancies import conflicting_mchc
from src.predict import load_artifacts

DIRECTORY = Path(__file__).resolve().parents[2] / "private_data" / "prepared"
PORTABLE = Path(__file__).resolve().parents[2] / "portable" / "ranges"
LOG = logging.getLogger("immunorisk.web")


def _limits(frame, cohort=None, minimum=5):
    numbers = frame.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
    if cohort:
        if cohort == "ihd" and "MCHC" in numbers:
            numbers.loc[conflicting_mchc(numbers), "MCHC"] = np.nan
        for key in numbers:
            spec = rule(cohort, key)
            if spec.minimum is not None or spec.maximum is not None or spec.integer:
                numbers.loc[numbers[key].notna() & numbers[key].map(
                    lambda v: False if pd.isna(v) else bool(spec.error(v))), key] = np.nan
    counts, low, high = numbers.count(), numbers.min(), numbers.max()
    return {k: (float(low[k]), float(high[k])) for k in numbers if counts[k] >= minimum and k not in CODES}


@lru_cache(maxsize=8)
def _reference(path, cohort, digest, stamp, experimental, minimum=5):
    from src.pipeline.train_all import COHORT_TARGETS, _clean_binary_target, _clean_multiclass_target
    from src.pipeline.quality import prepare_table

    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        return None
    raw = pd.read_parquet(BytesIO(payload))
    cfg = COHORT_TARGETS[cohort]
    target = raw[cfg.target_col]
    if cfg.task == "classification":
        target = _clean_binary_target(target)
    elif cfg.task == "multiclass":
        target = _clean_multiclass_target(target)
    if experimental:
        frame, *_ = prepare_table(raw, cfg, target)
    else:
        frame = raw.loc[target.notna()]
    return len(frame), _limits(frame, cohort, minimum)


def portable_ranges(cohort, meta, experimental):
    """Only distribute expanded buckets for nonconstant, sufficiently populated model fields."""
    digest = meta["data_source"]["sha256"]
    path = DIRECTORY / f"{cohort}.parquet"
    count, ranges = _reference(path, cohort, digest, path.stat().st_mtime_ns, experimental, 10)
    bounds = {}
    for key in meta["features"]:
        if key not in ranges:
            continue
        lo, hi = ranges[key]
        if lo >= hi:
            continue
        # Expand by at most one bucket per side. Never store an observed endpoint.
        step = 10 ** math.floor(math.log10(hi - lo)) / 10
        lower = (math.ceil(lo / step) - 1) * step
        upper = (math.floor(hi / step) + 1) * step
        if lower < lo and upper > hi:
            bounds[key] = [lower, upper]
    if not bounds:
        raise ValueError(f"No portable reference for {cohort}")
    return {"source": digest, "experimental": experimental, "count": count, "bounds": bounds}


def read_ranges(path, digest, experimental):
    data = json.loads(path.read_bytes())
    if (data["source"] != digest or data["experimental"] is not experimental
            or type(data["count"]) is not int or data["count"] < 10 or not data["bounds"]):
        raise ValueError("Incompatible range reference")
    for low, high in data["bounds"].values():
        if not math.isfinite(low) or not math.isfinite(high) or low >= high:
            raise ValueError("Invalid range")
    return data["count"], data["bounds"]


def reference(cohort, meta, experimental):
    try:
        if PORTABLE.is_dir():
            return read_ranges(PORTABLE / f"{cohort}-{int(experimental)}.json", meta["data_source"]["sha256"], experimental)
        path = DIRECTORY / f"{cohort}.parquet"
        stat = path.stat()
        return _reference(path, cohort, meta["data_source"]["sha256"],
                          (stat.st_mtime_ns, stat.st_size, stat.st_ino), experimental)
    except FileNotFoundError:
        return None
    except Exception as exc:
        LOG.warning("No input reference for %s (%s)", cohort, type(exc).__name__)
        return None


def _priorities(art, candidate):
    if candidate is None:
        weights = art.model.get_feature_importance(type="PredictionValuesChange", thread_count=1)
        scores = dict(zip(art.features, weights, strict=True))
        method = "catboost"
    else:
        estimator = candidate.model
        if hasattr(estimator, "coef_"):
            weights = np.abs(np.atleast_2d(estimator.coef_)).mean(axis=0)
            method = "coefficient"
        else:
            weights = estimator.feature_importances_
            method = "trees"
        origins = candidate.numeric + [k for k, levels in candidate.categories.items() for _ in levels]
        scores = dict.fromkeys(candidate.features, 0.)
        for index, weight in zip(candidate.indices, weights, strict=True):
            scores[origins[index]] += weight
    ranking = sorted((k for k in scores if scores[k] > 0), key=scores.get, reverse=True)
    return method, ranking[:5]


def _report(inp, values, art, candidate, name, shared):
    features = candidate.features if candidate else art.features
    used = [k for k in features if values.get(k) is not None and (shared is None or k in shared)]
    excluded = [k for k in features if values.get(k) is not None and k not in used]
    method, priority = _priorities(art, candidate)
    ref = reference(inp.cohort, art.meta, candidate is not None)
    count, ranges = ref if ref else (None, {})
    categories = candidate.categories if candidate else art.cat_features
    checked = [k for k in used if k in ranges and k not in categories and isinstance(values[k], (float, int))]
    below = [k for k in checked if values[k] < ranges[k][0]]
    above = [k for k in checked if values[k] > ranges[k][1]]
    withheld = [k for k in priority if shared is not None and k not in shared]
    return dict(name=name, method=method, total=len(features), used=len(used), excluded=len(excluded),
                priority=priority, missing=[k for k in priority if k not in withheld and values.get(k) is None],
                withheld=withheld, reference_rows=count,
                **({"approximate": True} if ref and PORTABLE.is_dir() else {}),
                unchecked=[k for k in used if k not in checked], below=below, above=above)


def reports(inp, artifacts, values, resolved):
    art = load_artifacts(inp.cohort, Path(artifacts))
    result = []
    if inp.model_mode != "experimental":
        shared = set(resolved[1].features) if inp.shared_only else None
        result.append(_report(inp, values, art, None, "CatBoost", shared))
    if resolved:
        info, candidate = resolved
        result.append(_report(inp, values, art, candidate, info["name"], None))
    return result
