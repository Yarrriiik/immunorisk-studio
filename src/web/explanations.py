"""Local additive decompositions. Scores must reconcile with the saved prediction."""
import math
import logging

import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.ensemble import ExtraTreesRegressor

from src.predict import load_artifacts, prepare_features
from .versions import candidate_frame


def _pack(method, base, contributions, raw, labels, answer):
    logits = np.asarray(raw, dtype=float).reshape(-1)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite score")
    task = answer["task"]
    if task == "regression":
        index, label = 0, None
        actual = logits[0] if method == "shap" else np.clip(logits[0], 0, 24)
        expected = answer["value"]
    elif task == "classification":
        index, label = 0, "1"
        if list(labels) != [0, 1]:
            raise ValueError("Unexpected binary class order")
        actual = np.exp(-np.logaddexp(0, -logits[0]))
        expected = answer["positive_probability"]
    else:
        label = answer["predicted_label"]
        index = list(labels).index(label)
        probs = np.exp(logits - logits.max())
        actual = probs / probs.sum()
        expected = [p["probability"] for p in answer["probabilities"]]
        if list(labels) != [p["label"] for p in answer["probabilities"]]:
            raise ValueError("Unexpected class order")
    if not np.allclose(actual, expected, rtol=1e-7, atol=1e-9):
        raise ValueError("Score does not reproduce prediction")
    score = float(logits[index])
    if not math.isclose(math.fsum([base, *contributions.values()]), score, rel_tol=1e-7, abs_tol=1e-7):
        raise ValueError("Contributions do not reproduce raw score")
    return {"method": method, "base": float(base), "score": score,
            "label": None if label is None else str(label), "contributions": contributions}


def catboost_explanation(cohort, artifacts, values, answer):
    art = load_artifacts(cohort, artifacts)
    frame, _ = prepare_features(pd.DataFrame([values]), art)
    pool = Pool(frame, cat_features=art.cat_features)
    raw = art.model.predict(pool, prediction_type="RawFormulaVal", thread_count=1)[0]
    shap = art.model.get_feature_importance(pool, type="ShapValues", thread_count=2)[0]
    labels = art.model.classes_.tolist()
    if answer["task"] == "multiclass":
        shap = shap[labels.index(answer["predicted_label"])]
    effects = dict(zip(art.features, shap[:-1].tolist(), strict=True))
    return _pack("shap", shap[-1], effects, raw, labels, answer)


def _tree_paths(forest, data):
    # Each edge contributes the change from the parent mean to the child mean.
    base = 0.
    effects = np.zeros(data.shape[1])
    for estimator in forest.estimators_:
        tree = estimator.tree_
        path = estimator.decision_path(data).indices
        means = tree.value[:, 0, 0]
        base += means[0]
        for parent, child in zip(path, path[1:]):
            effects[tree.feature[parent]] += means[child] - means[parent]
    n = len(forest.estimators_)
    return base / n, effects / n


def experimental_explanation(candidate, values, answer):
    frame = candidate_frame(candidate, values)
    data = candidate.scaler.transform(candidate._matrix(frame)[:, candidate.indices])
    model = candidate.model
    labels = list(getattr(model, "classes_", []))
    if isinstance(model, ExtraTreesRegressor):
        method = "path"
        base, effects = _tree_paths(model, data)
        raw = model.predict(data)
    else:
        method = "linear"
        index = labels.index(answer["predicted_label"]) if len(labels) > 2 else 0
        base = np.atleast_1d(model.intercept_)[index]
        effects = np.atleast_2d(model.coef_)[index] * data[0]
        raw = model.decision_function(data)[0] if labels else model.predict(data)
    # Collapse the selected one-hot levels back to the original input name.
    origins = candidate.numeric + [k for k, levels in candidate.categories.items() for _ in levels]
    grouped = dict.fromkeys(candidate.features, 0.)
    for position, effect in zip(candidate.indices, effects, strict=True):
        grouped[origins[position]] += float(effect)
    return _pack(method, base, grouped, raw, labels, answer)


def attach(record, function, *args):
    try:
        record["explanation"] = function(*args, record["prediction"])
    except Exception as exc:
        # Keep a valid prediction, never publish an unverified decomposition or input values.
        logging.getLogger("immunorisk.web").warning("Explanation unavailable: %s (%s)",
                                                   function.__name__, type(exc).__name__)
