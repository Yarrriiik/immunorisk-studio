"""Research candidates. All learned transformations belong to a single training fold."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestRegressor
from sklearn.ensemble import VotingClassifier, VotingRegressor
from sklearn.feature_selection import f_classif, f_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src.indicators import CODES


@dataclass(frozen=True)
class Recipe:
    name: str
    coverage: float
    limit: int | None = None


def recipes(task):
    if task == "regression":
        return (Recipe("dense_ridge", .9), Recipe("ridge", .5, 12),
                Recipe("forest", .5), Recipe("extra", .5, 20))
    return (Recipe("dense_logit", .9), Recipe("logit", .5, 16),
            Recipe("extra", .5), Recipe("compact_extra", .8, 24))


def estimator(name):
    trees = dict(n_estimators=96, min_samples_leaf=2, random_state=42, n_jobs=1)
    if name == "blend_reg":
        return VotingRegressor([("ridge", Ridge(alpha=50)),
                                ("trees", ExtraTreesRegressor(**trees))])
    if name in ("blend_binary", "blend_multi"):
        weight = "balanced" if name == "blend_multi" else None
        return VotingClassifier([
            ("logit", LogisticRegression(C=.01, class_weight=weight, max_iter=2000)),
            ("trees", ExtraTreesClassifier(**trees, class_weight=weight)),
        ], voting="soft")
    if name in ("extra_reg", "forest"):
        cls = ExtraTreesRegressor if name == "extra_reg" else RandomForestRegressor
        return cls(**trees, max_features=.7)
    if name in ("dense_ridge", "ridge"):
        return Ridge(alpha=10)
    if name in ("dense_logit", "logit"):
        return LogisticRegression(C=.1, class_weight="balanced", max_iter=2000)
    if name in ("extra", "compact_extra"):
        return ExtraTreesClassifier(**trees, class_weight="balanced")
    raise ValueError(name)


class Candidate:
    """Input is a cleaned first-measurement frame, not an unrestricted web payload."""

    def __init__(self, recipe, task):
        self.recipe = recipe
        self.task = task
        self.threshold = .5

    def _matrix(self, frame):
        raw = frame.reindex(columns=self.columns)
        numeric = raw[self.numeric].astype(float).fillna(self.medians).to_numpy()
        blocks = [numeric]
        for name, levels in self.categories.items():
            strings = raw[name].astype("string")
            blocks.extend(strings.eq(level).fillna(False).to_numpy(float)[:, None] for level in levels)
        return np.hstack(blocks)

    def fit(self, X, y):
        keep = (X.notna().mean() >= self.recipe.coverage) & (X.nunique() > 1)
        self.columns = X.columns[keep].tolist()
        if not self.columns:
            raise ValueError("No varying indicators with sufficient coverage")
        self.numeric = [k for k in self.columns if k not in CODES and pd.api.types.is_numeric_dtype(X[k])]
        self.medians = X[self.numeric].median()
        self.categories = {k: sorted(X[k].dropna().astype("string").unique().tolist())
                           for k in self.columns if k not in self.numeric}
        origins = self.numeric + [k for k, levels in self.categories.items() for _ in levels]
        matrix = self._matrix(X)
        self.indices = np.arange(matrix.shape[1])
        regression = self.task == "regression"
        if self.recipe.limit and len(self.indices) > self.recipe.limit:
            score = f_regression if regression else f_classif
            with np.errstate(divide="ignore", invalid="ignore"):
                values = np.nan_to_num(score(matrix, np.asarray(y))[0], nan=-np.inf)
            self.indices = np.argsort(-values, kind="stable")[:self.recipe.limit]
        self.features = list(dict.fromkeys(origins[i] for i in self.indices))
        self.scaler = StandardScaler()
        data = self.scaler.fit_transform(matrix[:, self.indices])
        name = self.recipe.name
        self.model = estimator("extra_reg" if regression and name == "extra" else name)
        self.model.fit(data, np.asarray(y))
        return self

    def scores(self, X):
        data = self.scaler.transform(self._matrix(X)[:, self.indices])
        if self.task == "regression":
            values = np.clip(self.model.predict(data), 0, 24)
        else:
            values = self.model.predict_proba(data)
            if not np.allclose(values.sum(axis=1), 1):
                raise ValueError("Invalid probability distribution")
        if not np.isfinite(values).all():
            raise ValueError("Invalid prediction")
        return values

    def predict(self, X):
        values = self.scores(X)
        if self.task == "regression":
            return values
        return decisions(values, self.model.classes_, self.threshold)


def decisions(scores, labels, threshold):
    if len(labels) == 2:
        if set(labels) != {0, 1}:
            raise ValueError("Expected binary 0/1 labels")
        return (scores[:, list(labels).index(1)] >= threshold).astype(int)
    return np.asarray(labels)[scores.argmax(axis=1)]


def inner_splits(y, groups, classification, seed):
    if groups.isna().any() or groups.nunique() < 3:
        raise ValueError("Need three independent groups")
    if classification and (pd.DataFrame({"y": y, "g": groups}).groupby("y").g.nunique() < 3).any():
        raise ValueError("Need three groups per class")
    for offset in range(100):
        cls = StratifiedGroupKFold if classification else GroupKFold
        splits = list(cls(3, shuffle=True, random_state=seed + offset).split(y, y, groups))
        if not classification or all(set(y.iloc[b]) == set(y) for _, b in splits):
            return splits
    raise ValueError("No complete grouped inner split")


def tune(X, y, groups, task, seed, *, candidates=None):
    """Select by pooled inner out-of-fold predictions. No outer outcomes here."""
    classification = task != "regression"
    labels = sorted(y.unique()) if classification else []
    splits = inner_splits(y, groups, classification, seed)
    results = {}
    for recipe in recipes(task) if candidates is None else candidates:
        shape = (len(y), len(labels)) if classification else len(y)
        scores = np.full(shape, np.nan)
        for train, val in splits:
            model = Candidate(recipe, task).fit(X.iloc[train], y.iloc[train])
            if classification and list(model.model.classes_) != labels:
                raise ValueError("Missing or reordered class")
            scores[val] = model.scores(X.iloc[val])
        if not np.isfinite(scores).all():
            raise ValueError("Incomplete inner predictions")
        if classification:
            thresholds = [.5, .4, .6, .3, .7, .2, .1] if task == "classification" else [.5]
            average = "binary" if task == "classification" else "macro"
            options = [(f1_score(y, decisions(scores, labels, t), average=average, zero_division=0), t)
                       for t in thresholds]
            metric, threshold = max(options, key=lambda x: x[0])
        else:
            metric, threshold = -mean_absolute_error(y, scores), .5
        results[recipe] = metric, threshold
    chosen = max(results, key=lambda recipe: results[recipe][0])
    return chosen, {recipe: item[1] for recipe, item in results.items()}
