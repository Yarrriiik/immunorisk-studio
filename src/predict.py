"""Загрузка артефактов и единый контракт табличного инференса."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from src.indicators import ALIASES, category_text, rule
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

from src.cohorts.targets import get_cohort_config
from src.pipeline.feature_cleaning import sanitize_for_catboost


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SUPPORTED_TASKS = {"regression", "classification", "multiclass"}


class PredictionError(RuntimeError):
    """Базовая ожидаемая ошибка инференса, пригодная для показа пользователю."""


class ArtifactError(PredictionError):
    """Артефакт отсутствует, поврежден или нарушает контракт."""


class InputDataError(PredictionError):
    """Входная таблица не позволяет выполнить осмысленный инференс."""


@dataclass(frozen=True)
class InputValidation:
    missing_columns: list[str]
    extra_columns: list[str]
    present_columns: list[str]
    populated_per_row: list[int]
    min_present_features: int
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "missing_columns": self.missing_columns,
            "extra_columns": self.extra_columns,
            "present_columns": self.present_columns,
            "populated_per_row": self.populated_per_row,
            "min_present_features": self.min_present_features,
            "warnings": self.warnings,
        }


@dataclass
class Artifacts:
    cohort: str
    task: str
    target_col: str
    features: list[str]
    cat_features: list[str]
    model: Any
    metrics: dict[str, Any]
    meta: dict[str, Any]
    schema_version: int = 1
    min_present_features: int = 1


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ArtifactError(f"Не найден файл артефакта: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Не удалось прочитать JSON артефакта {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ArtifactError(f"Файл {path} должен содержать JSON-объект")
    return value


def _binary_threshold(metrics: dict[str, Any]) -> float:
    value = metrics.get("best_thr")
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not 0 <= value <= 1:
        raise ArtifactError("Порог best_thr должен быть числом от 0 до 1.")
    return float(value)


def _validate_meta(meta: dict[str, Any], requested_cohort: str) -> None:
    required = {"cohort", "task", "target_col", "features", "cat_features"}
    missing = sorted(required - meta.keys())
    if missing:
        raise ArtifactError(f"В meta.json отсутствуют поля: {', '.join(missing)}")
    if meta["cohort"] != requested_cohort:
        raise ArtifactError(
            f"Когорта в meta.json ({meta['cohort']}) не совпадает с запрошенной ({requested_cohort})"
        )
    if meta["task"] not in SUPPORTED_TASKS:
        raise ArtifactError(f"Неподдерживаемый тип задачи: {meta['task']!r}")
    features = meta["features"]
    cat_features = meta["cat_features"]
    if not isinstance(features, list) or not features or not all(isinstance(x, str) and x for x in features):
        raise ArtifactError("meta.features должен быть непустым списком строк")
    if len(features) != len(set(features)):
        raise ArtifactError("meta.features содержит дублирующиеся имена")
    if not isinstance(cat_features, list) or not set(cat_features).issubset(features):
        raise ArtifactError("meta.cat_features должен быть подмножеством meta.features")


def _validate_schema(schema: dict[str, Any], meta: dict[str, Any]) -> None:
    required = {"cohort", "task", "target_col", "features", "input_contract"}
    missing = sorted(required - schema.keys())
    if missing:
        raise ArtifactError(f"В schema.json отсутствуют поля: {', '.join(missing)}")
    for field in ("cohort", "task", "target_col", "input_contract"):
        if schema[field] != meta[field]:
            raise ArtifactError(f"schema.json и meta.json расходятся по полю {field}")
    feature_specs = schema["features"]
    if not isinstance(feature_specs, list) or not all(isinstance(item, dict) for item in feature_specs):
        raise ArtifactError("schema.features должен быть списком объектов")
    names = [item.get("name") for item in feature_specs]
    if names != meta["features"]:
        raise ArtifactError("Порядок признаков schema.json не совпадает с meta.json")
    allowed_types = {"numeric", "categorical"}
    if any(item.get("type") not in allowed_types for item in feature_specs):
        raise ArtifactError("schema.features содержит неподдерживаемый тип")
    categorical = {item["name"] for item in feature_specs if item["type"] == "categorical"}
    if categorical != set(meta["cat_features"]):
        raise ArtifactError("Категориальные признаки schema.json не совпадают с meta.json")


@lru_cache(maxsize=16)
def _load_artifacts_cached(
    cohort: str,
    artifacts_root: str,
    model_mtime_ns: int,
    meta_mtime_ns: int,
    metrics_mtime_ns: int,
    schema_mtime_ns: int,
) -> Artifacts:
    del model_mtime_ns, meta_mtime_ns, metrics_mtime_ns, schema_mtime_ns
    art_dir = Path(artifacts_root) / cohort
    meta = _read_json(art_dir / "meta.json")
    metrics = _read_json(art_dir / "metrics.json")
    schema = _read_json(art_dir / "schema.json")
    _validate_meta(meta, cohort)
    _validate_schema(schema, meta)

    model_path = art_dir / "model.cbm"
    task = str(meta["task"])
    if task == "classification":
        _binary_threshold(metrics)
    model = CatBoostRegressor() if task == "regression" else CatBoostClassifier()
    try:
        model.load_model(str(model_path))
    except Exception as exc:
        raise ArtifactError(f"Не удалось загрузить модель {model_path}: {exc}") from exc
    model_features = list(getattr(model, "feature_names_", []) or [])
    if model_features and model_features != meta["features"]:
        raise ArtifactError("Порядок признаков model.cbm не совпадает с meta.json")
    categorical = set(meta["cat_features"])
    expected_indices = [i for i, name in enumerate(meta["features"]) if name in categorical]
    if model.get_cat_feature_indices() != expected_indices:
        raise ArtifactError("Типы признаков model.cbm не совпадают с meta.json")

    try:
        config_minimum = get_cohort_config(cohort).min_present_features
    except (KeyError, ValueError):
        config_minimum = 1

    return Artifacts(
        cohort=cohort,
        task=task,
        target_col=str(meta["target_col"]),
        features=list(meta["features"]),
        cat_features=list(meta["cat_features"]),
        model=model,
        metrics=metrics,
        meta=meta,
        schema_version=int(meta.get("schema_version", 1)),
        min_present_features=int(meta.get("input_contract", {}).get("min_present_features", config_minimum)),
    )


def load_artifacts(cohort: str, artifacts_dir: Path = ARTIFACTS_DIR) -> Artifacts:
    """Загрузить и проверить артефакты; кэш сбрасывается при изменении файлов."""
    art_dir = Path(artifacts_dir).resolve() / cohort
    paths = [
        art_dir / "model.cbm",
        art_dir / "meta.json",
        art_dir / "metrics.json",
        art_dir / "schema.json",
    ]
    absent = [path.name for path in paths if not path.is_file()]
    if absent:
        raise ArtifactError(f"Для когорты {cohort} отсутствуют артефакты: {', '.join(absent)}")
    mtimes = [path.stat().st_mtime_ns for path in paths]
    return _load_artifacts_cached(cohort, str(Path(artifacts_dir).resolve()), *mtimes)


def _parse_number(value: str) -> float:
    # Match the web input parser, including small fractions rounded to 0 by pd.to_numeric.
    try:
        return float(value.replace(",", "."))
    except ValueError:
        return np.nan


def _aligned_input(df_raw: pd.DataFrame, meta: Artifacts) -> tuple[pd.DataFrame, InputValidation]:
    if not isinstance(df_raw, pd.DataFrame):
        raise InputDataError("Входные данные должны быть таблицей pandas.DataFrame")
    if df_raw.empty:
        raise InputDataError("Входная таблица не содержит строк")

    columns = df_raw.columns.map(str)
    if not columns.is_unique:
        duplicates = columns[columns.duplicated()].unique()
        raise InputDataError(f"Повторяются названия столбцов: {', '.join(duplicates[:10])}")
    present = [name for name in meta.features if name in columns]
    missing = [name for name in meta.features if name not in columns]
    extra = [name for name in columns if name not in meta.features]
    aligned = df_raw.set_axis(columns, axis=1).reindex(columns=meta.features)
    categorical = set(meta.cat_features)
    # Count usable values before CatBoost replaces missing categories with "NA".
    for name in present:
        series = aligned[name]
        if name in categorical:
            tokens = series.astype("string").str.strip().replace("", pd.NA)
            aligned[name] = tokens.map(lambda v: category_text(meta.cohort, name, v), na_action="ignore").astype("string")
            continue
        if pd.api.types.is_numeric_dtype(series) and series.dtype.kind in "iuf":
            numbers = series.to_numpy(dtype=float, na_value=np.nan)
            invalid = np.isinf(numbers)
        else:
            text = series.astype("string").str.strip().replace("", pd.NA)
            parsed = text.map(_parse_number, na_action="ignore")
            numbers = parsed.to_numpy(dtype=float, na_value=np.nan)
            invalid = text.notna().to_numpy() & ~np.isfinite(numbers)
        if invalid.any():
            rows = np.flatnonzero(invalid)[:10].tolist()
            raise InputDataError(f"Столбец «{name}», строки {rows}: требуется конечное число.")
        bounds = rule(meta.cohort, name)
        for index, value in enumerate(numbers):
            if not np.isnan(value) and (reason := bounds.error(value)):
                raise InputDataError(f"Столбец «{name}», строка {index}: {reason}")
        aligned[name] = numbers
    for first, second in ALIASES.get(meta.cohort, ()):
        if first in present and second in present:
            a, b = aligned[first], aligned[second]
            if (a.notna() & b.notna() & a.ne(b)).any():
                raise InputDataError(f"Значения «{first}» и «{second}» расходятся.")
    populated = aligned.notna().sum(axis=1).astype(int).tolist()
    warnings: list[str] = []
    if missing:
        warnings.append(f"Отсутствующие признаки заполнены пропусками: {len(missing)}")
    if extra:
        warnings.append(f"Лишние признаки проигнорированы: {len(extra)}")
    return aligned, InputValidation(missing, extra, present, populated, meta.min_present_features, warnings)


def validate_input(df_raw: pd.DataFrame, meta: Artifacts) -> InputValidation:
    return _aligned_input(df_raw, meta)[1]


def prepare_features(
    df_raw: pd.DataFrame,
    meta: Artifacts,
    *,
    strict_missing: bool = False,
) -> tuple[pd.DataFrame, InputValidation]:
    X, validation = _aligned_input(df_raw, meta)
    if strict_missing and validation.missing_columns:
        preview = ", ".join(validation.missing_columns[:10])
        raise InputDataError(
            f"Не хватает {len(validation.missing_columns)} колонок модели: {preview}"
        )
    bad_rows = [i for i, count in enumerate(validation.populated_per_row) if count < meta.min_present_features]
    if bad_rows:
        raise InputDataError(
            f"Строки {bad_rows[:10]} содержат меньше {meta.min_present_features} заполненных признаков"
        )

    return sanitize_for_catboost(X, meta.cat_features), validation


def _json_scalar(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def predict_df(
    cohort: str,
    df_raw: pd.DataFrame,
    artifacts_dir: Path = ARTIFACTS_DIR,
    *,
    strict_missing: bool = False,
) -> dict[str, Any]:
    art = load_artifacts(cohort, artifacts_dir=artifacts_dir)
    X, validation = prepare_features(df_raw, art, strict_missing=strict_missing)
    common = {
        "cohort": cohort,
        "task": art.task,
        "target_col": art.target_col,
        "input_quality": validation.as_dict(),
    }

    try:
        if art.task == "regression":
            pred = np.asarray(art.model.predict(X), dtype=float).reshape(-1)
            if pred.size != len(X) or not np.isfinite(pred).all():
                raise ArtifactError("Некорректный ответ модели регрессии.")
            return {**common, "pred": [float(value) for value in pred]}

        proba = np.asarray(art.model.predict_proba(X), dtype=float)
    except PredictionError:
        raise
    except Exception as exc:
        raise InputDataError(f"Модель не смогла обработать входные данные: {exc}") from exc

    classes = [_json_scalar(value) for value in getattr(art.model, "classes_", ())]
    if (len(classes) < 2 or len(set(classes)) != len(classes)
            or proba.shape != (len(X), len(classes)) or not np.isfinite(proba).all()
            or (proba < 0).any() or (proba > 1).any()
            or not np.allclose(proba.sum(axis=1), 1, rtol=0, atol=1e-6)):
        raise ArtifactError("Некорректное распределение вероятностей или метки классов.")
    if art.task == "classification":
        if set(classes) not in ({0, 1}, {"0", "1"}):
            raise ArtifactError("Ожидались метки классов 0 и 1.")
        positive_index = classes.index(1) if 1 in classes else classes.index("1")
        positive_proba = proba[:, positive_index].reshape(-1)
        threshold = _binary_threshold(art.metrics)
        pred = (positive_proba >= threshold).astype(int)
        return {
            **common,
            "best_thr": threshold,
            "class_labels": classes,
            "proba": positive_proba.tolist(),
            "pred": pred.tolist(),
        }

    pred_idx = np.argmax(proba, axis=1)
    top3: list[list[tuple[Any, float]]] = []
    for row in proba:
        indices = np.argsort(-row, kind="stable")[: min(3, len(classes))]
        top3.append([(classes[i], float(row[i])) for i in indices])
    return {
        **common,
        "class_labels": classes,
        "pred": [classes[i] for i in pred_idx],
        "proba": proba.tolist(),
        "top3": top3,
    }


def missing_columns_for_cohort(
    cohort: str, df_raw: pd.DataFrame, artifacts_dir: Path = ARTIFACTS_DIR
) -> list[str]:
    art = load_artifacts(cohort, artifacts_dir=artifacts_dir)
    return validate_input(df_raw, art).missing_columns
