# src/pipeline/train_all.py

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from catboost import __version__ as catboost_version
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from src.pipeline.quality import prepare_table, partitions

from src.artifact_schema import build_public_schema
from src.cohorts.targets import COHORTS, COHORT_TARGETS, CohortTarget
from src.pipeline.feature_cleaning import (
    FeaturePolicy,
    apply_feature_policy,
    drop_bad_name_columns,
    sanitize_for_catboost,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRIVATE_DATA_DIR = PROJECT_ROOT / "private_data" / "prepared"
ARTIFACTS = PROJECT_ROOT / "artifacts"
REPORTS = PROJECT_ROOT / "reports"
CANDIDATES = PROJECT_ROOT / "private_data" / "candidates"


#  helpers 

def _is_unnamed(col: str) -> bool:
    return str(col).strip().lower().startswith("unnamed")


def _grouped_train_validation_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    *,
    test_size: float,
    validation_size: float,
    random_state: int,
):
    """Split rows without allowing a patient group to cross boundaries."""
    train, val, test, metadata = partitions(y, groups.astype("string").str.strip().replace("", pd.NA),
                                            False, random_state, validation_size, test_size)
    return (X.iloc[train], X.iloc[val], X.iloc[test],
            y.iloc[train], y.iloc[val], y.iloc[test], metadata)


def _baseline_metrics(task: str, X_train, y_train, X_test, y_test) -> dict[str, float | str]:
    """Evaluate a simple reference model on the untouched final test split."""
    if task == "regression":
        baseline = DummyRegressor(strategy="median")
        baseline.fit(X_train, y_train)
        prediction = baseline.predict(X_test)
        return {
            "type": "dummy_median",
            "mae": float(mean_absolute_error(y_test, prediction)),
            "rmse": float(root_mean_squared_error(y_test, prediction)),
            "r2": float(r2_score(y_test, prediction)),
        }

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    prediction = baseline.predict(X_test)
    average = "binary" if task == "classification" else "macro"
    return {
        "type": "dummy_most_frequent",
        "accuracy": float(accuracy_score(y_test, prediction)),
        "f1": float(f1_score(y_test, prediction, average=average, zero_division=0)),
    }


def _clean_binary_target(s: pd.Series) -> pd.Series:
    # 0/1, да/нет, жив/умер -> 0/1
    if s.dtype.name in ("string", "object"):
        s2 = s.astype("string").str.strip().str.lower()
        repl = {
            "да": "1",
            "нет": "0",
            "умер": "1",
            "жив": "0",
            "смерть": "1",
            "благоприятный": "0",
            "неблагоприятный": "1",
        }
        s2 = s2.replace(repl)
        return pd.to_numeric(s2, errors="coerce")
    return pd.to_numeric(s, errors="coerce")


def _clean_multiclass_target(s: pd.Series) -> pd.Series:
    # для CatBoost multiclass лучше строки/категории
    if s.dtype.name not in ("string", "object"):
        return s.astype("string")
    return s.astype("string").str.strip().replace("", pd.NA)


def _select_features(
    df: pd.DataFrame, cfg: CohortTarget, reports_dir: Path
) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    # 1) Удаляем мусорные имена колонок
    policy = FeaturePolicy(min_nonnull_frac=0.20, min_nonnull_count=10, drop_constant=True)
    df2, _bad = drop_bad_name_columns(df, policy)

    # 2) кандидаты
    cat_cols = [c for c in cfg.cat_candidates if c in df2.columns]
    num_cols = df2.select_dtypes(include=["number", "bool"]).columns.tolist()
    num_cols = [c for c in num_cols if c not in cat_cols]

    cols = [c for c in (num_cols + cat_cols) if c != cfg.target_col]
    cols = [c for c in cols if not _is_unnamed(c)]
    cols = list(dict.fromkeys(cols))

    X = df2[cols].copy()

    # 3) Фильтрация по заполненности/константности + санитайз
    X, cat_cols, stats = apply_feature_policy(X, cat_cols, policy)

    # 4) отчёт по фичам
    reports_dir.mkdir(parents=True, exist_ok=True)
    stats.to_csv(reports_dir / f"features_{cfg.cohort}.csv", index=False, encoding="utf-8-sig")

    return X, cat_cols, stats


#  train 

def train_one(
    cfg: CohortTarget,
    seed: int = 42,
    test_size: float = 0.2,
    val_size: float = 0.2,
    early_stopping_rounds: int = 200,
    iterations: int = 5000,
    artifacts_dir: Path = CANDIDATES / "artifacts",
    reports_dir: Path = CANDIDATES / "reports",
    data_dir: Path = DEFAULT_PRIVATE_DATA_DIR,
    fold: int | None = None,
) -> dict[str, Any]:
    if not cfg.enabled or cfg.task is None or cfg.target_col is None:
        return {
            "cohort": cfg.cohort,
            "status": "disabled",
            "reason": cfg.disabled_reason or "Когорта отключена",
        }
    pq_path = data_dir / f"{cfg.cohort}.parquet"

    if not pq_path.exists():
        return {"cohort": cfg.cohort, "status": "missing_parquet", "path": str(pq_path)}

    if artifacts_dir.resolve() == ARTIFACTS.resolve() or reports_dir.resolve() == REPORTS.resolve():
        raise ValueError("Train in a separate candidate directory")
    source_hash = hashlib.sha256(pq_path.read_bytes()).hexdigest()
    df = pd.read_parquet(pq_path)
    if source_hash != hashlib.sha256(pq_path.read_bytes()).hexdigest():
        raise ValueError("Training table changed during read")
    df = df.reset_index(drop=True)

    if cfg.target_col not in df.columns:
        return {
            "cohort": cfg.cohort,
            "status": "missing_target_col",
            "target_col": cfg.target_col,
            "columns": list(df.columns),
        }

    # target
    if cfg.task == "regression":
        y = pd.to_numeric(df[cfg.target_col], errors="coerce")
    elif cfg.task == "classification":
        y = _clean_binary_target(df[cfg.target_col])
    else:
        y = _clean_multiclass_target(df[cfg.target_col])

    X, y, groups, audit = prepare_table(df, cfg, y)
    if len(y) < cfg.min_rows:
        return {"cohort": cfg.cohort, "status": "too_few_rows", "n_rows_after_dropna": len(y)}
    classification = cfg.task != "regression"
    if classification and y.nunique() != (2 if cfg.task == "classification" else 4):
        raise ValueError("Missing target class")
    train, val, test, split_metadata = partitions(
        y, groups, classification, seed, val_size, test_size, fold)
    y_tr, y_val, y_test = y.iloc[train], y.iloc[val], y.iloc[test]
    X_tr, cat_cols, feature_report = _select_features(X.iloc[train], cfg, reports_dir)
    if X_tr.empty:
        raise ValueError("No features after training-only selection")
    X_val = sanitize_for_catboost(X.iloc[val][X_tr.columns].copy(), cat_cols)
    X_test = sanitize_for_catboost(X.iloc[test][X_tr.columns].copy(), cat_cols)
    baseline = _baseline_metrics(cfg.task, X_tr, y_tr, X_test, y_test)
    tree = DecisionTreeClassifier if classification else DecisionTreeRegressor
    missing_model = tree(max_depth=2, min_samples_leaf=3, random_state=seed)
    missing = X[X_tr.columns].isna().astype(int)
    missing_model.fit(missing.iloc[train], y_tr)
    mask_prediction = missing_model.predict(missing.iloc[test])
    if classification:
        labels = sorted(y.unique())
        baseline["confusion"] = confusion_matrix(
            y_test, [y_tr.mode().iloc[0]] * len(test), labels=labels).tolist()
        mask_score = {"confusion": confusion_matrix(y_test, mask_prediction, labels=labels).tolist()}
    else:
        mask_score = {"mae": float(mean_absolute_error(y_test, mask_prediction))}

    best_iteration = None

    #  models 
    if cfg.task == "regression":
        model = CatBoostRegressor(
            iterations=iterations,
            learning_rate=0.05,
            depth=6,
            loss_function="MAE",
            random_seed=seed,
            verbose=False,
            thread_count=4,
            allow_writing_files=False,
        )
        model.fit(
            X_tr,
            y_tr,
            cat_features=cat_cols,
            eval_set=(X_val, y_val),
            use_best_model=True,
            early_stopping_rounds=early_stopping_rounds,
        )
        best_iteration = getattr(model, "best_iteration_", None)

        pred = np.asarray(model.predict(X_test)).reshape(-1)

        metrics = {
            "mae": float(mean_absolute_error(y_test, pred)),
            "rmse": float(root_mean_squared_error(y_test, pred)),
            "r2": float(r2_score(y_test, pred)),
        }

    elif cfg.task == "classification":
        model = CatBoostClassifier(
            iterations=iterations,
            learning_rate=0.05,
            depth=6,
            loss_function="Logloss",
            auto_class_weights="Balanced",
            random_seed=seed,
            verbose=False,
            thread_count=4,
            allow_writing_files=False,
        )
        model.fit(
            X_tr,
            y_tr,
            cat_features=cat_cols,
            eval_set=(X_val, y_val),
            use_best_model=True,
            early_stopping_rounds=early_stopping_rounds,
        )
        best_iteration = getattr(model, "best_iteration_", None)

        positive = list(model.classes_).index(1)
        proba_val = model.predict_proba(X_val)[:, positive]
        proba_test = model.predict_proba(X_test)[:, positive]
        y_val2 = y_val.astype(int)
        y_test2 = y_test.astype(int)

        # --- 3) подбор порога по F1 на val
        thr_grid = np.linspace(0.05, 0.95, 19)

        best_thr = 0.5
        best_f1 = -1.0

        if y_val2.nunique() >= 2:
            for thr in thr_grid:
                pred_val = (proba_val >= thr).astype(int)
                f1_val = f1_score(y_val2, pred_val, average="binary", zero_division=0)
                if f1_val > best_f1:
                    best_f1 = float(f1_val)
                    best_thr = float(thr)

        # --- 4) финальные предсказания и метрики на test (честно)
        pred = pd.Series((proba_test >= best_thr).astype(int))

        metrics = {
            "accuracy": float(accuracy_score(y_test2, pred)),
            "f1": float(f1_score(y_test2, pred, average="binary", zero_division=0)),
            "best_thr": float(best_thr),

            # опционально, но полезно для отладки дисбаланса
            "pos_rate_val": float(y_val2.mean()),
            "pos_rate_test": float(y_test2.mean()),
            "pred_pos_rate": float(pred.mean()),
        }




    else:  # multiclass
        model = CatBoostClassifier(
            iterations=iterations,
            learning_rate=0.05,
            depth=6,
            loss_function="MultiClass",
            random_seed=seed,
            verbose=False,
            thread_count=4,
            allow_writing_files=False,
        )
        model.fit(
            X_tr,
            y_tr,
            cat_features=cat_cols,
            eval_set=(X_val, y_val),
            use_best_model=True,
            early_stopping_rounds=early_stopping_rounds,
        )
        best_iteration = getattr(model, "best_iteration_", None)

        pred = model.predict(X_test, prediction_type="Class")
        pred = np.asarray(pred).reshape(-1).astype(str)
        y_test2 = np.asarray(y_test).reshape(-1).astype(str)

        metrics = {
            "accuracy": float(accuracy_score(y_test2, pred)),
            "f1_macro": float(f1_score(y_test2, pred, average="macro")),
        }

    if classification:
        metrics["confusion"] = confusion_matrix(y_test2, pred, labels=labels).tolist()
    metrics["missing_only"] = mask_score

    #  artifacts
    art_dir = artifacts_dir / cfg.cohort
    art_dir.mkdir(parents=True, exist_ok=True)

    model_path = art_dir / "model.cbm"
    model.save_model(str(model_path))

    dropped_features = feature_report.loc[~feature_report["kept"], ["feature", "drop_reason"]]
    meta = {
        "schema_version": 2,
        "cohort": cfg.cohort,
        "display_name": cfg.display_name,
        "task": cfg.task,
        "target_col": cfg.target_col,
        "features": X_tr.columns.tolist(),
        "cat_features": cat_cols,
        "n_rows": len(y),
        "n_features": int(X_tr.shape[1]),
        "test_size": float(test_size),
        "val_size": float(val_size),
        "seed": int(seed),
        "best_iteration": None if best_iteration is None else int(best_iteration),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "quality": audit,
        "data_source": {
            "path": (f"private_data/prepared/{pq_path.name}" if data_dir.resolve() == DEFAULT_PRIVATE_DATA_DIR.resolve() else pq_path.name),
            "sha256": source_hash,
            "distribution": "private coursework dataset; not distributed",
        },
        "split": split_metadata,
        "baseline": baseline,
        "runtime": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "catboost": catboost_version,
        },
        "training_parameters": {
            "iterations": int(iterations),
            "learning_rate": 0.05,
            "depth": 6,
            "early_stopping_rounds": int(early_stopping_rounds),
        },
        "input_contract": {
            "min_present_features": int(cfg.min_present_features),
            "missing_columns_policy": "fill_nan",
            "extra_columns_policy": "ignore",
        },
        "feature_policy": {
            "fit_on": "train",
            "allowlist": "first_measurements.json",
            "min_nonnull_frac": 0.20,
            "min_nonnull_count": 10,
            "drop_constant": True,
        },
        "dropped_features": dropped_features.to_dict(orient="records"),
    }

    if cfg.task in ("classification", "multiclass"):
        meta["class_labels"] = [
            value.item() if isinstance(value, np.generic) else value
            for value in getattr(model, "classes_", [])
        ]

    public_schema = build_public_schema(meta)

    with open(art_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    with open(art_dir / "schema.json", "w", encoding="utf-8") as f:
        json.dump(public_schema, f, ensure_ascii=False, indent=2)

    out = {"status": "ok", **meta, **metrics}
    with open(art_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    return out


SUMMARY_COLUMNS = (
    "cohort", "status", "schema_version", "task", "target_col", "n_rows",
    "n_features", "best_iteration", "mae", "rmse", "r2", "accuracy", "f1",
    "f1_macro", "best_thr", "seed", "trained_at",
)


def write_summary(results: list[dict[str, Any]], reports_dir: Path) -> None:
    records = []
    for result in results:
        split, baseline = result.get("split", {}), result.get("baseline", {})
        records.append({
            **{key: result.get(key) for key in SUMMARY_COLUMNS},
            "strategy": split.get("strategy", "unknown"),
            **{key: split.get(key, "unknown") for key in ("n_train", "n_validation", "n_test")},
            "baseline": baseline.get("type", "unknown"),
            **{f"baseline_{key}": baseline.get(key) for key in ("mae", "accuracy", "f1")},
        })
    reports_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(reports_dir / "train_summary.csv", index=False, encoding="utf-8-sig")


def write_training_reports(results: list[dict[str, Any]], reports_dir: Path) -> None:
    """Write compact human-readable summaries; detailed feature data stays separate."""
    write_summary(results, reports_dir)
    cohort_status = [
        {
            "cohort": cfg.cohort,
            "display_name": cfg.display_name,
            "enabled": cfg.enabled,
            "task": cfg.task,
            "target_col": cfg.target_col,
            "min_rows": cfg.min_rows,
            "disabled_reason": cfg.disabled_reason,
        }
        for cfg in COHORTS.values()
    ]
    pd.DataFrame(cohort_status).to_csv(
        reports_dir / "cohort_status.csv", index=False, encoding="utf-8-sig"
    )


def train_many(
    cohort_names: list[str] | None = None,
    *,
    data_dir: Path = DEFAULT_PRIVATE_DATA_DIR,
    artifacts_dir: Path = CANDIDATES / "artifacts",
    reports_dir: Path = CANDIDATES / "reports",
    iterations: int = 5000,
) -> list[dict[str, Any]]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    selected = cohort_names or list(COHORT_TARGETS)
    results: list[dict[str, Any]] = []
    for cohort in selected:
        if cohort not in COHORT_TARGETS:
            raise ValueError(f"Когорта не активна или не существует: {cohort}")
        res = train_one(
            COHORT_TARGETS[cohort],
            iterations=iterations,
            data_dir=data_dir,
            artifacts_dir=artifacts_dir,
            reports_dir=reports_dir,
        )
        results.append(res)
        print(f"[{cohort}] {res['status']}")

    write_training_reports(results, reports_dir)
    print(f"Wrote {reports_dir / 'train_summary.csv'}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение моделей Immunorisk Studio")
    parser.add_argument("--cohort", action="append", choices=sorted(COHORT_TARGETS))
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_PRIVATE_DATA_DIR,
        help="Directory containing private <cohort>.parquet files. It must not be committed.",
    )
    parser.add_argument("--artifacts-dir", type=Path, default=CANDIDATES / "artifacts")
    parser.add_argument("--reports-dir", type=Path, default=CANDIDATES / "reports")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations должен быть положительным")
    train_many(
        args.cohort,
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        reports_dir=args.reports_dir,
        iterations=args.iterations,
    )


if __name__ == "__main__":
    main()
