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
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split

from src.cohorts.targets import COHORTS, COHORT_TARGETS, CohortTarget
from src.pipeline.feature_cleaning import (
    FeaturePolicy,
    apply_feature_policy,
    drop_bad_name_columns,
    make_unique_columns,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PARQUET = PROJECT_ROOT / "data_parquet"
ARTIFACTS = PROJECT_ROOT / "artifacts"
REPORTS = PROJECT_ROOT / "reports"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


#  helpers 

def _is_unnamed(col: str) -> bool:
    return str(col).strip().lower().startswith("unnamed")


def _should_drop_by_name(col: str, cfg: CohortTarget) -> bool:
    col_lower = str(col).strip().lower()
    return any(pattern.strip().lower() in col_lower for pattern in cfg.drop_name_contains)


def _safe_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    test_size: float,
    random_state: int,
    stratify: pd.Series | None,
):
    """
    train_test_split, но если stratify невозможен (слишком мало объектов в классе),
    автоматически пробуем без stratify.
    """
    try:
        return train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify,
        )
    except ValueError:
        return train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=None,
        )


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
    return s.astype("string").str.strip()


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
    artifacts_dir: Path = ARTIFACTS,
    reports_dir: Path = REPORTS,
) -> dict[str, Any]:
    if not cfg.enabled or cfg.task is None or cfg.target_col is None:
        return {
            "cohort": cfg.cohort,
            "status": "disabled",
            "reason": cfg.disabled_reason or "Когорта отключена",
        }
    pq_path = DATA_PARQUET / f"{cfg.cohort}.parquet"

    if not pq_path.exists():
        return {"cohort": cfg.cohort, "status": "missing_parquet", "path": str(pq_path)}

    df = pd.read_parquet(pq_path)
    df.columns = make_unique_columns(df.columns)

    if cfg.target_col not in df.columns:
        return {
            "cohort": cfg.cohort,
            "status": "missing_target_col",
            "target_col": cfg.target_col,
            "columns": list(df.columns),
        }

    # drop cols
    drop_candidates = [c for c in cfg.drop_cols if c in df.columns]
    drop_candidates.extend([c for c in df.columns if _should_drop_by_name(c, cfg)])
    if drop_candidates:
        df = df.drop(columns=list(dict.fromkeys(drop_candidates)))

    # target
    if cfg.task == "regression":
        y = pd.to_numeric(df[cfg.target_col], errors="coerce")
    elif cfg.task == "classification":
        y = _clean_binary_target(df[cfg.target_col])
    else:
        y = _clean_multiclass_target(df[cfg.target_col])

    mask = y.notna()
    df = df.loc[mask].copy()
    y = y.loc[mask]

    if len(df) < cfg.min_rows:
        return {
            "cohort": cfg.cohort,
            "status": "too_few_rows",
            "n_rows_after_dropna": int(len(df)),
            "min_rows": cfg.min_rows,
            "task": cfg.task,
            "target_col": cfg.target_col,
        }

    X, cat_cols, feature_report = _select_features(df, cfg, reports_dir)
    if X.shape[1] == 0:
        return {
            "cohort": cfg.cohort,
            "status": "no_features_after_policy",
            "n_rows": int(len(df)),
            "task": cfg.task,
            "target_col": cfg.target_col,
        }

    #  splits: train/test then train/val 
    strat = y if cfg.task in ("classification", "multiclass") else None
    X_train, X_test, y_train, y_test = _safe_train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=strat
    )

    strat2 = y_train if cfg.task in ("classification", "multiclass") else None
    X_tr, X_val, y_tr, y_val = _safe_train_test_split(
        X_train, y_train, test_size=val_size, random_state=seed, stratify=strat2
    )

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

        # --- 1) вероятности на val и test
        proba_val = model.predict_proba(X_val)[:, 1]
        proba_test = model.predict_proba(X_test)[:, 1]

        proba_val = pd.Series(np.asarray(proba_val).reshape(-1))
        proba_test = pd.Series(np.asarray(proba_test).reshape(-1))

        y_val2 = pd.Series(np.asarray(y_val).reshape(-1))
        y_test2 = pd.Series(np.asarray(y_test).reshape(-1))

        y_val2 = pd.to_numeric(y_val2, errors="coerce")
        y_test2 = pd.to_numeric(y_test2, errors="coerce")

        # --- 2) чистим NaN (на всякий)
        m_val = y_val2.notna()
        m_test = y_test2.notna()

        proba_val = proba_val[m_val]
        y_val2 = y_val2[m_val].astype(int)

        proba_test = proba_test[m_test]
        y_test2 = y_test2[m_test].astype(int)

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
        pred = (proba_test >= best_thr).astype(int)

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
        "features": X.columns.tolist(),
        "cat_features": cat_cols,
        "n_rows": int(len(df)),
        "n_features": int(X.shape[1]),
        "test_size": float(test_size),
        "val_size": float(val_size),
        "seed": int(seed),
        "best_iteration": None if best_iteration is None else int(best_iteration),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_source": {
            "path": str(pq_path.relative_to(PROJECT_ROOT)),
            "sha256": _sha256(pq_path),
            "size_bytes": pq_path.stat().st_size,
        },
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

    with open(art_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    out = {"status": "ok", **meta, **metrics}
    with open(art_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    return out


SUMMARY_COLUMNS = (
    "cohort", "status", "schema_version", "task", "target_col", "n_rows",
    "n_features", "best_iteration", "mae", "rmse", "r2", "accuracy", "f1",
    "f1_macro", "best_thr", "seed", "trained_at",
)


def write_training_reports(results: list[dict[str, Any]], reports_dir: Path) -> None:
    """Write compact human-readable summaries; detailed feature data stays separate."""
    summary = pd.DataFrame(
        [{key: result.get(key) for key in SUMMARY_COLUMNS} for result in results]
    )
    summary.to_csv(reports_dir / "train_summary.csv", index=False, encoding="utf-8-sig")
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
    artifacts_dir: Path = ARTIFACTS,
    reports_dir: Path = REPORTS,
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
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations должен быть положительным")
    train_many(
        args.cohort,
        artifacts_dir=args.artifacts_dir,
        reports_dir=args.reports_dir,
        iterations=args.iterations,
    )


if __name__ == "__main__":
    main()
