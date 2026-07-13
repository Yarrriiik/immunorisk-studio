"""Повторяемая проверка согласованности когорт, артефактов и шаблонов."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.cohorts.targets import COHORTS, COHORT_TARGETS
from src.predict import ARTIFACTS_DIR, ArtifactError, load_artifacts, predict_df


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_project(*, run_predictions: bool = False) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    for cohort, config in COHORTS.items():
        record: dict[str, Any] = {
            "cohort": cohort,
            "display_name": config.display_name,
            "enabled": config.enabled,
            "status": "disabled" if not config.enabled else "ok",
        }
        if not config.enabled:
            record["reason"] = config.disabled_reason
            checks.append(record)
            continue

        try:
            artifacts = load_artifacts(cohort)
            if artifacts.task != config.task or artifacts.target_col != config.target_col:
                raise ArtifactError("task/target в meta.json расходятся с реестром когорт")
            if artifacts.schema_version >= 2:
                data_source = artifacts.meta.get("data_source", {})
                source_path = data_source.get("path")
                training_data_status = "private_not_distributed"
                if source_path:
                    parquet_path = PROJECT_ROOT / str(source_path)
                    if parquet_path.is_file():
                        expected_hash = data_source.get("sha256")
                        if expected_hash and file_sha256(parquet_path) != expected_hash:
                            raise ArtifactError("SHA-256 обучающего Parquet не совпадает с meta.json")
                        training_data_status = "available_locally_and_verified"
                if not artifacts.meta.get("runtime") or not artifacts.meta.get("training_parameters"):
                    raise ArtifactError("в meta.json отсутствуют runtime/training_parameters")
                record["training_data_status"] = training_data_status

            template_path = PROJECT_ROOT / "templates" / f"{cohort}_template.csv"
            if not template_path.exists():
                raise FileNotFoundError(f"не найден шаблон {template_path.name}")
            template_columns = pd.read_csv(template_path, nrows=0).columns.tolist()
            if template_columns != artifacts.features:
                raise ValueError("колонки шаблона не совпадают с meta.features")

            feature_report = PROJECT_ROOT / "reports" / f"features_{cohort}.csv"
            if not feature_report.exists():
                raise FileNotFoundError(f"не найден отчет {feature_report.name}")

            record.update(
                task=artifacts.task,
                target_col=artifacts.target_col,
                n_rows=artifacts.meta.get("n_rows"),
                n_features=len(artifacts.features),
                schema_version=artifacts.schema_version,
            )
            if run_predictions:
                example = pd.read_csv(PROJECT_ROOT / "templates" / f"{cohort}_example.csv")
                prediction = predict_df(cohort, example)
                record["prediction_smoke"] = prediction["pred"][:1]
        except Exception as exc:
            record["status"] = "error"
            record["error"] = str(exc)
        checks.append(record)

    error_count = sum(item["status"] == "error" for item in checks)
    return {
        "schema_version": 1,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "status": "ok" if error_count == 0 else "error",
        "active_cohorts": len(COHORT_TARGETS),
        "errors": error_count,
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict", action="store_true", help="Выполнить инференс example CSV")
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "reports" / "system_check.json"),
        help="Путь для JSON-отчета",
    )
    args = parser.parse_args()
    result = check_project(run_predictions=args.predict)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    raise SystemExit(0 if result["status"] == "ok" else 1)


if __name__ == "__main__":
    main()
