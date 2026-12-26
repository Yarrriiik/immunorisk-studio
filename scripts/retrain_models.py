"""Безопасное кандидатное переобучение и сравнение с рабочими моделями."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile

import pandas as pd
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.synthetic import VARIANTS, build_record
from src.predict import load_artifacts, predict_df
from src.cohorts.targets import COHORT_TARGETS
from src.pipeline.train_all import ARTIFACTS, REPORTS, train_many


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_metrics(root: Path, cohort: str) -> dict[str, Any]:
    path = root / cohort / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


def read_meta(root: Path, cohort: str) -> dict[str, Any]:
    path = root / cohort / "meta.json"
    return json.loads(path.read_text(encoding="utf-8"))


def compare_metrics(
    baseline: dict[str, Any], candidate: dict[str, Any], *, tolerance: float = 0.02
) -> dict[str, Any]:
    task = candidate["task"]
    checks: list[dict[str, Any]] = []
    if task == "regression":
        rules = (("mae", "lower"), ("rmse", "lower"))
    elif task == "classification":
        rules = (("f1", "higher"), ("accuracy", "higher"))
    else:
        rules = (("f1_macro", "higher"), ("accuracy", "higher"))

    for metric, direction in rules:
        old = float(baseline[metric])
        new = float(candidate[metric])
        if direction == "lower":
            limit = old * (1.0 + tolerance)
            passed = new <= limit
        else:
            limit = old - tolerance
            passed = new >= limit
        checks.append(
            {
                "metric": metric,
                "direction": direction,
                "baseline": old,
                "candidate": new,
                "limit": limit,
                "passed": passed,
            }
        )
    return {"passed": all(check["passed"] for check in checks), "checks": checks}


def _contract(root: Path, cohort: str) -> dict:
    schema = json.loads((root / cohort / "schema.json").read_text(encoding="utf-8"))
    meta = read_meta(root, cohort)
    return {"schema": schema, "class_labels": meta.get("class_labels")}


def _verify_candidate(root: Path, cohort: str) -> None:
    art = load_artifacts(cohort, root)
    config = COHORT_TARGETS[cohort]
    if (art.task, art.target_col) != (config.task, config.target_col):
        raise ValueError(f"{cohort}: задача или цель не соответствует реестру")
    for field in ("cohort", "task", "target_col", "features", "cat_features",
                  "input_contract", "class_labels", "schema_version", "trained_at"):
        if art.meta.get(field) != art.metrics.get(field):
            raise ValueError(f"{cohort}: metrics.json и meta.json расходятся по полю {field}")
    for variant in VARIANTS:
        example = build_record(art.meta, variant)
        result = predict_df(cohort, pd.DataFrame([example]), root)
        json.dumps(result, allow_nan=False)


def build_comparison(
    baseline_root: Path, candidate_root: Path, cohorts: list[str]
) -> dict[str, Any]:
    rows = []
    for cohort in cohorts:
        baseline = read_metrics(baseline_root, cohort)
        candidate = read_metrics(candidate_root, cohort)
        baseline_meta = read_meta(baseline_root, cohort)
        candidate_meta = read_meta(candidate_root, cohort)
        comparison = compare_metrics(baseline, candidate)
        # Legacy bundles have no partition fingerprint. Their historical score
        # cannot certify a different model evaluated on an unknown test set.
        same_model = ((baseline_root / cohort / "model.cbm").read_bytes()
                      == (candidate_root / cohort / "model.cbm").read_bytes())
        split = baseline_meta.get("split", {})
        other = candidate_meta.get("split", {})
        source = baseline_meta.get("data_source", {}).get("sha256")
        comparable = bool(
            source and source == candidate_meta.get("data_source", {}).get("sha256")
            and split.get("protocol") and split.get("protocol") == other.get("protocol")
            and split.get("partition_sha256")
            and split["partition_sha256"] == other.get("partition_sha256")
        )
        unchanged = same_model and all(item["baseline"] == item["candidate"] for item in comparison["checks"])
        comparison["passed"] = comparison["passed"] and (comparable or unchanged)
        rows.append(
            {
                "comparable_split": comparable,
                "same_model": same_model,
                "cohort": cohort,
                "task": candidate["task"],
                "schema_version": candidate.get("schema_version"),
                "feature_count_baseline": len(baseline_meta["features"]),
                "feature_count_candidate": len(candidate_meta["features"]),
                "feature_contract_equal": _contract(baseline_root, cohort) == _contract(candidate_root, cohort),
                **comparison,
            }
        )
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "passed": all(row["passed"] for row in rows),
        "cohorts": rows,
    }


def promote_candidates(
    candidate_root: Path,
    candidate_reports: Path,
    comparison: dict[str, Any],
    *,
    artifacts_root: Path = ARTIFACTS,
    reports_root: Path = REPORTS,
    allowed_feature_contract_changes: set[str] | None = None,
) -> Path:
    if not comparison["passed"]:
        raise RuntimeError("Кандидаты не прошли метрики; продвижение запрещено")
    allowed_changes = allowed_feature_contract_changes or set()
    unexpected_changes = [
        row["cohort"]
        for row in comparison["cohorts"]
        if not row["feature_contract_equal"] and row["cohort"] not in allowed_changes
    ]
    if unexpected_changes:
        raise RuntimeError(
            "Изменился контракт признаков; требуется явное разрешение: "
            + ", ".join(unexpected_changes)
        )
    cohorts = [row["cohort"] for row in comparison["cohorts"]]
    if not cohorts or len(set(cohorts)) != len(cohorts) or not set(cohorts) <= COHORT_TARGETS.keys():
        raise ValueError("Ожидается непустой список уникальных активных когорт")

    # Publish offline. Keep the old tree intact until the entire batch has passed.
    drafts = PROJECT_ROOT / "drafts"
    drafts.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=drafts, prefix="candidate_") as temp:
        stage = Path(temp)
        models = stage / "artifacts"
        shutil.copytree(artifacts_root, models)
        for cohort in cohorts:
            for filename in ("model.cbm", "meta.json", "metrics.json", "schema.json"):
                shutil.copyfile(candidate_root / cohort / filename, models / cohort / filename)
            _verify_candidate(models, cohort)

        # Re-evaluate the exact staged bytes, even for --reuse-candidate.
        verified = build_comparison(artifacts_root, models, cohorts)
        if not verified["passed"]:
            raise RuntimeError("Кандидаты не прошли повторную проверку метрик")
        for row in verified["cohorts"]:
            if not row["feature_contract_equal"] and row["cohort"] not in allowed_changes:
                raise RuntimeError(f"Изменился контракт признаков: {row['cohort']}")

        reports_root.mkdir(parents=True, exist_ok=True)
        updates = [(models, artifacts_root)]
        for source in sorted(candidate_reports.glob("*")):
            if source.is_file():
                staged = stage / "reports" / source.name
                staged.parent.mkdir(exist_ok=True)
                shutil.copy2(source, staged)
                updates.append((staged, reports_root / source.name))

        backup = Path(tempfile.mkdtemp(dir=drafts, prefix="artifacts_backup_"))
        (backup / "reports").mkdir()
        # Each rename is reversible. Undo in reverse order, including new reports.
        undo = []
        try:
            for staged, target in updates:
                previous = backup / staged.relative_to(stage)
                if target.exists():
                    os.replace(target, previous)
                    undo.append((previous, target))
                os.replace(staged, target)
                undo.append((target, staged))
        except BaseException:
            failed = []
            for source, target in reversed(undo):
                try:
                    os.replace(source, target)
                except OSError:
                    failed.append(str(source))
            if failed:
                raise RuntimeError(f"Откат неполный. Резервная копия: {backup}. Ошибки: {failed}")
            raise
        return backup


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--cohort", action="append", choices=sorted(COHORT_TARGETS))
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--promote", action="store_true")
    parser.add_argument(
        "--reuse-candidate", action="store_true",
        help="Не обучать повторно, а проверить уже существующий каталог кандидата",
    )
    parser.add_argument(
        "--allow-feature-contract-change", action="append", default=[],
        choices=sorted(COHORT_TARGETS),
        help="Явно разрешить изменение состава/порядка признаков указанной когорты",
    )
    args = parser.parse_args()
    cohorts = args.cohort or list(COHORT_TARGETS)
    artifacts = args.candidate_root / "artifacts"
    reports = args.candidate_root / "reports"
    if args.reuse_candidate:
        if not artifacts.is_dir() or not reports.is_dir():
            parser.error("В указанном каталоге нет готовых artifacts/reports")
    else:
        if artifacts.exists() or reports.exists():
            parser.error("Каталог кандидата уже содержит artifacts/reports; укажите новый путь")
        results = train_many(
            cohorts,
            artifacts_dir=artifacts,
            reports_dir=reports,
            iterations=args.iterations,
        )
        failed = [result for result in results if result.get("status") != "ok"]
        if failed:
            raise SystemExit(f"Обучение завершилось с ошибками: {failed}")

    comparison = build_comparison(ARTIFACTS, artifacts, cohorts)
    comparison_path = args.candidate_root / "comparison.json"
    comparison_path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(comparison, ensure_ascii=False, indent=2))
    if args.promote:
        backup = promote_candidates(
            artifacts,
            reports,
            comparison,
            allowed_feature_contract_changes=set(args.allow_feature_contract_change),
        )
        print(f"Кандидаты продвинуты; резервная копия: {backup}")
    raise SystemExit(0 if comparison["passed"] else 2)


if __name__ == "__main__":
    main()
