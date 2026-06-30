"""Безопасное кандидатное переобучение и сравнение с рабочими моделями."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
        rows.append(
            {
                "cohort": cohort,
                "task": candidate["task"],
                "schema_version": candidate.get("schema_version"),
                "feature_count_baseline": len(baseline_meta["features"]),
                "feature_count_candidate": len(candidate_meta["features"]),
                "feature_contract_equal": baseline_meta["features"] == candidate_meta["features"],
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
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = PROJECT_ROOT / "drafts" / f"artifacts_backup_{timestamp}"
    backup.mkdir(parents=True, exist_ok=False)

    for row in comparison["cohorts"]:
        cohort = row["cohort"]
        shutil.copytree(artifacts_root / cohort, backup / cohort)
        target_dir = artifacts_root / cohort
        target_dir.mkdir(parents=True, exist_ok=True)
        for filename in ("model.cbm", "meta.json", "metrics.json"):
            source = candidate_root / cohort / filename
            temporary = target_dir / f".{filename}.candidate"
            shutil.copy2(source, temporary)
            os.replace(temporary, target_dir / filename)

    reports_root.mkdir(parents=True, exist_ok=True)
    for source in candidate_reports.glob("*"):
        if source.is_file():
            temporary = reports_root / f".{source.name}.candidate"
            shutil.copy2(source, temporary)
            os.replace(temporary, reports_root / source.name)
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
