"""Генерация CSV-шаблонов и кратких справок из фактических meta.json."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = PROJECT_ROOT / "artifacts"
REPORTS = PROJECT_ROOT / "reports"
OUT_DIR = PROJECT_ROOT / "templates"


def make_empty_row(features: list[str]) -> dict[str, object | None]:
    return {column: None for column in features}


def make_example_row(features: list[str], cat_features: list[str] | None = None) -> dict[str, object]:
    categorical = set(cat_features or [])
    row: dict[str, object] = {}
    for column in features:
        normalized = str(column).lower()
        if column in categorical or normalized in {"sex", "пол", "gender"}:
            row[column] = "NA"
        elif normalized in {"age", "возраст", "возраст.1", "лет"}:
            row[column] = 50
        elif normalized in {"шкала глазго", "шкала глазго.1"}:
            row[column] = 15
        else:
            row[column] = 0
    return row


def write_help_md(cohort: str, reports_dir: Path, output_dir: Path) -> Path:
    feature_path = reports_dir / f"features_{cohort}.csv"
    output_path = output_dir / f"{cohort}_help.md"
    if not feature_path.exists():
        output_path.write_text(
            f"# {cohort}\n\nНет файла {feature_path.name}. Сначала запустите обучение.\n",
            encoding="utf-8",
        )
        return output_path

    frame = pd.read_csv(feature_path)
    if "kept" in frame.columns:
        frame = frame[frame["kept"].astype(str).str.lower().isin({"true", "1"})]
    frame = frame.sort_values(["nonnull_ratio", "nonnull_count"], ascending=False).head(20)
    lines = [f"# {cohort}", "", "20 наиболее заполненных признаков обучающей выборки.", ""]
    for _, record in frame.iterrows():
        lines.append(
            f"- {record.get('feature')} — dtype={record.get('dtype')}, "
            f"nonnull_ratio={float(record.get('nonnull_ratio')):.3f}, "
            f"nonnull_count={int(record.get('nonnull_count'))}"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def generate_templates(
    artifacts_dir: Path = ARTIFACTS,
    reports_dir: Path = REPORTS,
    output_dir: Path = OUT_DIR,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    if not artifacts_dir.exists():
        raise FileNotFoundError(f"Каталог артефактов не найден: {artifacts_dir}")

    for artifact_dir in sorted(path for path in artifacts_dir.iterdir() if path.is_dir()):
        meta_path = artifact_dir / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cohort = str(meta["cohort"])
        features = list(meta["features"])
        cat_features = list(meta.get("cat_features", []))
        if not features or len(features) != len(set(features)):
            raise ValueError(f"Некорректный список признаков в {meta_path}")

        template_path = output_dir / f"{cohort}_template.csv"
        example_path = output_dir / f"{cohort}_example.csv"
        pd.DataFrame([make_empty_row(features)], columns=features).to_csv(
            template_path, index=False, encoding="utf-8-sig"
        )
        pd.DataFrame([make_example_row(features, cat_features)], columns=features).to_csv(
            example_path, index=False, encoding="utf-8-sig"
        )
        generated.extend([template_path, example_path, write_help_md(cohort, reports_dir, output_dir)])
    return generated


def main() -> None:
    generated = generate_templates()
    print(f"Создано файлов: {len(generated)}; каталог: {OUT_DIR}")


if __name__ == "__main__":
    main()
