"""Deterministic public examples, independent of stored patient data."""
import hashlib
import json
from pathlib import Path


VARIANTS = {"minimal": 8, "extended": 24}


def _numeric_value(feature: str, variant: str) -> float:
    digest = hashlib.sha256(f"{variant}:{feature}".encode("utf-8")).digest()
    return round(0.5 + int.from_bytes(digest[:2], "big") % 950 / 100.0, 2)


def build_record(meta: dict, variant: str) -> dict[str, object]:
    features = list(meta.get("features", []))
    categorical = set(meta.get("cat_features", []))
    limit = VARIANTS[variant]
    selected = features[:limit]
    record: dict[str, object] = {
        "_synthetic": True,
        "_demo_variant": variant,
    }
    for feature in selected:
        record[feature] = "synthetic-category" if feature in categorical else _numeric_value(feature, variant)
    return record


def read_example(directory: Path, cohort: str, variant: str, meta: dict) -> dict:
    path = directory / f"{cohort}_{variant}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError(f"Не удалось прочитать пример {path.name}") from exc
    if (not isinstance(record, dict) or record.get("_synthetic") is not True
            or record != build_record(meta, variant)):
        raise ValueError(f"Пример {path.name} не соответствует схеме или синтетическим данным")
    return {name: record[name] for name in meta["features"] if name in record}
