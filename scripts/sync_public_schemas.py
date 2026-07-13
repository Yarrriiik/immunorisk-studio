"""Rebuild public inference schemas from reviewed model metadata only."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.artifact_schema import build_public_schema


def sync_schemas(artifacts_dir: Path = ARTIFACTS_DIR) -> list[Path]:
    written: list[Path] = []
    for meta_path in sorted(artifacts_dir.glob("*/meta.json")):
        model_path = meta_path.with_name("model.cbm")
        if not model_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        schema_path = meta_path.with_name("schema.json")
        schema_path.write_text(
            json.dumps(build_public_schema(meta), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        written.append(schema_path)
    return written


if __name__ == "__main__":
    for path in sync_schemas():
        print(path.relative_to(PROJECT_ROOT))
