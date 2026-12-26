"""Generate deterministic public demo records without reading private datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.synthetic import VARIANTS, build_record


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "demo_cases"


def generate_demo_cases(artifacts_dir: Path, output_dir: Path) -> list[Path]:
    """Create demo JSON files from public model contracts only."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for meta_path in sorted(artifacts_dir.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cohort = str(meta.get("cohort") or meta_path.parent.name)
        for variant in VARIANTS:
            destination = output_dir / f"{cohort}_{variant}.json"
            destination.write_text(
                json.dumps(build_record(meta, variant), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            written.append(destination)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    paths = generate_demo_cases(args.artifacts_dir, args.output_dir)
    print(f"Generated {len(paths)} synthetic demo files in {args.output_dir}")


if __name__ == "__main__":
    main()
