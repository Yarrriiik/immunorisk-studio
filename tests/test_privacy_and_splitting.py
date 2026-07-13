from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.generate_synthetic_demo import generate_demo_cases
from src.artifact_schema import build_public_schema
from src.pipeline.train_all import _grouped_train_validation_test_split


DIRECT_IDENTIFIER_NAMES = {
    "\u0444\u0438\u043e",
    "fio",
    "name",
    "full_name",
    "patient_name",
    "email",
    "phone",
    "telephone",
    "address",
    "snils",
    "passport",
    "medical_record_number",
    "insurance_policy",
}


def test_patient_groups_do_not_cross_split_boundaries():
    groups = pd.Series([f"patient-{index // 2}" for index in range(30)])
    features = pd.DataFrame({"value": range(len(groups))})
    target = pd.Series([index % 2 for index in range(len(groups))])

    X_train, X_val, X_test, *_rest, metadata = _grouped_train_validation_test_split(
        features,
        target,
        groups,
        test_size=0.2,
        validation_size=0.25,
        random_state=42,
    )

    train_groups = set(groups.iloc[X_train.index])
    validation_groups = set(groups.iloc[X_val.index])
    test_groups = set(groups.iloc[X_test.index])
    assert train_groups.isdisjoint(validation_groups)
    assert train_groups.isdisjoint(test_groups)
    assert validation_groups.isdisjoint(test_groups)
    assert metadata["strategy"] == "patient_group_shuffle_split"


def test_generated_demo_is_marked_synthetic_and_has_no_direct_identifiers(tmp_path: Path):
    artifacts_dir = tmp_path / "artifacts" / "demo"
    artifacts_dir.mkdir(parents=True)
    (artifacts_dir / "meta.json").write_text(
        json.dumps(
            {
                "cohort": "demo",
                "features": ["age", "laboratory_value", "category"],
                "cat_features": ["category"],
            }
        ),
        encoding="utf-8",
    )

    paths = generate_demo_cases(tmp_path / "artifacts", tmp_path / "output")
    assert len(paths) == 2
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["_synthetic"] is True
        assert DIRECT_IDENTIFIER_NAMES.isdisjoint(key.lower() for key in payload)


def test_public_schema_preserves_order_types_target_and_task():
    meta = {
        "schema_version": 2,
        "cohort": "demo",
        "task": "classification",
        "target_col": "outcome",
        "features": ["age", "category", "marker"],
        "cat_features": ["category"],
        "input_contract": {"min_present_features": 2},
        "data_source": {"distribution": "private coursework dataset; not distributed"},
    }
    schema = build_public_schema(meta)
    assert [item["name"] for item in schema["features"]] == meta["features"]
    assert [item["type"] for item in schema["features"]] == [
        "numeric",
        "categorical",
        "numeric",
    ]
    assert schema["target_col"] == "outcome"
    assert schema["task"] == "classification"


def test_public_artifact_metadata_has_no_private_source_paths_or_hashes():
    artifacts_dir = Path(__file__).resolve().parents[1] / "artifacts"
    for meta_path in artifacts_dir.glob("*/meta.json"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        data_source = meta.get("data_source", {})
        assert "path" not in data_source
        assert "sha256" not in data_source
        assert "size_bytes" not in data_source
        assert data_source.get("distribution") == "private coursework dataset; not distributed"
