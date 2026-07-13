"""Public model-schema construction without private source metadata."""

from __future__ import annotations


DIRECT_IDENTIFIERS = {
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
    "\u0444\u0438\u043e",
}


def build_public_schema(meta: dict) -> dict:
    features = list(meta["features"])
    normalized = {str(feature).strip().casefold() for feature in features}
    if normalized & DIRECT_IDENTIFIERS:
        raise ValueError("Direct identifier fields cannot be published in an inference schema")
    categorical = set(meta["cat_features"])
    return {
        "schema_version": int(meta.get("schema_version", 1)),
        "cohort": meta["cohort"],
        "task": meta["task"],
        "target_col": meta["target_col"],
        "features": [
            {
                "name": feature,
                "type": "categorical" if feature in categorical else "numeric",
                "required": False,
            }
            for feature in features
        ],
        "input_contract": meta.get("input_contract", {}),
        "data_provenance": meta.get("data_source", {}).get(
            "distribution", "private coursework dataset; not distributed"
        ),
        "public_demo": "synthetic",
    }
