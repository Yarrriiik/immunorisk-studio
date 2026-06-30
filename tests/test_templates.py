import json

import pandas as pd

from scripts.make_templates import generate_templates


def test_generate_templates_uses_artifact_feature_order(tmp_path):
    artifacts = tmp_path / "artifacts"
    reports = tmp_path / "reports"
    output = tmp_path / "templates"
    cohort_dir = artifacts / "demo"
    cohort_dir.mkdir(parents=True)
    reports.mkdir()
    (cohort_dir / "meta.json").write_text(
        json.dumps(
            {"cohort": "demo", "features": ["age", "sex", "marker"], "cat_features": ["sex"]}
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"feature": "age", "dtype": "float", "nonnull_count": 10, "nonnull_ratio": 1.0, "kept": True},
            {"feature": "marker", "dtype": "float", "nonnull_count": 8, "nonnull_ratio": 0.8, "kept": True},
        ]
    ).to_csv(reports / "features_demo.csv", index=False)

    generated = generate_templates(artifacts, reports, output)

    assert len(generated) == 3
    assert list(pd.read_csv(output / "demo_template.csv").columns) == ["age", "sex", "marker"]
    example = pd.read_csv(output / "demo_example.csv", keep_default_na=False)
    assert example.loc[0, "age"] == 50
    assert example.loc[0, "sex"] == "NA"
