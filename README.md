# Immunorisk Studio

English | [Русский](README_RU.md)

Immunorisk Studio is an educational multi-cohort ML project with a React + FastAPI research studio for tabular CatBoost inference and scenario comparisons. The original Streamlit interface remains available.

> This project is intended for educational and research purposes only. It must not be used for clinical diagnosis or treatment decisions.

The [candidate comparison](qa/STAGE5.md) covers nested group validation, feature selection and robustness to missing values. The studio defaults to CatBoost. With the verified local Stage 5 bundles installed, the [model selector](qa/STAGE6.md) can run an experimental model or compare both versions on one input. See [local explanations and comparison on shared inputs](qa/STAGE7.md).

## Web studio quick start

Requires Python 3.11 and Node.js 22.12+ or 24+. On Windows, from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
.\.venv\Scripts\python.exe run_web.py --build --check
.\.venv\Scripts\python.exe run_web.py
```

Open <http://127.0.0.1:8767/>. Subsequent starts only require `.\.venv\Scripts\python.exe run_web.py`.
The studio supports all four models, canonical schema-driven forms, synthetic
examples, persistent drafts/history, scenario comparisons, bounded file imports,
and PDF/CSV/JSON exports. Existing credentials can be used without modifying
the old users database or migrating its histories. See the
[web guide](docs/frontend/WEB_GUIDE.md) and [acceptance record](docs/frontend/ACCEPTANCE.md).

## Project overview

The project separates model training from inference through a versioned artifact contract. Each enabled cohort uses a `model.cbm`, `meta.json`, `metrics.json`, and `schema.json` bundle. The same contract is consumed by the CLI, service layer, tests, and Streamlit UI.

## Key features

- declarative cohort registry and feature policies;
- CatBoost regression, binary classification, and multiclass classification;
- patient-group-aware train/validation/test splitting when `patient_id` is available;
- model metadata, input-schema validation, and missing-feature reporting;
- CLI inference for JSON, CSV, and XLSX inputs;
- Streamlit UI with synthetic demonstration cases;
- candidate artifact checks and automated contract tests.

## Supported cohorts and ML tasks

| Cohort | Task | Public status |
|---|---|---|
| Sepsis | SOFA-score regression | inference demo |
| Peritonitis | SOFA-score regression | inference demo |
| Ischemic heart disease | binary classification | inference demo |
| IL-2/post-COVID | multiclass classification | inference demo |

Additional cohort schemas are registered but disabled until their target and research task are explicitly reviewed.

## Architecture

```text
private local Parquet -> cohort registry -> feature policy -> grouped split
                      -> CatBoost training -> versioned artifacts

synthetic JSON/CSV -> input validation -> artifact loading -> prediction
                                      -> CLI / service layer / Streamlit
```

Training data and public demonstration data are deliberately separated. The repository does not require private row-level data for tests or inference demonstrations.

## Repository structure

```text
artifacts/       saved model contracts used by inference
demo_cases/      deterministic synthetic JSON examples
docs/            cohort, domain, and artifact documentation
scripts/         checks, synthetic-data generation, and retraining helpers
src/cohorts/     cohort registry
src/pipeline/    conversion, feature policy, and training code
src/predict.py   artifact loading, validation, and prediction
tests/           contract, privacy, split, and inference tests
private_data/    ignored local raw/prepared data (never commit)
```

## Quick start

Python 3.11 is the tested runtime.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

Generate deterministic public examples without reading private datasets:

```powershell
.\.venv\Scripts\python.exe -m scripts.generate_synthetic_demo
```

## Data and model quality

The [four-cohort audit](qa/STAGE4.md) documents source checks, leakage risks and grouped evaluation.
[Historical scores](reports/train_summary.csv) belong to the deployed bundles.
[Grouped scores](reports/grouped_evaluation.json) belong to separately trained candidates.
The private conversion and training commands write outside the live model directory by default.

## CLI usage

```powershell
.\.venv\Scripts\python.exe -m src.predict_cli --cohort ihd --input demo_cases\ihd_minimal.json
```

The CLI accepts JSON, CSV, and XLSX. Missing model features are filled with `NaN` unless `--strict-missing` is supplied. Extra fields are reported and ignored by the model contract.

Private retraining data must be supplied explicitly or placed in the ignored `private_data/prepared` directory:

```powershell
.\.venv\Scripts\python.exe -m src.pipeline.train_all --data-dir private_data\prepared --artifacts-dir drafts/candidate/artifacts --reports-dir drafts/candidate/reports
```

## Streamlit usage

```powershell
.\.venv\Scripts\python.exe -m streamlit run immunorisk_app.py
```

Use records from `demo_cases/` for demonstrations. Every generated case contains an explicit `_synthetic: true` marker and is produced from the public model contract rather than a patient row.

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe -m scripts.check_project --predict
```

The public check uses the shipped templates, models and eight synthetic examples.
It writes `drafts/system_check.json`. To verify local training files and their
checksums too, append `--verify-training`. This strict mode requires the private
Parquet files at the locations recorded in each model. For the built studio,
`run_web.py --check` also verifies the JavaScript, CSS, public assets and runs
the eight examples. See [model updates and backups](docs/ARTIFACT_CONTRACT.md).


The suite covers cohort configuration, artifact loading, feature alignment, service behavior, template generation, candidate promotion checks, synthetic demo generation, and patient-group separation.

Web product QA is maintained in [qa/README.md](qa/README.md), with a
[test plan](qa/TEST_PLAN.md), [run report](qa/REPORT.md), and
[defect log](qa/DEFECTS.md). Install `requirements-web.txt` for the API tests;
the same pytest command discovers `qa/tests/`. Run `npm test` and
`npm run build` in `frontend/` for frontend regression and compilation.
Manual browser checks use a disposable localhost stand, separate from the
working account and history.

## Model artifact contract

Each active artifact directory contains:

- `model.cbm`: CatBoost model;
- `meta.json`: task, ordered features, categorical features, runtime, split strategy, and training configuration;
- `metrics.json`: final evaluation and simple baseline metrics;
- `schema.json`: input and cohort schema metadata.

See [docs/ARTIFACT_CONTRACT.md](docs/ARTIFACT_CONTRACT.md) for compatibility rules.

## Data and privacy

The original mixed dataset was provided by an academic supervisor for coursework and contained both real and fictional records. The original row-level dataset is not distributed in this public repository.

The public version uses synthetic demonstration records that do not represent real patients.

Private local data belongs under `private_data/raw` and `private_data/prepared`, both ignored by Git. A private dataset path can also be passed with `--data-dir`. Public examples, documentation, tests, CLI examples, and CI use synthetic records only.

Removing a direct identifier alone does not guarantee anonymization. Dates, rare diagnoses, institutions, and combinations of quasi-identifiers require a separate privacy review. Historical Git objects that contained row-level data require a controlled, separately approved cleanup; see `HISTORY_CLEANUP_PLAN.md`.

## Results

Previously committed metrics were produced before the patient-group split hardening and are retained only as historical artifacts until a controlled local retraining is completed. They must not be presented as results of the corrected methodology.

When results are recalculated, the report must include row count, patient-group count when available, feature count, split strategy, a simple baseline, final test metrics, and variability from grouped validation where applicable.

## Limitations

- small cohorts and high feature counts create substantial overfitting risk;
- some cohorts do not have a usable patient identifier and cannot claim group-aware validation;
- no external or prospective validation has been performed;
- saved models may not generalize to another institution or collection protocol;
- the project is not a medical device and provides no clinical recommendation;
- publication of derived model artifacts still requires a separate privacy and ownership decision.

## Educational and research disclaimer

Predictions are demonstration outputs for software-engineering and ML-learning purposes. They are not diagnoses, risk assessments for real people, treatment recommendations, or substitutes for qualified medical judgment.
