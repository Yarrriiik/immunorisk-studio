"""Compare first-block and deployed inputs with Excel. Output only aggregate checks."""
import json

import pandas as pd

from scripts.check_project import verify_training_data
from src.cohorts.targets import COHORT_TARGETS
from src.indicators import rule
from src.pipeline.convert_all import COHORT_FILES, DATA_RAW, clean_cell, find_first, normalize_colname, pick_main_sheet
from src.pipeline.quality import FIRST
from src.pipeline.train_all import DEFAULT_PRIVATE_DATA_DIR, PROJECT_ROOT
from src.predict import load_artifacts


def compare_column(raw, prepared):
    source = raw.map(clean_cell)
    lost = 0
    if pd.api.types.is_numeric_dtype(prepared):
        numeric = pd.to_numeric(source, errors="coerce")
        lost = int((source.notna() & numeric.isna()).sum())
        source = numeric
    else:
        source, prepared = source.astype("string"), prepared.astype("string")
    mismatch = (source.isna() != prepared.isna()) | (source.notna() & prepared.notna() & source.ne(prepared))
    return lost, int(mismatch.sum())


def audit(cohort):
    model = load_artifacts(cohort)
    verify_training_data(model.meta, PROJECT_ROOT, DEFAULT_PRIVATE_DATA_DIR)
    path = DATA_RAW / COHORT_FILES[cohort]
    raw = pd.read_excel(path, sheet_name=pick_main_sheet(path))
    raw.columns = [normalize_colname(c) for c in raw]
    data = pd.read_parquet(DEFAULT_PRIVATE_DATA_DIR / f"{cohort}.parquet")
    if len(raw) != len(data) or not raw.columns.is_unique:
        raise ValueError(f"{cohort}: rows or column names changed")
    aliases = {"sex": find_first(raw, ["Пол", "sex"]), "age": find_first(raw, ["Возраст", "age"]),
               "patient_id": find_first(raw, ["№", "Пор.№", "Л №", "ID", "№ баз.", "номер", "patient_id"])}
    names = {model.target_col, "patient_id", *FIRST[cohort], *model.features}
    losses, inconsistent, violations = {}, {}, {}
    for name in sorted(names):
        original = aliases.get(name, name)
        lost, different = compare_column(raw[original], data[name])
        if lost:
            losses[original] = lost
        if different:
            inconsistent[name] = different
    labeled = data.loc[data[model.target_col].notna()]
    for name in model.features:
        if name not in model.cat_features:
            item = rule(cohort, name)
            count = sum(bool(item.error(v)) for v in labeled[name].dropna())
            if count:
                violations[name] = count
    report = {
        "rows": len(data), "labeled": len(labeled), "verified_columns_including_aliases": len(names),
        "source_conversion_losses": losses, "mismatches_after_conversion": inconsistent,
        "deployed_input_violations": violations,
        "deployed_missing_fraction": float(labeled[model.features].isna().mean().mean()),
        "duplicate_deployed_profiles": int(labeled[model.features].duplicated().sum()),
        "repeated_ids": int((labeled.groupby("patient_id").size() > 1).sum()),
        "ids_with_different_sex_codes": int((labeled.groupby("patient_id")["sex"].nunique() > 1).sum()),
        "deployed_inputs_outside_reviewed_list": len(set(model.features) - set(FIRST[cohort])),
    }
    if cohort == "sepsis":
        report["later_second_date"] = int((labeled["Дата анализа.1"] > labeled["Дата анализа"]).sum())
    if cohort == "il2_postcovid":
        report["missing_age_by_class"] = labeled["лет"].isna().groupby(labeled[model.target_col]).sum().to_dict()
    return report


if __name__ == "__main__":
    reports = {c: audit(c) for c in COHORT_TARGETS}
    print(json.dumps(reports, ensure_ascii=False, indent=2, allow_nan=False))
    if any(row["mismatches_after_conversion"] for row in reports.values()):
        raise SystemExit(1)
