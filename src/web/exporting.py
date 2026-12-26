"""Exports come from stored snapshots, never from a new inference call."""
import csv
import io
import json
from .pdf_report import build_pdf, explanations, difference_text, percent, display_number, prediction_text


def csv_cell(value):
    text = "" if value is None else str(value)
    return "'"+text if text.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")) else text


def export(analysis, parent, format):
    package = {"schema_version": 1, "analysis": analysis, "parent": parent}
    if format == "json":
        return json.dumps(package, ensure_ascii=False, indent=2, allow_nan=False).encode(), "application/json"
    records = [parent, analysis] if parent else [analysis]
    if format == "csv":
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(["analysis_id", "kind", "case_id", "cohort", "created_at", "model_id", "section", "name", "value", "unit", "filled_count", "total_count"])
        for record in records:
            s = record["snapshot"]
            prefix = [record["id"], record["kind"], s["input"]["case_id"], s["input"]["cohort"], s["created_at"], s["model"]["id"]]
            quality = s["quality"]
            coverage = [quality["filled_count"], quality["total_count"]]
            exp = s.get("experiment")
            mode = s["input"].get("model_mode", "original")
            shared = s["input"].get("shared_only", False)
            if shared:
                coverage[0] = len(exp["used"])
            if mode == "experimental":
                coverage = [len(exp["used"]), exp["total"]]
            if s.get("other_scope"):
                alt_count = quality["filled_count"] if shared else len(exp["used"])
                writer.writerow([csv_cell(v) for v in [*prefix, "other_scope", "full" if shared else "shared",
                                 json.dumps(s["other_scope"], ensure_ascii=False), "", alt_count, coverage[1]]])
                writer.writerow([csv_cell(v) for v in [*prefix, "comparison_scope", "scope",
                                 "shared" if shared else "full", "", *coverage]])
            for report in quality.get("reports", []):
                identifier = s["model"]["id"] if report["method"] == "catboost" else exp["id"]
                writer.writerow([csv_cell(v) for v in [*prefix[:-1], identifier, "input_quality", report["name"],
                                 json.dumps(report, ensure_ascii=False), "", report["used"], report["total"]]])
            for check in s.get("stability", []):
                experimental = check["source"] == "experimental"
                identifier = exp["id"] if experimental else s["model"]["id"]
                title = exp["name"] if experimental else "CatBoost"
                counts = [len(exp["used"]), exp["total"]] if experimental else coverage
                unit = "баллы SOFA" if s["prediction"]["task"] == "regression" else "доля вероятности"
                writer.writerow([csv_cell(v) for v in [*prefix[:-1], identifier, "stability", title,
                                 json.dumps(check, ensure_ascii=False), unit, *counts]])
            for title, identifier, explanation, used, total in explanations(s):
                writer.writerow([csv_cell(v) for v in [*prefix[:-1], identifier, "explanation", title,
                                 json.dumps(explanation, ensure_ascii=False), "", len(used), total]])
            for key, value in s["input"]["values"].items():
                writer.writerow([csv_cell(v) for v in [*prefix, "input", key, value, quality.get("units", {}).get(key), *coverage]])
            writer.writerow([csv_cell(v) for v in [*prefix, "output", s["model"]["target_col"], json.dumps(s["prediction"], ensure_ascii=False), s["prediction"].get("unit"), *coverage]])
            if exp:
                alternate = [*prefix[:-1], exp["id"]]
                counts = [len(exp["used"]), exp["total"]]
                if mode == "both":
                    writer.writerow([csv_cell(v) for v in [*alternate, "experimental_output", s["model"]["target_col"],
                                     json.dumps(exp["prediction"], ensure_ascii=False), exp["prediction"].get("unit"), *counts]])
                writer.writerow([csv_cell(v) for v in [*alternate, "experimental_inputs", exp["name"],
                                 json.dumps(exp["used"], ensure_ascii=False), "", *counts]])
            writer.writerow([csv_cell(v) for v in [*prefix, "reference", "SOFA", s["input"]["reference"].get("sofa"), "баллы", *coverage]])
        return stream.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8"
    return build_pdf(analysis, parent), "application/pdf"
