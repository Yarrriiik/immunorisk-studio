"""Exports come from stored snapshots, never from a new inference call."""
import csv
import io
import json
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from report_generator import _register_cyrillic_fonts
from pathlib import Path
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont


def csv_cell(value):
    text = "" if value is None else str(value)
    return "'"+text if text.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")) else text


def display_number(value):
    if 0 < abs(value) < 0.005:
        return ("−" if value < 0 else "") + f"{abs(value):.3g}".replace(".", ",")
    return f"{value:.2f}".replace(".", ",")


def percent(value):
    if 0 < value < 0.00005:
        return "<0,01%"
    if 0.99995 <= value < 1:
        return ">99,99%"
    return display_number(value * 100) + "%"


def prediction_text(pred):
    if pred["task"] == "regression":
        return f"Прогноз SOFA (баллы): {display_number(pred['value'])}"
    if pred["task"] == "classification":
        return (f"Класс: {pred['predicted_label']}. Вероятность класса 1: "
                f"{percent(pred['positive_probability'])}. Порог: {percent(pred['threshold'])}. "
                "Сравнение выполнено до округления.")
    distribution = ", ".join(f"{p['label']} — {percent(p['probability'])}" for p in pred["probabilities"])
    return f"Класс: {pred['predicted_label']}. Вероятности: {distribution}"


def difference_text(before, after):
    if after["task"] == "regression":
        return display_number(after["value"] - before["value"]) + " балла"
    if after["task"] == "classification":
        return display_number((after["positive_probability"] - before["positive_probability"]) * 100) + " п. п."
    old = {item["label"]: item["probability"] for item in before["probabilities"]}
    return ", ".join(f"{item['label']}: {display_number((item['probability'] - old[item['label']]) * 100)} п. п."
                     for item in after["probabilities"])


def explanations(snapshot):
    exp = snapshot.get("experiment")
    shared = snapshot["input"].get("shared_only")
    if snapshot.get("explanation"):
        used = exp["used"] if shared else snapshot["quality"]["filled_feature_names"]
        yield "CatBoost", snapshot["model"]["id"], snapshot["explanation"], used, snapshot["quality"]["total_count"]
    if exp and exp.get("explanation"):
        yield exp["name"], exp["id"], exp["explanation"], exp["used"], exp["total"]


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
    normal, bold = _register_cyrillic_fonts()
    if normal == "Helvetica":
        font = Path(__file__).resolve().parents[2] / "frontend" / "public" / "assets" / "manrope.ttf"
        if font.exists():
            pdfmetrics.registerFont(TTFont("ImmunoriskManrope", str(font)))
            normal = bold = "ImmunoriskManrope"
    body = ParagraphStyle("Body", fontName=normal, fontSize=9, leading=13, wordWrap="CJK")
    title = ParagraphStyle("Title", parent=body, fontName=bold, fontSize=18, leading=24, spaceAfter=14)
    p = lambda text: Paragraph(escape(str(text)), body)
    story = [Paragraph("Immunorisk Studio", title), p("Учебная исследовательская система. Ответ модели не является клинической рекомендацией."), Spacer(1, 14)]
    for record in records:
        s = record["snapshot"]
        exp = s.get("experiment")
        single = s["input"].get("model_mode") == "experimental"
        shared = s["input"].get("shared_only", False)
        count = len(exp["used"]) if single or shared else s["quality"]["filled_count"]
        total = exp["total"] if single else s["quality"]["total_count"]
        story += [Paragraph("Исходный анализ" if record["kind"]=="baseline" else "Сценарий", title),
                  p(f"Кейс: {s['input']['case_id']} · {s['input']['cohort']} · {s['created_at']}"), p(f"ID: {record['id']}"), p(f"Модель: {s['model']['id']}"),
                  p(f"Схема: {s['model']['contract_hash']}"),
                  p(f"Цель: {s['model']['target_col']}"), p(prediction_text(s["prediction"])),
                  p(f"Заполнено: {count} / {total} признаков. Количество не является оценкой надёжности."), Spacer(1, 12)]
        if exp:
            both = s["input"]["model_mode"] == "both"
            if both:
                scope = "только общие поля" if shared else "все доступные поля"
                story += [p(f"Выше приведён ответ исходной модели CatBoost. Режим сравнения — {scope}.")]
                if s.get("other_scope"):
                    other = "на полном профиле" if shared else "на общих полях"
                    story += [p(f"Для справки, CatBoost {other}. " + prediction_text(s["other_scope"]))]
            story += [p(f"Экспериментальная модель · {exp['name']} · {exp['id']}"),
                      p(f"Использовано полей: {len(exp['used'])} из {exp['total']}. Звёздочкой отмечены использованные значения.")]
            if both:
                story += [p(prediction_text(exp["prediction"])),
                          p("Экспериментальная минус исходная: " + difference_text(s["prediction"], exp["prediction"]))]
            if parent and record is analysis and both:
                story += [p("Изменение экспериментального прогноза в сценарии: " +
                            difference_text(parent["snapshot"]["experiment"]["prediction"], exp["prediction"]))]
            story += [Spacer(1, 8)]
        if s.get("stability"):
            story += [p("Устойчивость прогноза"),
                      p("По одному пропускаем показатели или меняем число на 10% (целую шкалу на единицу). "
                        "Это проверка чувствительности, она не оценивает точность.")]
            for check in s["stability"]:
                name = exp["name"] if check["source"] == "experimental" else "CatBoost"
                if check["status"] != "ready":
                    reason = "недостаточно данных" if check["status"] == "insufficient" else "проверка недоступна"
                    story.append(p(f"{name} · {reason}"))
                    continue
                answer = exp["prediction"] if check["source"] == "experimental" else s["prediction"]
                amount = check["max_shift"]
                effect = f"Максимальное изменение SOFA — {display_number(amount)}"
                if answer["task"] != "regression":
                    label = 1 if answer["task"] == "classification" else answer["predicted_label"]
                    effect = (f"Максимальное изменение вероятности класса {label} — {display_number(amount * 100)} п. п. "
                              f"Смен класса — {check['flips']}")
                story.append(p(f"{name} · Пропуски — {check['omissions']}. Изменения чисел — {check['variations']}. {effect}"))
                for item in check["examples"]:
                    fields = " и ".join(item["fields"])
                    change = "Пропуск поля " + fields if item["value"] is None else fields + " = " + display_number(item["value"])
                    story.append(p(change + ". " + prediction_text(item["prediction"])))
            story.append(Spacer(1, 8))
        reference = s["input"]["reference"].get("sofa")
        if reference is not None:
            story += [p(f"Наблюдаемая SOFA (не вход модели): {display_number(reference)} балла")]
        if parent and record is analysis:
            change = difference_text(parent["snapshot"]["prediction"], s["prediction"])
            story += [p(f"Сценарий минус исходный прогноз (до округления): {change}"), Spacer(1, 8)]
        if count < total:
            story += [p("Неполный профиль. Модель получила пропуски."), Spacer(1, 8)]
        for report in s["quality"].get("reports", []):
            story += [p(f"Качество входных данных · {report['name']} · {report['used']} из {report['total']}")]
            for key, label in [("missing", "Пропуски среди ведущих полей"), ("withheld", "Вне режима сравнения"),
                               ("below", "Ниже наблюдаемого диапазона"), ("above", "Выше наблюдаемого диапазона")]:
                if report[key]:
                    story.append(p(label + " — " + ", ".join(report[key])))
            if report["reference_rows"] is None:
                story.append(p("Диапазоны не проверены."))
            else:
                source = "Размеченная часть исходной таблицы" if report["method"] == "catboost" else "Обучающая таблица"
                checked = report["used"] - len(report["unchecked"])
                story.append(p(f"{source} · строк {report['reference_rows']}. Сверено полей {checked} из {report['used']}. "
                               "Диапазоны описывают выборку и не задают медицинские нормы."))
        for name, _, explanation, used, _ in explanations(s):
            label = explanation["label"]
            scale = "баллы SOFA" if label is None else f"оценка класса {label} до преобразования в вероятность"
            story += [Spacer(1, 8), p(f"{name} · Наибольшие вклады ({scale})"),
                      p(f"База {display_number(explanation['base'])} · Сумма с вкладами {display_number(explanation['score'])}")]
            for key, value in sorted(explanation["contributions"].items(), key=lambda pair: -abs(pair[1]))[:5]:
                status = "" if key in used else " (исключено)" if s["input"]["values"].get(key) is not None else " (пропуск)"
                story.append(p(f"{key}{status}  {display_number(value)}"))
            story += [p("Вклады описывают расчёт модели и не устанавливают причинную связь."), Spacer(1, 8)]
        units = s["quality"].get("units", {})
        rows = [[p("Признак (название в модели)"), p("Значение")]]
        rows += [[p(k + (" *" if exp and k in exp["used"] else "")), p("Пропуск" if v is None else f"{v} {units.get(k, '')}".rstrip())] for k, v in s["input"]["values"].items()]
        table = Table(rows, colWidths=[365, 145], repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#eeeee8")), ("VALIGN", (0,0), (-1,-1), "TOP"), ("LINEBELOW", (0,0), (-1,-1), .3, colors.HexColor("#cccccc")), ("BOTTOMPADDING", (0,0), (-1,-1), 8)]))
        story += [table, Spacer(1, 20)]
    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, rightMargin=40, leftMargin=40).build(story)
    return buffer.getvalue(), "application/pdf"
