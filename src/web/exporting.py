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


def export(analysis, parent, format):
    package = {"schema_version": 1, "analysis": analysis, "parent": parent}
    if format == "json":
        return json.dumps(package, ensure_ascii=False, indent=2, allow_nan=False).encode(), "application/json"
    records = [parent, analysis] if parent else [analysis]
    if format == "csv":
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(["analysis_id", "kind", "case_id", "cohort", "created_at", "model_id", "section", "name", "value"])
        for record in records:
            s = record["snapshot"]
            prefix = [record["id"], record["kind"], s["input"]["case_id"], s["input"]["cohort"], s["created_at"], s["model"]["id"]]
            for key, value in s["input"]["values"].items():
                writer.writerow([csv_cell(v) for v in [*prefix, "input", key, value]])
            writer.writerow([csv_cell(v) for v in [*prefix, "output", s["model"]["target_col"], json.dumps(s["prediction"], ensure_ascii=False)]])
            writer.writerow([csv_cell(v) for v in [*prefix, "reference", "SOFA", s["input"]["reference"].get("sofa")]])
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
        story += [Paragraph("Исходный анализ" if record["kind"]=="baseline" else "Сценарий", title),
                  p(f"Кейс: {s['input']['case_id']} · {s['input']['cohort']} · {s['created_at']}"), p(f"ID: {record['id']}"), p(f"Модель: {s['model']['id']}"),
                  p(f"Схема: {s['model']['contract_hash']}"),
                  p(f"Цель: {s['model']['target_col']}"), p(json.dumps(s["prediction"], ensure_ascii=False)),
                  p(f"Наблюдаемая SOFA (не вход модели): {s['input']['reference'].get('sofa') if s['input']['reference'].get('sofa') is not None else 'не указана'}"),
                  p(f"Заполнено: {s['quality']['filled_count']} / {s['quality']['total_count']} признаков. Количество не является оценкой надёжности."), Spacer(1, 12)]
        rows = [[p("Признак (название в модели)"), p("Значение")]]
        rows += [[p(k), p("Пропуск" if v is None else v)] for k, v in s["input"]["values"].items()]
        table = Table(rows, colWidths=[365, 145], repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#eeeee8")), ("VALIGN", (0,0), (-1,-1), "TOP"), ("LINEBELOW", (0,0), (-1,-1), .3, colors.HexColor("#cccccc")), ("BOTTOMPADDING", (0,0), (-1,-1), 8)]))
        story += [table, Spacer(1, 20)]
    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, rightMargin=40, leftMargin=40).build(story)
    return buffer.getvalue(), "application/pdf"
