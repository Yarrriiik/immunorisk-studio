"""
Report Generator - Generates PDF reports for patient analysis
"""
from io import BytesIO
from datetime import datetime
from typing import Dict, Any, Optional
import json
from pathlib import Path
import pandas as pd

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


def _register_cyrillic_fonts() -> tuple[str, str]:
    """Register a Unicode font family for PDFs and return normal/bold names."""
    if not REPORTLAB_AVAILABLE:
        return "Helvetica", "Helvetica-Bold"

    normal_name = "ImmunoriskUnicode"
    bold_name = "ImmunoriskUnicode-Bold"

    if normal_name in pdfmetrics.getRegisteredFontNames() and bold_name in pdfmetrics.getRegisteredFontNames():
        return normal_name, bold_name

    font_candidates = [
        (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\arialbd.ttf"),
        (r"C:\Windows\Fonts\calibri.ttf", r"C:\Windows\Fonts\calibrib.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("/usr/local/share/fonts/DejaVuSans.ttf", "/usr/local/share/fonts/DejaVuSans-Bold.ttf"),
    ]

    for normal_path, bold_path in font_candidates:
        normal = Path(normal_path)
        bold = Path(bold_path)
        if normal.exists() and bold.exists():
            pdfmetrics.registerFont(TTFont(normal_name, str(normal)))
            pdfmetrics.registerFont(TTFont(bold_name, str(bold)))
            return normal_name, bold_name

    # Fallback keeps PDF generation available, but Cyrillic may not render.
    return "Helvetica", "Helvetica-Bold"


def generate_pdf_report(
    patient_data: Dict[str, Any],
    prediction_result: Dict[str, Any],
    cohort: str,
    cohort_info: Dict[str, Any],
    doctor_name: str,
    analysis_date: str | None = None,
) -> Optional[BytesIO]:
    """
    Generate PDF report for patient analysis
    
    Returns:
        BytesIO object with PDF content, or None if reportlab is not available
    """
    if not REPORTLAB_AVAILABLE:
        return None
    
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.2 * cm,
        bottomMargin=1.2 * cm,
    )
    story = []
    styles = getSampleStyleSheet()
    normal_font, bold_font = _register_cyrillic_fonts()
    
    # Custom styles
    normal_style = ParagraphStyle(
        'CustomNormal',
        parent=styles['Normal'],
        fontName=normal_font,
        fontSize=10,
        leading=13
    )

    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontName=bold_font,
        fontSize=20,
        textColor=colors.HexColor('#2a5c8a'),
        spaceAfter=12,
        alignment=TA_CENTER
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontName=bold_font,
        fontSize=14,
        textColor=colors.HexColor('#2a5c8a'),
        spaceAfter=8,
        spaceBefore=8
    )
    
    # Title (English only to avoid font issues)
    story.append(Paragraph("Immunorisk Studio", title_style))
    story.append(Paragraph("Patient Analysis Report", heading_style))
    story.append(Spacer(1, 0.2*cm))
    
    # Patient Information
    story.append(Paragraph("Patient Information", heading_style))
    patient_info_data = [
        ["Parameter", "Value"],
        ["Patient ID", patient_data.get("patient_id", "N/A")],
        ["Analysis date", analysis_date or datetime.now().strftime("%d.%m.%Y %H:%M")],
        ["Cohort", cohort],
        ["Doctor", doctor_name],
    ]
    
    if "age" in patient_data:
        patient_info_data.append(["Age", str(patient_data.get("age", "N/A"))])
    if "sex" in patient_data:
        # Map Russian sex to English for report
        sex_raw = str(patient_data.get("sex", "N/A"))
        if sex_raw in ("Мужской", "М"):
            sex_val = "Male"
        elif sex_raw in ("Женский", "Ж"):
            sex_val = "Female"
        else:
            sex_val = sex_raw
        patient_info_data.append(["Sex", sex_val])
    
    patient_table = Table(patient_info_data, colWidths=[6*cm, 10*cm])
    patient_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2a5c8a')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, -1), normal_font),
        ('FONTNAME', (0, 0), (-1, 0), bold_font),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fa')]),
    ]))
    story.append(patient_table)
    story.append(Spacer(1, 0.25*cm))
    
    # Prediction Results
    story.append(Paragraph("Prediction Results", heading_style))
    
    # Calculate a task-aware result category. Regression cohorts return a
    # clinical scale category, binary cohorts return the model decision, and
    # multiclass cohorts return the predicted class. Do not call every output
    # a "risk" because several cohorts do not solve a risk-probability task.
    task_type = prediction_result["task"]
    result_category = "N/A"
    if task_type == "regression":
        pred_value = prediction_result["pred"][0] if prediction_result["pred"] else 0
        if pred_value >= 8:
            result_category = "High"
        elif pred_value >= 5:
            result_category = "Medium"
        else:
            result_category = "Low"
    elif task_type == "classification":
        proba = prediction_result.get("proba", [0])[0] if prediction_result.get("proba") else 0
        threshold = prediction_result.get("best_thr", 0.5)
        pred_binary = prediction_result.get("pred", [int(proba >= threshold)])[0]
        result_category = "Positive" if int(pred_binary) == 1 else "Negative"
    else:  # multiclass
        top_pred = prediction_result.get("top3", [[("", 0)]])[0][0] if prediction_result.get("top3") else ("N/A", 0)
        result_category = str(top_pred[0])

    category_label = {
        "regression": "SOFA category",
        "classification": "Prediction category",
        "multiclass": "Predicted class",
    }.get(task_type, "Result category")

    results_data = [
        ["Parameter", "Value"],
        ["Task type", task_type],
        [category_label, result_category],
    ]
    
    if task_type == "regression":
        pred_value = prediction_result["pred"][0] if prediction_result["pred"] else 0
        results_data.append(["Prediction", f"{pred_value:.2f}"])
        results_data.append(["Target metric", cohort_info.get("target", "N/A")])
    elif task_type == "classification":
        proba = prediction_result.get("proba", [0])[0] if prediction_result.get("proba") else 0
        pred_binary = prediction_result.get("pred", [0])[0] if prediction_result.get("pred") else 0
        results_data.append(["Probability", f"{proba*100:.1f}%"])
        results_data.append(["Prediction", "Positive" if pred_binary == 1 else "Negative"])
        threshold = prediction_result.get("best_thr", 0.5)
        results_data.append(["Threshold", f"{threshold*100:.0f}%"])
    else:  # multiclass
        top_pred = prediction_result.get("top3", [[("", 0)]])[0][0] if prediction_result.get("top3") else ("", 0)
        results_data.append(["Probability", f"{top_pred[1]*100:.1f}%"])
    
    results_table = Table(results_data, colWidths=[6*cm, 10*cm])
    results_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3a9e7a')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, -1), normal_font),
        ('FONTNAME', (0, 0), (-1, 0), bold_font),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fa')]),
    ]))
    story.append(results_table)
    story.append(Spacer(1, 0.25*cm))
    
    # Key Patient Data
    story.append(Paragraph("Key patient metrics", heading_style))
    key_data = []
    key_fields = ["leukocytes", "crp", "pct", "sofa", "platelets", "creatinine", "bilirubin", 
                  "neutrophils", "lymphocytes", "temperature"]
    
    for field in key_fields:
        if field in patient_data:
            value = patient_data[field]
            field_name = {
                "leukocytes": "Leukocytes",
                "crp": "C-reactive protein (CRP)",
                "pct": "Procalcitonin",
                "sofa": "SOFA score",
                "platelets": "Platelets",
                "creatinine": "Creatinine",
                "bilirubin": "Bilirubin",
                "neutrophils": "Neutrophils",
                "lymphocytes": "Lymphocytes",
                "temperature": "Temperature"
            }.get(field, field)
            key_data.append([field_name, str(value)])
    
    if key_data:
        key_data.insert(0, ["Metric", "Value"])
        key_table = Table(key_data, colWidths=[6*cm, 10*cm])
        key_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4a8bc5')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, -1), normal_font),
            ('FONTNAME', (0, 0), (-1, 0), bold_font),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fa')]),
        ]))
        story.append(key_table)
        story.append(Spacer(1, 0.2*cm))
    
    # Footer
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        f"Report generated: {datetime.now().strftime('%d.%m.%Y %H:%M')}",
        ParagraphStyle('Footer', parent=normal_style, fontName=normal_font, fontSize=9, alignment=TA_CENTER, textColor=colors.grey)
    ))
    story.append(Paragraph(
        "Immunorisk Studio v1.0 • Intelligent immune response modelling system",
        ParagraphStyle('FooterSmall', parent=normal_style, fontName=normal_font, fontSize=8, alignment=TA_CENTER, textColor=colors.grey)
    ))
    
    # Build PDF
    doc.build(story)
    buffer.seek(0)
    return buffer


def generate_csv_history(history_data: list[Dict[str, Any]]) -> bytes:
    """
    Generate CSV bytes from history data for download
    
    Returns:
        CSV bytes (utf-8-sig encoded for Excel compatibility)
    """
    if not history_data:
        # Return empty CSV with headers
        headers = "ID анализа,ID пациента,Дата анализа,Когорта,Категория результата,SOFA,Врач,Статус\n"
        return headers.encode('utf-8-sig')
    
    df = pd.DataFrame(history_data)
    
    if "analysis_id" not in df.columns:
        df["analysis_id"] = df.get("id", "A-UNKNOWN")

    if "patient_id" not in df.columns:
        df["patient_id"] = "P-UNKNOWN"
    
    for nested_column in ("input_data", "prediction"):
        if nested_column in df.columns:
            df[nested_column] = df[nested_column].apply(
                lambda value: json.dumps(value, ensure_ascii=False, default=str)
                if isinstance(value, (dict, list)) else value
            )

    # Stable public export contract; legacy records simply omit newer fields.
    csv_columns = [
        "analysis_id", "patient_id", "created_at", "date", "cohort", "model_cohort",
        "username", "risk", "sofa", "doctor", "status", "input_data", "prediction",
    ]
    
    # Select only available columns
    available_columns = [col for col in csv_columns if col in df.columns]
    if not available_columns:
        # Fallback: use all available columns
        available_columns = [col for col in df.columns if col not in ["prediction", "id"]]
    
    df_export = df[available_columns].copy()
    
    # Rename columns for better readability
    column_mapping = {
        "analysis_id": "ID анализа",
        "patient_id": "ID пациента",
        "created_at": "Дата ISO 8601",
        "date": "Дата анализа",
        "cohort": "Когорта",
        "model_cohort": "Код модели",
        "username": "Пользователь",
        "risk": "Категория результата",
        "sofa": "SOFA",
        "doctor": "Врач",
        "status": "Статус",
        "input_data": "Входные данные JSON",
        "prediction": "Результат JSON",
    }
    df_export = df_export.rename(columns=column_mapping)
    
    # Convert to CSV bytes
    csv_string = df_export.to_csv(index=False, encoding='utf-8-sig')
    return csv_string.encode('utf-8-sig')


def generate_json_analysis(analysis_record: Dict[str, Any]) -> bytes:
    """Generate a complete, human-readable UTF-8 JSON analysis export."""
    return json.dumps(
        analysis_record, ensure_ascii=False, indent=2, default=str
    ).encode("utf-8")
