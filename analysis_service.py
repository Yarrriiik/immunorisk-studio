"""Прикладной слой одного клинического анализа.

Модуль не зависит от Streamlit и связывает подготовку данных, инференс и
формирование записи истории. Медицинская интерпретация результата намеренно
ограничена демонстрационными правилами MVP.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml_service import get_model_cohort_name, predict_patient


def calculate_risk(prediction: dict[str, Any]) -> str:
    """Return a compact result category for legacy history field ``risk``.

    The field name is kept for backward compatibility with existing local
    history records, but the value is task-aware: SOFA band for regression,
    threshold-based class for binary classification, and top class for
    multiclass classification.
    """
    task = prediction.get("task")
    if task == "regression":
        value = float((prediction.get("pred") or [0])[0])
        return "Высокий" if value >= 8 else "Средний" if value >= 5 else "Низкий"
    if task == "classification":
        probability = float((prediction.get("proba") or [0])[0])
        threshold = float(prediction.get("best_thr", 0.5))
        pred = int((prediction.get("pred") or [int(probability >= threshold)])[0])
        return "Положительный класс" if pred == 1 else "Отрицательный класс"
    if task == "multiclass":
        if prediction.get("pred"):
            return str(prediction["pred"][0])
        if prediction.get("top3"):
            return str(prediction["top3"][0][0][0])
    return "Не применимо"


def build_analysis_record(
    patient_data: dict[str, Any],
    cohort: str,
    prediction: dict[str, Any],
    *,
    username: str | None = None,
    doctor_name: str | None = None,
) -> dict[str, Any]:
    """Сформировать сериализуемую полную запись анализа для истории/экспорта."""
    patient_id = str(patient_data.get("patient_id") or "P-UNKNOWN")
    risk = calculate_risk(prediction)
    sofa = patient_data.get("sofa")
    if prediction.get("task") == "regression" and prediction.get("pred"):
        sofa = prediction["pred"][0]
    return {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "patient_id": patient_id,
        "cohort": cohort,
        "model_cohort": get_model_cohort_name(cohort) or prediction.get("cohort"),
        "username": username,
        "doctor": doctor_name,
        "status": "Завершен",
        "risk": risk,
        "sofa": sofa,
        "input_data": dict(patient_data),
        "prediction": prediction,
    }


def run_analysis(
    patient_data: dict[str, Any],
    cohort: str,
    *,
    username: str | None = None,
    doctor_name: str | None = None,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    prediction = predict_patient(patient_data, cohort, artifacts_dir=artifacts_dir)
    return build_analysis_record(
        patient_data,
        cohort,
        prediction,
        username=username,
        doctor_name=doctor_name,
    )
