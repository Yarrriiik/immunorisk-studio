import json
from io import StringIO

import pandas as pd

import auth_service
from analysis_service import build_analysis_record, calculate_risk
from report_generator import generate_csv_history, generate_json_analysis


def test_analysis_record_contains_input_prediction_and_actor():
    prediction = {"cohort": "ihd", "task": "classification", "proba": [0.8], "pred": [1], "best_thr": 0.2}
    record = build_analysis_record(
        {"patient_id": "P-7", "age": 60},
        "ИБС",
        prediction,
        username="doctor",
        doctor_name="Иванов И.И.",
    )
    assert record["schema_version"] == 2
    assert record["input_data"]["age"] == 60
    assert record["prediction"] == prediction
    assert record["risk"] == "Положительный класс"
    assert record["model_cohort"] == "ihd"


def test_classification_category_uses_model_threshold():
    assert calculate_risk({"task": "classification", "proba": [0.3], "best_thr": 0.2}) == "Положительный класс"
    assert calculate_risk({"task": "classification", "proba": [0.3], "best_thr": 0.5}) == "Отрицательный класс"


def test_multiclass_history_category_uses_predicted_class():
    assert calculate_risk({"task": "multiclass", "pred": ["class-a"]}) == "class-a"


def test_history_write_is_atomic_and_does_not_mutate_caller(tmp_path, monkeypatch):
    database = tmp_path / "users.json"
    monkeypatch.setattr(auth_service, "USERS_DB_PATH", database)
    auth_service.save_users({"demo": {"history": [], "stats": {}}})
    source = {"patient_id": "P-1", "prediction": {"pred": [1]}}

    stored = auth_service.add_to_user_history("demo", source)

    assert "analysis_id" not in source
    assert stored["analysis_id"] == "A-001"
    assert not database.with_suffix(".json.tmp").exists()
    assert auth_service.get_user_history("demo")[0]["prediction"] == {"pred": [1]}


def test_json_and_csv_exports_keep_complete_analysis():
    record = {
        "analysis_id": "A-001",
        "patient_id": "P-1",
        "cohort": "Сепсис",
        "input_data": {"age": 50},
        "prediction": {"pred": [4.2]},
    }
    exported_json = json.loads(generate_json_analysis(record).decode("utf-8"))
    exported_csv = generate_csv_history([record]).decode("utf-8-sig")
    assert exported_json["input_data"] == {"age": 50}
    exported_frame = pd.read_csv(StringIO(exported_csv))
    assert json.loads(exported_frame.loc[0, "Входные данные JSON"]) == {"age": 50}
    assert json.loads(exported_frame.loc[0, "Результат JSON"]) == {"pred": [4.2]}
