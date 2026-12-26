"""Adapters around the existing inference engine. Never reinterpret model outputs."""
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from src.predict import load_artifacts, predict_df, PredictionError, ArtifactError
from src.indicators import ALIASES, SEX_LEVELS, category_text, describe, rule
from src.pipeline.discrepancies import source_advice
from src.synthetic import VARIANTS
from .models import Input
from . import explanations, input_quality, stability, versions

ROOT = Path(__file__).resolve().parents[2]
NAMES = {"sepsis": "Сепсис", "peritonitis": "Перитонит", "ihd": "Ишемическая болезнь сердца", "il2_postcovid": "IL-2 / постковид"}


class Problem(Exception):
    def __init__(self, status: int, code: str, message: str, issues=None):
        self.status, self.code, self.message, self.issues = status, code, message, issues or []


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def schema(cohort, artifacts):
    if cohort not in NAMES:
        raise Problem(404, "cohort_not_found", "Направление не найдено.")
    try:
        raw = (Path(artifacts) / cohort / "schema.json").read_bytes()
        source = json.loads(raw)
        meta = json.loads((Path(artifacts) / cohort / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Problem(503, "schema_unavailable", "Схема направления недоступна.")
    return {"cohort": cohort, "schema_version": source.get("schema_version", 1), "contract_hash": hashlib.sha256(raw).hexdigest(),
            "min_present_features": meta.get("input_contract", {}).get("min_present_features", 1),
            "features": [{"name": f["name"], "label": f["name"], "type": f["type"], "required": f.get("required", False),
                          **describe(cohort, f["name"]), "section": "additional", "options": None} for f in source["features"]]}


def identity(cohort, artifacts):
    s = schema(cohort, artifacts)
    try:
        art = load_artifacts(cohort, Path(artifacts))
        h = hashlib.sha256()
        for name in ("model.cbm", "meta.json", "metrics.json", "schema.json"):
            h.update(name.encode()); h.update((Path(artifacts) / cohort / name).read_bytes())
    except (OSError, PredictionError):
        raise Problem(503, "model_unavailable", "Модель направления недоступна. Входные данные сохранены в форме.")
    return {"id": h.hexdigest(), "schema_version": s["schema_version"], "contract_hash": s["contract_hash"], "task": art.task, "target_col": art.target_col}


def issue(code, name, message, severity="error"):
    return {"code": code, "field": name, "message": message, "severity": severity}


def normalize(inp: Input, artifacts, *, resolved=None):
    s = schema(inp.cohort, artifacts)
    if inp.contract_hash != s["contract_hash"]:
        raise Problem(409, "contract_changed", "Схема входов обновилась. Откройте форму заново.")
    fields = {f["name"]: f for f in s["features"]}
    values, issues = {}, []
    for name, value in inp.values.items():
        if name not in fields:
            issues.append(issue("unknown_feature", name, "Название отсутствует в схеме модели.")); continue
        if value is None or isinstance(value, str) and not value.strip():
            values[name] = None; continue
        if fields[name]["type"] == "numeric":
            try:
                number = float(str(value).strip().replace(",", "."))
                if not math.isfinite(number):
                    raise ValueError()
                if reason := rule(inp.cohort, name).error(number):
                    issues.append(issue("invalid_value", name, reason))
                else:
                    values[name] = number
            except (ValueError, OverflowError):
                issues.append(issue("invalid_number", name, "Введите конечное число; допустима десятичная запятая."))
        else:
            text = str(value).strip()
            if len(text) > 500:
                issues.append(issue("too_long", name, "Значение длиннее 500 символов."))
            else:
                values[name] = category_text(inp.cohort, name, text)
                if values[name] != text:
                    issues.append(issue("category_format", name,
                                        f"Формат приведён к записи в таблице обучения «{values[name]}».", "warning"))
    for first, second in ALIASES.get(inp.cohort, ()):
        if values.get(first) is not None and values.get(second) is not None and values[first] != values[second]:
            issues.append(issue("alias_conflict", second, f"Значения «{first}» и «{second}» расходятся."))
    filled = [k for k, v in values.items() if v is not None]
    for name, f in fields.items():
        if f["required"] and name not in filled:
            issues.append(issue("required_feature", name, "Этот признак обязателен по схеме модели."))
    if len(filled) < s["min_present_features"]:
        minimum = s["min_present_features"]
        message = ("Заполните хотя бы один признак." if minimum == 1
                   else f"Минимальное число заполненных признаков: {minimum}.")
        issues.append(issue("insufficient_input", None, message))
    if inp.shared_only and inp.model_mode != "both":
        issues.append(issue("invalid_scope", None, "Общие поля доступны только при сравнении двух моделей."))
    if inp.model_mode != "original":
        resolved = resolved or versions.resolve(inp.cohort, identity(inp.cohort, artifacts), s)
        info, candidate = resolved
        if candidate is None:
            raise Problem(503, "experiment_unavailable", info["unavailable"])
        used = set(filled).intersection(candidate.features)
        for key in sorted(used.intersection(candidate.categories)):
            if versions.category_code(candidate, key, values[key]) is None:
                issues.append(issue("unknown_category", key, "Код не встречался при обучении экспериментальной модели. "
                                    "Уточните значение или оставьте поле пустым."))
        if not used:
            issues.append(issue("no_shared_features", None, "Заполните хотя бы одно поле экспериментальной модели."))
        elif len(used) < len(candidate.features):
            issues.append(issue("partial_experiment", None,
                                f"Для экспериментальной модели заполнено {len(used)} из {len(candidate.features)} полей. "
                                "Для пропущенных числовых значений используются медианы обучения.", "warning"))
    effective = set(filled)
    if inp.model_mode != "original" and (inp.model_mode == "experimental" or inp.shared_only):
        effective.intersection_update(candidate.features)
    supplied = {k: values[k] for k in filled if k in effective}
    if not any(i["severity"] == "error" for i in issues):
        for name, message in source_advice(inp.cohort, supplied):
            issues.append(issue("source_review", name, message, "warning"))
        if inp.cohort == "il2_postcovid" and inp.model_mode != "experimental" and not inp.shared_only:
            issues.append(issue("source_review", "лет",
                                "В исходных данных возраст часто пропущен в одной группе. "
                                "CatBoost может реагировать на сам пропуск. Экспериментальная модель возраст не использует.",
                                "warning"))
        for name in supplied:
            if name in {"Пол", "пол", "sex"} and supplied[name] not in SEX_LEVELS[inp.cohort]:
                issues.append(issue("source_review", name,
                                    "Такой записи нет в словаре исходной модели. Сверьте формат или оставьте поле пустым.",
                                    "warning"))
    # The minimal profile follows schema order. Manual inputs never require a demo file.
    profile = list(fields)[:VARIANTS["minimal"]]
    if inp.model_mode != "experimental" and filled and len(filled) < len(fields):
        issues.append(issue("partial_input", None, "Пропуски передаются модели. Количество полей не является оценкой надёжности.", "warning"))
    normalized = inp.model_dump(); normalized["values"] = values
    result = {"valid": not any(i["severity"] == "error" for i in issues), "normalized_input": normalized, "filled_count": len(filled), "total_count": len(fields),
            "units": {k: fields[k]["unit"] for k in filled if fields[k]["unit"]},
            "filled_feature_names": filled, "profile_filled_count": len(set(profile) & set(filled)), "profile_total_count": len(profile), "issues": issues}
    if result["valid"]:
        try:
            result["reports"] = input_quality.reports(inp, artifacts, values, resolved)
        except Exception as exc:
            input_quality.LOG.warning("Input report unavailable (%s)", type(exc).__name__)
    return result


def calculate(inp, artifacts, expected_model=None):
    resolved = None
    if inp.model_mode != "original":
        source = identity(inp.cohort, artifacts)
        resolved = versions.resolve(inp.cohort, source, schema(inp.cohort, artifacts))
    quality = normalize(inp, artifacts, resolved=resolved)
    if not quality["valid"]:
        raise Problem(422, "invalid_input", "Проверьте входные данные.", quality["issues"])
    model = source if resolved else identity(inp.cohort, artifacts)
    snapshot = {"input": quality["normalized_input"], "quality": quality, "created_at": utcnow()}
    if resolved:
        info, candidate = resolved
        values = snapshot["input"]["values"]
        try:
            answer = versions.infer(candidate, values)
        except Exception as exc:
            raise Problem(422, "experiment_failed", "Экспериментальная модель не смогла обработать профиль.") from exc
        snapshot["experiment"] = {"name": info["name"], "id": info["id"], "prediction": answer,
                                  "used": [k for k in candidate.features if values.get(k) is not None],
                                  "total": len(candidate.features)}
        explanations.attach(snapshot["experiment"], explanations.experimental_explanation, candidate, values)
        if inp.model_mode == "experimental":
            model = {**model, "id": info["id"]}
    if expected_model and model != expected_model:
        raise Problem(409, "model_changed", "Модель исходного анализа обновилась. Создайте новый исходный анализ.")
    def check_stability():
        stability.attach(snapshot, schema(inp.cohort, artifacts), resolved[1] if resolved else None,
                         lambda batch: predict_rows(inp.cohort, artifacts, batch))

    if inp.model_mode == "experimental":
        snapshot.update(model=model, prediction=answer)
        check_stability()
        return snapshot
    values = snapshot["input"]["values"]
    effective = values
    if inp.model_mode == "both":
        shared = {k: values[k] for k in snapshot["experiment"]["used"]}
        effective, alternate = (shared, values) if inp.shared_only else (values, shared)
    snapshot.update(model=model, prediction=_predict(inp.cohort, artifacts, effective))
    if inp.model_mode == "both":
        snapshot["other_scope"] = (_predict(inp.cohort, artifacts, alternate)
                                   if len(shared) < quality["filled_count"] else snapshot["prediction"])
    explanations.attach(snapshot, explanations.catboost_explanation, inp.cohort, Path(artifacts), effective)
    check_stability()
    if identity(inp.cohort, artifacts) != model:
        raise Problem(409, "model_changed", "Модель изменилась во время расчёта. Повторите запрос.")
    return snapshot


def _predict(cohort, artifacts, values):
    return predict_rows(cohort, artifacts, [values])[0]


def predict_rows(cohort, artifacts, rows):
    try:
        raw = predict_df(cohort, pd.DataFrame(rows), Path(artifacts))
    except ArtifactError:
        raise Problem(503, "invalid_prediction", "Проверьте модель и её метаданные.")
    except PredictionError:
        raise Problem(422, "prediction_failed", "Модель не смогла обработать профиль. Проверьте значения категорий.")
    return [_prediction(raw, i) for i in range(len(rows))]


def _prediction(raw, i):
    task = raw["task"]
    if task == "regression":
        pred = {"task": task, "value": raw["pred"][i], "unit": "баллы"}
        numbers = [pred["value"]]
    elif task == "classification":
        pred = {"task": task, "predicted_label": raw["pred"][i], "positive_probability": raw["proba"][i], "threshold": raw["best_thr"], "source_class_labels": raw["class_labels"]}
        numbers = [pred["positive_probability"], pred["threshold"]]
    else:
        pairs = [{"label": label, "probability": p} for label, p in zip(raw["class_labels"], raw["proba"][i])]
        pred = {"task": task, "predicted_label": raw["pred"][i], "probabilities": pairs, "top3": sorted(pairs, key=lambda x: x["probability"], reverse=True)[:3]}
        numbers = [p["probability"] for p in pairs]
        if abs(sum(numbers) - 1) > 1e-6:
            raise Problem(503, "invalid_prediction", "Модель вернула некорректное распределение.")
    if not all(math.isfinite(n) and (task == "regression" or 0 <= n <= 1) for n in numbers):
        raise Problem(503, "invalid_prediction", "Модель вернула некорректный ответ.")
    return pred
