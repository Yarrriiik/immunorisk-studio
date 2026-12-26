"""Local, pinned Stage 5 bundles. No uploaded files or client-supplied paths."""
from functools import lru_cache
import hashlib
from io import BytesIO
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / ("portable/models" if (ROOT / "portable").is_dir() else "private_data/validation/stage5-final")

# Reviewed hashes bind each executable joblib to its cohort, reference and study.
BUNDLES = {
    "sepsis": (
        "ba013e709b8faa4c61633bbbb97b30009778fe6eb900049c2dde26656f57b904",
        "2bc5cb1184c1d17540a8fdb1c5df79e7b0fb18ee3cf85cfc9ffa7e4bf2a479c2",
        "ExtraTrees", "MAE · 3,76 балла", "MAE · 2,41 балла",
        "Всего 55 размеченных строк. Повторный блок анализов исключён."),
    "peritonitis": (
        "fea38a2298782354a4f26154c1008773089002a528236dc62f9e9f78c7150c8a",
        "7e170632913552c40c1c43fe9fbe3b96cf0872980b2b192f547c08a6946b2b08",
        "Ridge", "MAE · 3,39 балла", "MAE · 2,73 балла",
        "SOFA заполнена у 50 из 696 строк. Коды причины перитонита требуют сверки."),
    "ihd": (
        "427fda67e46d77cb4105dc595ab6a425afe0a6534453d22b823a09d283a931d2",
        "e497e8a86fe02a3683a9aaf3140e7c3ac8541b1a37043b851f90dcd5cc138fd1",
        "Логистическая регрессия", "F1 класса 1 · 0,857", "F1 класса 1 · 0,276",
        "13 положительных примеров из 101. Пороги моделей различаются, результат нестабилен."),
    "il2_postcovid": (
        "2c51a88151fb90bb25b86794e7fb430a6f4bb230571d6b827ce326f524da0650",
        "4a92a5a2ef69814b069bdae55fb841b6c5271de788ff24582adfe10b990a84e7",
        "Логистическая регрессия", "Macro-F1 · 0,300", "Macro-F1 · 0,436",
        "В трёх проверках процедура подбора не распознала ни одного примера класса 3."),
}


@lru_cache(maxsize=4)
def _load_verified(cohort, payload):
    if hashlib.sha256(payload).hexdigest() != BUNDLES[cohort][0]:
        raise ValueError("Unregistered bundle")
    import joblib
    from src.pipeline.selection import Candidate
    model = joblib.load(BytesIO(payload))
    if not isinstance(model, Candidate) or not model.features:
        raise ValueError("Invalid candidate")
    return model


def resolve(cohort, original, schema):
    digest, expected, name, historical, evaluation, note = BUNDLES[cohort]
    info = {"id": digest, "name": name, "historical": historical, "evaluation": evaluation,
            "note": note, "features": [], "unavailable": None}
    if not original or original["id"] != expected:
        info.update(unavailable="Версия исходной модели изменилась. Требуется сверка совместимости.",
                    historical=None)
        return info, None
    try:
        # Read once. Deserialize only the exact bytes that passed verification.
        with (DIRECTORY / f"{cohort}.joblib").open("rb") as stream:
            model = _load_verified(cohort, stream.read(2_000_000))
        if (model.task != original["task"]
                or not set(model.features) <= {f["name"] for f in schema["features"]}):
            raise ValueError("Incompatible contract")
        info["features"] = model.features
        return info, model
    except FileNotFoundError:
        info["unavailable"] = "Экспериментальная модель не установлена на этом компьютере."
    except Exception:
        info["unavailable"] = "Экспериментальная модель не прошла проверку версии."
    return info, None


def category_code(candidate, name, value):
    levels = candidate.categories[name]
    code = str(value)
    if code in levels:
        return code
    # Some source columns encode nominal categories as float strings.
    if code + ".0" in levels:
        return code + ".0"
    return None


def candidate_frame(candidate, values):
    frame = pd.DataFrame([{k: values.get(k) for k in candidate.features}])
    for name in candidate.categories:
        if name in frame and values.get(name) is not None:
            frame[name] = category_code(candidate, name, values[name])
    return frame


def infer(candidate, values):
    scores = candidate.scores(candidate_frame(candidate, values))[0]
    return score_answer(candidate, scores)


def score_answer(candidate, scores):
    task = candidate.task
    if task == "regression":
        return {"task": task, "value": float(scores), "unit": "баллы"}
    labels = candidate.model.classes_.tolist()
    if task == "classification":
        p = float(scores[labels.index(1)])
        return {"task": task, "positive_probability": p, "threshold": candidate.threshold,
                "predicted_label": int(p >= candidate.threshold), "source_class_labels": list(map(int, labels))}
    pairs = [{"label": k, "probability": float(v)} for k, v in zip(labels, scores)]
    ranked = sorted(pairs, key=lambda x: x["probability"], reverse=True)
    return {"task": task, "predicted_label": ranked[0]["label"], "probabilities": pairs, "top3": ranked[:3]}
