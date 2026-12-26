"""Input semantics shared by public schemas, synthetic examples and inference."""
from dataclasses import dataclass
from functools import lru_cache

ALIASES = {
    "sepsis": (("Возраст", "age"), ("Пол", "sex")),
    "ihd": (("возраст", "age"),),
    "peritonitis": (("Пол", "sex"),),
    "il2_postcovid": (("пол", "sex"),),
}
AGE = {"Возраст", "возраст", "Возраст.1", "age", "лет"}
GLASGOW = {"Шкала Глазго", "Шкала Глазго.1"}
COUNTS = {
    "Количество санаций на момент исследования", "Количество операций", "Количество пораженных КА",
    "АКШ кол-во шунтов,общее", "кол-во вен шунт (в)", "кол-во артер шунт (а)", "кол-во мамм (м)",
}
# Encoding in the training table only. No assumption about which code means "yes".
IHD_FLAGS = {
    "На работающем сердце", "Курение", "Артериальная гипертония", "СД", "Наличие ожирения",
    "I степень ожирения", "II степень ожирения", "III степень ожирения", "Возраст старше 75 лет",
    "Мультифокальный атеросклероз", "Значимые стеноз БЦА", "Значимые стенозы магистральных артерий НК",
    "ОНМК в анамнезе", "ПИКС", "Наличие стенокардии", "II фк", "III фк", "IV фк", "Наличие СН",
    "II фк.1", "III фк.1", "Стадия СН: I-0, IIA-1", "Ант Ca", "иАПФ", "сартаны", "ИПП", "Кетонал",
    "Кетопрофен", "Диклофенак", "Нимесулид", "Трамадол", "анальгин", "инсулин", "сахаросниж",
    "кордарон", "аспирин", "клопидогрел", "ДДАТ (АСК+клопидогрел)", "НОАК", "варфарин",
}
CODES = {"Причина перитонита", "Возбудитель", "Степень тяжести", "ИД течение", "ИД этиология", "Пол.1"}
UNITS = {
    "P= мс": "мс", "Интервал PQ мс.": "мс", "QRS мс.": "мс", "Интервал QT мс.": "мс",
    "Время ИК, мин": "мин", "ЧСС уд./мин": "уд./мин", "дней отмены аспирина": "дни",
    "СРБ1, мг/л": "мг/л", "Индекс пачка/лет": "пачка-лет",
}


SEX_LEVELS = {
    "sepsis": ("мужской", "женский"),
    "ihd": ("Мужской", "Женский"),
    "peritonitis": ("1.0", "2.0"),
    "il2_postcovid": ("1.0", "2.0"),
}


def category_text(cohort, name, text):
    """Match the exact categorical tokens used in training. Never translate codes."""
    if name not in {"Пол", "пол", "sex"} or cohort not in SEX_LEVELS:
        return text
    for level in SEX_LEVELS[cohort]:
        if text.casefold() == level.casefold():
            return level
        if level.endswith(".0") and text in (level[:-2], level.replace(".", ",")):
            return level
    return text


@dataclass(frozen=True)
class Rule:
    unit: str | None = None
    minimum: int | None = None
    maximum: int | None = None
    integer: bool = False
    note: str = ""

    @property
    def hint(self):
        parts = [self.note] if self.note else []
        if self.integer:
            parts.append("целое число")
        if self.minimum is not None:
            parts.append(f"от {self.minimum}" + (f" до {self.maximum}" if self.maximum is not None else ""))
        return " · ".join(parts)

    def error(self, value):
        if abs(value) > 3.4028234663852886e38:
            return "Число выходит за диапазон модели."
        if ((self.minimum is not None and value < self.minimum)
                or (self.maximum is not None and value > self.maximum)
                or (self.integer and value % 1 != 0)):
            return f"Проверьте значение ({self.hint})."
        return None


# Exact keys only. Repeated columns can have different scales. Evidence and
# limitations for each block are in docs/indicator-review.md.
PERCENT_SCALES = {
    "sepsis": {
        "HCT Гематокрит": "Масштаб сверен по эритроцитарным индексам",
        "HCT Гематокрит.1": "Масштаб сверен по эритроцитарным индексам",
    },
    "ihd": dict.fromkeys(("гематокрит", "гематокрит.1", "гематокрит.2"),
                         "Масштаб сверен по эритроцитарным индексам"),
    "peritonitis": {
        "CD3+": "По формуле первого блока таблицы",
        "CD3+CD4+": "В исходной таблице встречаются две базы расчёта. Сверьте с бланком",
        "CD3+CD4+.1": "Доля от числа лимфоцитов",
        **dict.fromkeys(("Neutrophil_CD62L+", "Neutrophil_CD62L+.1", "Neutrophil_CD62L+.2",
                         "Neutrophil_CD23+", "Neutrophil_CD23+.1"), "Доля от числа нейтрофилов"),
    },
    "il2_postcovid": {
        name + suffix: "Доля от числа " + ("лейкоцитов" if name == "Гранулоциты" else "лимфоцитов")
        for suffix in ("", "_2") for name in ("Гранулоциты", "NK", "NK CD57+", "NK CD8+")
    },
}
RATIOS = {
    "sepsis": {"МНО", "МНО.1"},
    "ihd": {"Гемостаз МНО"},
    "peritonitis": {base + suffix for base in ("CD27-/CD27+", "CD5-/CD5+")
                    for suffix in ("", ".1", ".2", ".3")},
}
FIELD_NOTES = {
    "peritonitis": {
        "Возбудитель": "По легенде 0 — исследование не проводилось. Остальные коды сверяйте с записью",
        "ИД течение": "По легенде 1 — транзиторное, 2 — стойкое",
        "ИД этиология": "По легенде 1 — врождённая, 2 — индуцированная, 3 — спонтанная",
        "Причина перитонита": "В таблице есть коды за пределами легенды",
        "Степень тяжести": "Код 0 в легенде не описан",
        "Сопутствующая патология": "Коды в легенде и таблице расходятся. Сверьте с исходной записью",
        "Продолжительность заболевания до госпитализации": "В таблице встречаются значения вне шкалы легенды",
        "Продолжительность лечения в ЦРБ": "В таблице встречаются значения вне шкалы легенды",
        "SIRS": "Значение 0 в легенде не описано",
        "MIP": "В таблице есть значения вне трёх степеней легенды",
        "Количество операций": "В таблице указано количество. Не заменяйте его номером группы из легенды",
    },
    "ihd": {"Стадия СН: I-0, IIA-1": "0 — стадия I, 1 — стадия IIA"},
    "sepsis": {"Пол.1": "Встречается расхождение с полем «Пол». Сверьте код с исходной записью"},
}


@lru_cache(maxsize=4096)
def rule(cohort: str, name: str) -> Rule:
    if cohort not in ALIASES:
        return Rule()
    if name in PERCENT_SCALES[cohort]:
        return Rule("%", 0, 100, note=PERCENT_SCALES[cohort][name])
    if name in RATIOS.get(cohort, ()):
        return Rule("безразм.", note="Введите отношение без пересчёта в проценты")
    if name in AGE:
        return Rule("лет", 0, note="Возраст")
    if name in GLASGOW:
        return Rule("баллы", 3, 15, True)
    if name in COUNTS:
        return Rule("шт.", 0, integer=True)
    if (cohort == "ihd" and name in IHD_FLAGS) or name == "Сопутствующая патология":
        return Rule(None, 0, 1, True, "Двоичный код")
    if name in CODES:
        return Rule(integer=True, note="Код из исходной таблицы")
    if name in UNITS:
        return Rule(UNITS[name], 0)
    if cohort == "peritonitis" and name.lower().startswith("продол"):
        unit = "сут." if "(сут.)" in name else "ч" if "(Ч.)" in name else None
        return Rule(unit, 0)
    if (name in {"Рост", "Вес", "Время ОА", "гемоглобин", "гематокрит", "тромбоциты",
                 "ОАК лейкоциты", "ОАК эритроциты", "Общие лейкоциты", "Лейкоциты"}
            or name.startswith(("HGB ", "HCT ", "MCV ", "MCH ", "MCHC ", "WBC ", "PLT "))):
        return Rule(minimum=0)
    if "%" in name:
        return Rule("%", 0, 100, note="В процентах")
    return Rule()


def describe(cohort, name):
    item = rule(cohort, name)
    note = FIELD_NOTES.get(cohort, {}).get(name)
    if name in {"sex", "Пол", "пол"}:
        note = {
            "peritonitis": "По легенде и таблице обучения 1.0 — мужской, 2.0 — женский",
            "il2_postcovid": "В таблице обучения есть 1.0 и 2.0. Смысл кодов требует сверки",
            "ihd": "Как в таблице обучения — Мужской или Женский",
            "sepsis": "Как в таблице обучения — мужской или женский",
        }.get(cohort)
    if cohort in {"sepsis", "ihd"} and name.startswith("MCHC"):
        note = "В таблицах встречаются разные масштабы MCHC. Сверьте единицу с бланком"
    hint = " · ".join(filter(None, (item.hint, note)))
    for pair in ALIASES.get(cohort, ()):
        if name in pair:
            other = pair[1 - pair.index(name)]
            hint = " · ".join(filter(None, (hint, f"Дублирует «{other}» в обучающей таблице")))
    return {"unit": item.unit, "unit_status": "reviewed" if item.unit else "needs_review", "hint": hint or None}
