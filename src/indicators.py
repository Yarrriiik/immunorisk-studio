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


@lru_cache(maxsize=4096)
def rule(cohort: str, name: str) -> Rule:
    if cohort not in ALIASES:
        return Rule()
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
    hint = item.hint
    for pair in ALIASES.get(cohort, ()):
        if name in pair:
            other = pair[1 - pair.index(name)]
            hint = " · ".join(filter(None, (hint, f"Дублирует «{other}» в обучающей таблице")))
    return {"unit": item.unit, "unit_status": "reviewed" if item.unit else "needs_review", "hint": hint or None}
