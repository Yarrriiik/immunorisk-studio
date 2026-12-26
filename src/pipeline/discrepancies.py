"""Source-specific checks. Never infer a missing measurement or a clinical norm."""

import numpy as np


def scale_conflict(values):
    """IHD: two independent identities support the other MCHC scale.

    Tolerance and scale apply only to the reviewed export. A match flags a
    cell for review, it is not permission to multiply a user's input by ten.
    """
    mchc, mch, mcv, hb, hct = (values.get(k) for k in
                                ("MCHC", "MCH", "MCV", "гемоглобин", "гематокрит"))
    if any(v is None or not np.isfinite(v) or v <= 0 for v in (mchc, mch, mcv, hb, hct)):
        return False
    return (abs(10 * mchc - 1000 * mch / mcv) <= 5
            and abs(10 * mchc - 100 * hb / hct) <= 5
            and abs(mchc - 100 * hb / hct) > 5)


def conflicting_mchc(frame):
    fields = ["MCHC", "MCH", "MCV", "гемоглобин", "гематокрит"]
    return frame.reindex(columns=fields).astype(float).apply(scale_conflict, axis=1)


def source_advice(cohort, values):
    """Only raise source-specific cautions. Do not repair patient inputs."""
    if cohort == "ihd":
        if scale_conflict(values):
            yield "MCHC", ("Две проверки по соседним полям указывают на расхождение в 10 раз. "
                           "Сверьте единицы с бланком. Значение оставлено как введено.")
        elif 10 <= values.get("MCHC", 0) < 100:
            yield "MCHC", ("В таблице ИБС большинство значений MCHC записано в другом масштабе. "
                           "Сверьте единицу с бланком. Автопересчёта нет.")
    elif cohort == "sepsis":
        for name, value in values.items():
            if name.startswith("MCHC ") and value >= 100:
                yield name, "В таблице сепсиса другой масштаб MCHC. Сверьте единицу с бланком."
    elif cohort == "peritonitis":
        if "Причина перитонита" in values and not 0 <= values["Причина перитонита"] <= 5:
            yield "Причина перитонита", ("Такого кода нет в легенде. Уточните его по исходной записи. "
                                        "Прогноз особенно чувствителен к этому полю.")
        if "Сопутствующая патология" in values:
            yield "Сопутствующая патология", "Коды в легенде и таблице различаются. Сверьте с исходной записью."
        if "Продолжительность заболевания до госпитализации" in values:
            yield "Продолжительность заболевания до госпитализации", (
                "Коды и единица времени не согласованы. Используйте значение из исходной таблицы.")
        if "CD3+CD4+" in values:
            yield "CD3+CD4+", "Встречаются доли от всех лимфоцитов и от клеток CD3+. Уточните основание расчёта."
