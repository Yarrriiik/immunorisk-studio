"""Единый реестр медицинских когорт и задач обучения."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal


TaskType = Literal["regression", "classification", "multiclass"]
COHORT_SLUG_RE = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class CohortTarget:
    """Декларативный контракт когорты.

    Необучаемые наборы также регистрируются здесь, но имеют ``enabled=False``
    и явную причину отключения. Это не позволяет случайно включить в обучение
    служебную таблицу или набор без согласованной целевой переменной.
    """

    cohort: str
    display_name: str
    task: TaskType | None
    target_col: str | None
    drop_cols: tuple[str, ...] = ()
    drop_name_contains: tuple[str, ...] = ()
    cat_candidates: tuple[str, ...] = ("sex", "Пол", "пол")
    min_rows: int = 30
    min_present_features: int = 1
    enabled: bool = True
    disabled_reason: str | None = None

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not COHORT_SLUG_RE.fullmatch(self.cohort):
            errors.append("cohort должен быть slug в нижнем регистре")
        if not self.display_name.strip():
            errors.append("display_name не задан")
        if self.min_rows < 2:
            errors.append("min_rows должен быть не меньше 2")
        if self.min_present_features < 1:
            errors.append("min_present_features должен быть не меньше 1")
        if self.enabled:
            if self.task not in {"regression", "classification", "multiclass"}:
                errors.append("для активной когорты не задан корректный task")
            if not self.target_col or not self.target_col.strip():
                errors.append("для активной когорты не задан target_col")
            if self.disabled_reason:
                errors.append("активная когорта не должна иметь disabled_reason")
        elif not self.disabled_reason:
            errors.append("для отключенной когорты требуется disabled_reason")
        return errors


COHORTS: dict[str, CohortTarget] = {
    "sepsis": CohortTarget(
        cohort="sepsis",
        display_name="Сепсис",
        task="regression",
        target_col="Шкала SOFA",
        drop_cols=(
            "patient_id", "visit_dt", "Дата анализа", "Дата анализа.1",
            "Диагноз", "Статус", "Шкала SAPSII", "Шкала SAPSII.1",
            # Повторное/дублирующее SOFA-поле не должно попадать во вход
            # модели, которая сама прогнозирует "Шкала SOFA".
            "Шкала SOFA.1",
        ),
    ),
    "peritonitis": CohortTarget(
        cohort="peritonitis",
        display_name="Перитонит",
        task="regression",
        target_col="SOFA",
        drop_cols=("patient_id", "visit_dt", "Дата", "Диагноз", "Исход", "SAPS II"),
    ),
    "ihd": CohortTarget(
        cohort="ihd",
        display_name="Ишемическая болезнь сердца",
        task="classification",
        target_col="2 точка (резистентность 0-нет, 1-да)",
        drop_cols=(
            "patient_id", "visit_dt", "Диагноз", "Терапия (б-блокаторы)",
            "Исходы во время госпитализации", "Исходы отдалённые", "Общие исходы",
            "П/о осложнения в общем", "Периоперационный ИМ", "ОНМК",
            "Кровотечения", "Рестернотомия", "плеврит и плевр пункц",
            "плеврит с плевр пункц", "перикардит",
            "ФВ после операции", "Дней п/о периода",
        ),
        drop_name_contains=("3 точка", "3-точка", "точка 3", "_3", "срб3"),
        # Нормализованный `sex` уже дублирует исходный числовой столбец `пол`.
        # Исключаем дубль для совместимости с проверенной baseline-моделью.
        cat_candidates=("sex",),
        min_rows=50,
    ),
    "il2_postcovid": CohortTarget(
        cohort="il2_postcovid",
        display_name="IL-2 и постковид",
        task="multiclass",
        target_col="Постковид",
        drop_cols=("patient_id", "visit_dt", "Диагноз"),
    ),
    "hepatitis_c": CohortTarget(
        cohort="hepatitis_c",
        display_name="Гепатит C",
        task=None,
        target_col=None,
        enabled=False,
        disabled_reason="Целевая переменная и клиническая постановка задачи не согласованы.",
    ),
    "graves": CohortTarget(
        cohort="graves",
        display_name="Болезнь Грейвса",
        task=None,
        target_col=None,
        enabled=False,
        disabled_reason="Целевая переменная и клиническая постановка задачи не согласованы.",
    ),
    "peritonitis_legend": CohortTarget(
        cohort="peritonitis_legend",
        display_name="Легенда признаков перитонита",
        task=None,
        target_col=None,
        enabled=False,
        disabled_reason="Справочная таблица, не является обучающей когортой.",
    ),
}


def validate_cohort_registry(registry: dict[str, CohortTarget] = COHORTS) -> None:
    """Проверить реестр и завершить запуск с понятной ошибкой конфигурации."""
    problems: list[str] = []
    for key, config in registry.items():
        if key != config.cohort:
            problems.append(f"{key}: ключ не совпадает с cohort={config.cohort!r}")
        problems.extend(f"{key}: {message}" for message in config.validate())
    if problems:
        raise ValueError("Некорректный реестр когорт:\n- " + "\n- ".join(problems))


validate_cohort_registry()
COHORT_TARGETS: dict[str, CohortTarget] = {
    name: config for name, config in COHORTS.items() if config.enabled
}


def get_cohort_config(cohort: str, *, require_enabled: bool = True) -> CohortTarget:
    try:
        config = COHORTS[cohort]
    except KeyError as exc:
        raise KeyError(f"Неизвестная когорта: {cohort}") from exc
    if require_enabled and not config.enabled:
        raise ValueError(f"Когорта {cohort} отключена: {config.disabled_reason}")
    return config
