export const number = (value: number) =>
  new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 2 }).format(value);
export function magnitude(value: number) {
  return value !== 0 && Math.abs(value) < 0.005
    ? new Intl.NumberFormat("ru-RU", { maximumSignificantDigits: 3 }).format(value)
    : number(value);
}
export function delta(value: number) {
  if (value === 0) return "0";
  return `${value > 0 ? "+" : "−"}${magnitude(Math.abs(value))}`;
}
export function percent(probability: number) {
  if (probability > 0 && number(probability * 100) === "0") return "<0,01%";
  if (probability < 1 && number(probability * 100) === "100") return ">99,99%";
  return `${number(probability * 100)}%`;
}
export function valueText(
  value: string | number | null | undefined,
  present = true,
) {
  if (!present) return "Не передано";
  if (value == null || String(value).trim() === "") return "Пропуск";
  // Inputs retain their saved precision; rounding belongs to prediction readouts.
  return typeof value === "number" ? String(value).replace(".", ",") : value;
}

/** Human-facing labels for the four supported cohort contracts. */
export function groupCode(label: string | number) {
  // Keep the original label in saved data, selectors and comparisons.
  return String(label).replace(/^ПостКовид_(\d+)$/i, "$1");
}

export const resultTitles = {
  regression: "Прогноз по шкале SOFA",
  classification: "Резистентность при втором измерении",
  multiclass: "Группа в исследовании IL-2",
};

export const targets = {
  regression: "Балл по шкале SOFA",
  classification: "Резистентность во второй точке измерения",
  multiclass: "Группа в исследовании IL-2",
};

export const taskHelp = {
  regression: "Шкала SOFA отражает нарушения работы шести систем органов. Модель прогнозирует сумму баллов, поэтому ответ может быть дробным.",
  classification: "Модель оценивает вероятность резистентности. Класс 1 означает «да», класс 0 — «нет». У каждой версии свой порог выбора класса 1.",
  multiclass: "Модель выбирает группу с наибольшей вероятностью. Номера групп взяты из исходной таблицы. Их медицинская расшифровка не подтверждена.",
};

export const metricHelp = {
  regression: "MAE показывает, на сколько баллов SOFA в среднем прогноз отклонялся от наблюдаемого значения в любую сторону. Чем меньше, тем лучше.",
  classification: "F1 учитывает, сколько случаев класса 1 модель нашла и как часто была права при выборе этого класса. Значения от 0 до 1, лучше ближе к 1.",
  multiclass: "Macro-F1 усредняет F1 по всем группам с одинаковым весом. F1 учитывает и пропущенные случаи, и ошибочные отнесения к группе. Чем ближе к 1, тем лучше.",
};
