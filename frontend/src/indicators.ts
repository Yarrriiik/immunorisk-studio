// Display and search only. Imports, validation and inference use exact schema keys.
// Sources and limitations: docs/frontend/interface-explanations-plan.md.
const definitions = new Map([
  ["Шкала Глазго", "Оценка уровня сознания"],
  ["АЛТ", "Аланинаминотрансфераза"],
  ["АСТ", "Аспартатаминотрансфераза"],
  ["СОЭ", "Скорость оседания эритроцитов"],
  ["МНО", "Международное нормализованное отношение"],
  ["АЧТВ", "Активированное частичное тромбопластиновое время"],
  ["MCV", "Средний объём эритроцита"],
  ["MCH", "Среднее содержание гемоглобина в эритроците"],
  ["MCHC", "Средняя концентрация гемоглобина в эритроцитах"],
  ["Нейтрофилы пал/яд, %", "Доля палочкоядерных нейтрофилов"],
  ["Нейтрофилы пал/яд, абс", "Абсолютное количество палочкоядерных нейтрофилов"],
  ["Нейтрофилы сегм/яд, %", "Доля сегментоядерных нейтрофилов"],
  ["Нейтрофилы сегм/яд, абс", "Абсолютное количество сегментоядерных нейтрофилов"],
  ["Продолжительность ИВЛ (Ч.)", "Длительность искусственной вентиляции лёгких"],
  ["продолж-ть ИВЛ (Ч.) ЦРБ", "Длительность искусственной вентиляции лёгких в ЦРБ"],
  ["age", "Возраст"],
  ["лет", "Возраст"],
  ["sex", "Пол"],
]);

export function indicatorMeaning(name: string) {
  // Repeated measurements share a description, never an input or a value.
  return definitions.get(name.replace(/[._]\d+$/, "").replace(/^Гемостаз /, ""));
}

function normalize(text: string) {
  return text.toLowerCase().replaceAll("ё", "е");
}

export function indicatorSearch(query: string) {
  const term = normalize(query.trim());
  return (name: string, label = "") =>
    !term || normalize(name).includes(term) || normalize(label).includes(term) ||
    normalize(indicatorMeaning(name) ?? "").includes(term);
}
