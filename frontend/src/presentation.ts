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
