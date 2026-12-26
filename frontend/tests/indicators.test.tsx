import { expect, it } from "vitest";
import { indicatorMeaning, indicatorSearch } from "../src/indicators";

it.each([
  ["RDW-CV Коэф.вариации отклонения размера эритр. от сред.зн..1", "коэффициент вариации"],
  ["Стадия СН: I-0, IIA-1", "сердечной недостаточности"],
  ["Hu IL-10.2", "интерлейкин-10"],
  ["лимф..1", "лимфоциты"],
  ["IgM.2", "иммуноглобулин класса M"],
  ["CD27-/CD27+.3", "отношение клеток"],
  ["Tcyt_2.1", "цитотоксические"],
  ["NK CD8+_2 abs", "абсолютное количество"],
  ["NK 56+16- CD8- exp 8_2", "экспрессия"],
  ["NKT_2", "естественные т-киллеры"],
  ["CD3+CD4+abs", "абсолютное количество"],
  ["Neut+Tromb CD62P%_1", "тромбоциты"],
  ["CD16-CD56+", "CD16 и CD56"],
  ["СРБ2", "С-реактивный"],
])("finds %s by its description", (key, term) => {
  expect(indicatorSearch(term)(key)).toBe(true);
});

it("keeps labels, concentrations and units separate", () => {
  expect(indicatorMeaning("NK_2")).toBe("Естественные киллеры");
  expect(indicatorMeaning("NK_2_abs")).toContain("абсолютное");
  expect(indicatorMeaning("Агрегация коллаген (2 мкг/мл)")).toContain("концентрация");
  expect(indicatorMeaning("СРБ2")).not.toContain("мг/л");
  expect(indicatorMeaning("Пусто_2")).toContain("без описания");
  expect(indicatorMeaning("Пусто")).toBeUndefined();
  expect(indicatorMeaning("CD5-/CD27+")).toBeUndefined();
});
