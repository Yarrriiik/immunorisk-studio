import { describe, it, expect } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { StabilityPanel } from "../src/StabilityPanel";
import { Prediction, PairPlot, answerText } from "../src/Prediction";
import { SavedInputs, InputChanges, SnapshotSummary } from "../src/Results";
import { delta, percent, valueText } from "../src/presentation";
import type {
  Binary,
  Regression,
  Snapshot,
  Multiclass,
} from "../src/contracts";

const regression = (value: number): Regression => ({
  task: "regression",
  value,
  unit: "баллы",
});
const binary = (p: number, threshold = 0.5): Binary => ({
  task: "classification",
  positive_probability: p,
  predicted_label: p >= threshold ? 1 : 0,
  threshold,
  source_class_labels: [0, 1],
});
const multi = (
  pairs: Array<[string | number, number]>,
  label: string | number,
): Multiclass => ({
  task: "multiclass",
  predicted_label: label,
  probabilities: pairs.map(([label, probability]) => ({ label, probability })),
  top3: [],
});

describe("readable saved results", () => {
  it("preserves saved input precision while rounding prediction differences separately", () => {
    expect(valueText(1.23456789)).toBe("1,23456789");
    expect(valueText(1e-7)).toBe("1e-7");
    expect(delta(1.23456789)).toBe("+1,23");
  });
  it("keeps the direction of tiny nonzero differences and true zeros", () => {
    expect(delta(0)).toBe("0");
    expect(delta(-0)).toBe("0");
    expect(delta(0.001)).toBe("+0,001");
    expect(delta(-0.001)).toBe("−0,001");
    expect(delta(1.25)).toBe("+1,25");
    expect(delta(-1.25)).toBe("−1,25");
  });
  it("does not round a nonzero probability to zero or a noncertain probability to certainty", () => {
    expect(percent(0)).toBe("0%");
    expect(percent(1)).toBe("100%");
    expect(percent(0.0000001)).toBe("<0,01%");
    expect(percent(0.9999999)).toBe(">99,99%");
    expect(percent(0.125)).toBe("12,5%");
  });
  it("shows both binary probabilities and the decision threshold accessibly", () => {
    render(<Prediction answer={binary(0.3, 0.4)} />);
    expect(
      screen
        .getByRole("meter", { name: "Класс 0 · нет резистентности" })
        .getAttribute("aria-valuenow"),
    ).toBe("70");
    expect(
      screen
        .getByRole("meter", { name: "Класс 1 · есть резистентность" })
        .getAttribute("aria-valuetext"),
    ).toBe("30%");
    expect(screen.getByText(/Порог для класса 1 — 40%/)).toBeTruthy();
  });
  it("preserves the saved decision when the rounded probability looks like the threshold", () => {
    const saved = binary(.199999, .2);
    const {container} = render(<Prediction answer={saved} />);
    expect(container.querySelector(".class-value")!.textContent).toBe("20%");
    expect(container.textContent).toContain("класс 0");
    expect(container.textContent).toContain("до округления");
    expect(answerText(saved)).toContain("класс 0 (нет)");
  });
  it("uses the saved group even for tied probabilities and label zero", () => {
    const saved = multi([[2, .4], [0, .4], [1, .2]], 0);
    render(<Prediction answer={saved} />);
    expect(screen.getByText("Группа 0", {selector: ".class-value"})).toBeTruthy();
    expect(screen.getByText(/этой группы по оценке модели — 40%/)).toBeTruthy();
    expect(answerText(saved)).toBe("Группа 0 · 40%");
  });
  it("shows every supplied multiclass probability, beyond top three", () => {
    render(
      <Prediction
        answer={multi(
          [
            ["A", 0.4],
            ["B", 0.3],
            ["C", 0.2],
            ["D", 0.1],
          ],
          "A",
        )}
      />,
    );
    expect(screen.getAllByRole("meter")).toHaveLength(4);
    expect(
      screen
        .getByRole("meter", { name: "Группа D" })
        .getAttribute("aria-valuetext"),
    ).toBe("10%");
  });
  it("makes equal regression answers explicit while preserving both plotted observations", () => {
    render(<PairPlot before={regression(-2)} after={regression(-2)} />);
    expect(screen.getByText("Ответ модели не изменился.")).toBeTruthy();
    const svg = screen.getByRole("img", {
      name: /Исходный ответ -2, сценарий -2/,
    });
    expect(svg.querySelectorAll("circle")).toHaveLength(2);
    expect(screen.getByText("0", { selector: "strong" })).toBeTruthy();
  });
  it("calculates a signed scenario-minus-baseline difference for negative regression values", () => {
    render(<PairPlot before={regression(-3)} after={regression(-1.5)} />);
    expect(
      screen.getByText("+1,5", { exact: false, selector: "strong" }),
    ).toBeTruthy();
  });
  it("compares binary probabilities in percentage points with each snapshot's threshold", () => {
    render(<PairPlot before={binary(0.2, 0.4)} after={binary(0.6, 0.55)} />);
    expect(
      screen.getByText("+40", { exact: false, selector: "strong" }),
    ).toBeTruthy();
    expect(screen.getByText(/Класс 0 → класс 1/)).toBeTruthy();
    expect(screen.getByText(/В исходном расчёте — 40%, в сценарии — 55%/)).toBeTruthy();
  });
  it("distinguishes a probability shift from a changed decision", () => {
    render(<PairPlot before={binary(.21, .2)} after={binary(.25, .2)} />);
    expect(screen.getByText(/вероятность изменилась, выбор модели остался прежним/)).toBeTruthy();
  });
  it("joins multiclass snapshots by label, not position, and never invents absent probabilities", () => {
    render(
      <PairPlot
        before={multi(
          [
            ["A", 0.8],
            ["B", 0.2],
          ],
          "A",
        )}
        after={multi(
          [
            ["B", 0.5],
            ["A", 0.4],
            ["C", 0.1],
          ],
          "B",
        )}
      />,
    );
    const table = screen.getByRole("table");
    const a = within(table)
      .getByRole("rowheader", { name: "A" })
      .closest("tr")!;
    expect(a.textContent).toContain("80%40%−40 п.п.");
    const c = within(table)
      .getByRole("rowheader", { name: "C" })
      .closest("tr")!;
    expect(c.textContent).toContain("Нет в снимке10%—");
  });
  it("keeps numeric and string class labels distinct in historical snapshots", () => {
    render(
      <PairPlot
        before={multi(
          [
            [1, 0.7],
            ["1", 0.3],
          ],
          1,
        )}
        after={multi(
          [
            ["1", 0.8],
            [1, 0.2],
          ],
          "1",
        )}
      />,
    );
    const rows = within(screen.getByRole("table")).getAllByRole("row").slice(1);
    expect(rows).toHaveLength(2);
    expect(rows[0].textContent).toContain("70%20%−50 п.п.");
    expect(rows[1].textContent).toContain("30%80%+50 п.п.");
  });
  it("does not compare different prediction tasks on a common scale", () => {
    render(<PairPlot before={regression(2)} after={binary(0.5)} />);
    expect(screen.getByRole("status").textContent).toContain("разных типов");
    expect(screen.queryByRole("table")).toBeNull();
  });
  it("filters saved inputs without treating zero as a missing value and searches Cyrillic names", async () => {
    render(
      <SavedInputs
        values={{ Возраст: 0, Давление: 120, Пусто: null, Пробел: " " }}
      />,
    );
    await userEvent.click(screen.getByRole("button", { name: "Со значением" }));
    expect(screen.getByRole("rowheader", { name: "Возраст" })).toBeTruthy();
    expect(screen.queryByRole("rowheader", { name: "Пусто" })).toBeNull();
    await userEvent.type(screen.getByRole("searchbox"), "ВОЗРАСТ");
    expect(screen.getByRole("status").textContent).toContain("Найдено: 1");
    await userEvent.clear(screen.getByRole("searchbox"));
    await userEvent.click(screen.getByRole("button", { name: "Пропуски" }));
    expect(
      screen.getAllByRole("rowheader").map((el) => el.textContent),
    ).toEqual(["Пусто", "Пробел"]);
  });
  it("paginates long saved inputs and resets the page when a filter changes", async () => {
    render(
      <SavedInputs
        values={Object.fromEntries(
          Array.from({ length: 25 }, (_, i) => [`Поле-${i}`, i]),
        )}
      />,
    );
    expect(screen.getAllByRole("rowheader")).toHaveLength(24);
    await userEvent.click(screen.getByRole("button", { name: "Далее" }));
    expect(screen.getAllByRole("rowheader")).toHaveLength(1);
    expect(screen.getByRole("rowheader", { name: "Поле-24" })).toBeTruthy();
    await userEvent.type(screen.getByRole("searchbox"), "Поле-0");
    expect(screen.getByRole("rowheader", { name: "Поле-0" })).toBeTruthy();
    expect(screen.queryByRole("navigation")).toBeNull();
  });
  it("distinguishes absent, missing, categorical and numeric changes", () => {
    render(
      <InputChanges
        before={{ Ноль: 0, Удалён: 1, Категория: "A", Пропуск: 2 }}
        after={{ Ноль: 2, Добавлен: 3, Категория: "B", Пропуск: null }}
        normalized
      />,
    );
    const row = (name: string) =>
      screen.getByRole("rowheader", { name }).closest("tr")!.textContent;
    expect(row("Ноль")).toContain("02+2");
    expect(row("Удалён")).toContain("1Не передано—");
    expect(row("Добавлен")).toContain("Не передано3—");
    expect(row("Пропуск")).toContain("2Пропуск—");
    expect(row("Категория")).toContain("AB—");
  });
  it("uses the server's normalized change list instead of raw decimal-comma edits", () => {
    render(
      <InputChanges
        before={{ Возраст: 2.5 }}
        after={{ Возраст: 2.5 }}
        normalized
        names={[]}
      />,
    );
    expect(screen.getByText("Изменений показателей нет.")).toBeTruthy();
    expect(screen.queryByRole("table")).toBeNull();
  });
  it("lets the user reveal all changes without a huge default table", async () => {
    render(
      <InputChanges
        before={{}}
        after={Object.fromEntries(
          Array.from({ length: 13 }, (_, i) => [`Поле-${i}`, i]),
        )}
        normalized={false}
      />,
    );
    expect(screen.getAllByRole("rowheader")).toHaveLength(12);
    await userEvent.click(
      screen.getByRole("button", { name: "Показать все изменения (13)" }),
    );
    expect(screen.getAllByRole("rowheader")).toHaveLength(13);
  });
  it("preserves a zero observed reference separately from model inputs and exposes warnings", async () => {
    const snapshot = {
      input: { reference: { sofa: 0 } },
      model: { target_col: "SOFA" },
      prediction: regression(2.5),
      quality: {
        filled_count: 1,
        total_count: 74,
        issues: [
          { severity: "warning", field: null, message: "Неполный профиль" },
        ],
      },
    } as Snapshot;
    render(<SnapshotSummary snapshot={snapshot} />);
    expect(screen.getByText(/Наблюдаемая SOFA/).textContent).toContain("0");
    expect(screen.getByText(/Прогноз − наблюдаемая/).textContent).toContain(
      "+2,5",
    );
    expect(
      screen.getByText("Не заполнено в схеме").nextElementSibling?.textContent,
    ).toBe("73");
    await userEvent.click(screen.getByText("Примечания к входным данным · 1"));
    expect(screen.getByText("Неполный профиль")).toBeTruthy();
  });
});

it("explains SOFA in a closed disclosure using the saved version", async () => {
  const snapshot = {
    input: { reference: {} }, model: { target_col: "SOFA", id: "0123456789abcdef" },
    prediction: regression(6.33), quality: { filled_count: 8, total_count: 74 },
  } as Snapshot;
  render(<SnapshotSummary snapshot={snapshot} />);
  const guide = screen.getByText("Как читать баллы SOFA");
  expect(guide.closest("details")!.open).toBe(false);
  await userEvent.click(guide);
  expect(guide.closest("details")!.open).toBe(true);
  expect(screen.getByText(/шести систем органов/)).toBeTruthy();
  expect(screen.getByText(/CatBoost 0123456789ab/)).toBeTruthy();
});

it("uses the saved binary decision at the threshold even below 50%", () => {
  const {rerender, container} = render(<Prediction answer={binary(.2, .2)} />);
  expect(screen.getByText("Модель ожидает резистентность")).toBeTruthy();
  expect(container.querySelector<HTMLElement>(".probability-threshold")?.style.left).toBe("20%");
  rerender(<Prediction answer={binary(.2, .6)} />);
  expect(screen.getByText("Модель не ожидает резистентности")).toBeTruthy();
  expect(screen.getByText(/Порог для класса 1 — 60%/)).toBeTruthy();
});

it("finds abbreviated fields by their full meaning in saved data", async () => {
  render(<SavedInputs values={{"СОЭ": 1, "СОЭ.2": 2, "СОЭ неизвестное": 3}}/>);
  await userEvent.type(screen.getByRole("searchbox"), "скорость оседания");
  expect(screen.getAllByRole("rowheader")).toHaveLength(2);
  expect(screen.getAllByText("Скорость оседания эритроцитов")).toHaveLength(2);
});

describe("stability of the saved prediction", () => {
  const ready = {
    source: "original" as const, status: "ready" as const,
    omissions: 4, variations: 2, flips: 1, max_shift: .02,
    examples: [{ fields: ["СОЭ"], value: null, shift: .02, flipped: true, prediction: binary(.19, .2) }],
  };
  const snapshot = {
    input: { values: { "СОЭ": 0 } }, quality: { units: {} },
    prediction: binary(.21, .2), stability: [ready],
  } as unknown as Snapshot;

  it("shows a switch before opening and the model threshold and numbers inside", async () => {
    render(<StabilityPanel snapshot={snapshot} />);
    const summary = screen.getByText("Устойчивость прогноза").closest("summary")!;
    expect(summary.textContent).toContain("Проверок со сменой класса — 1 из 6");
    expect(summary.textContent).toContain("2 п. п.");
    expect(summary.closest("details")!.open).toBe(false);
    await userEvent.click(summary);
    expect(screen.getByText(/Порог — 20%/)).toBeTruthy();
    expect(screen.getByText(/21% → 19%/)).toBeTruthy();
    expect(screen.getByText("Класс 1 → 0")).toBeTruthy();
  });

  it("compares the shared input prediction, not the larger original profile", () => {
    const both = {...snapshot, input: {...snapshot.input, model_mode: "both"},
      other_scope: binary(.1, .2), experiment: {name: "Logit", prediction: binary(.3, .6)}} as Snapshot;
    const {rerender} = render(<StabilityPanel snapshot={both} />);
    expect(screen.getByText(/обе модели выбрали класс 0/)).toBeTruthy();
    rerender(<StabilityPanel snapshot={{...both, input: {...both.input, shared_only: true}}} />);
    expect(screen.getByText(/классы различаются/)).toBeTruthy();
  });

  it("keeps the original multiclass probability when the winner changes", () => {
    const before = multi([["B", .4], ["A", .6]], "A");
    const after = multi([["A", .35], ["B", .65]], "B");
    render(<StabilityPanel snapshot={{...snapshot, prediction: before,
      stability: [{...ready, max_shift:.25, examples: [{...ready.examples[0], prediction: after, shift:.25}]}]}} />);
    expect(screen.getByText(/60% → 35%/)).toBeTruthy();
    expect(screen.getByText("Группа A → B")).toBeTruthy();
  });

  it("names the tracked group of each model in a paired stability summary", () => {
    const groups = [["ПостКовид_0", .3], ["ПостКовид_2", .7]] as Array<[string, number]>;
    const first = multi(groups, "ПостКовид_2");
    const second = multi([["ПостКовид_0", .8], ["ПостКовид_2", .2]], "ПостКовид_0");
    const check = {...ready, examples: [], flips: 0};
    const paired = {...snapshot, input: {...snapshot.input, model_mode: "both", shared_only: true},
      prediction: first, experiment: {name: "Logit", prediction: second},
      stability: [check, {...check, source: "experimental"}]} as Snapshot;
    const {container} = render(<StabilityPanel snapshot={paired} />);
    const rows = container.querySelectorAll(".stability-summary");
    expect(rows[0].textContent).toContain("вероятности группы 2");
    expect(rows[1].textContent).toContain("вероятности группы 0");
    expect(container.textContent).not.toContain("ПостКовид_");
  });

  it("distinguishes no data, a failed check, a flat result, and a legacy record", () => {
    const {rerender, container} = render(<StabilityPanel snapshot={{...snapshot, stability: undefined}} />);
    expect(container.textContent).toBe("");
    for (const status of ["insufficient", "unavailable"] as const) {
      rerender(<StabilityPanel snapshot={{...snapshot, stability:[{...ready, status, max_shift:null}]}} />);
      expect(container.textContent).not.toContain("Класс сохранился");
    }
    rerender(<StabilityPanel snapshot={{...snapshot, stability:[{...ready, flips:0, examples:[], max_shift:0}]}} />);
    expect(screen.getByText(/Оценка не изменилась/)).toBeTruthy();
  });
});
