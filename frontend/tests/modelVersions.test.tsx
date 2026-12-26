import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ExplanationPanel } from "../src/ExplanationPanel";
import { ModelAnswers, ModelChooser, shortAnswer } from "../src/ModelVersions";
import type { Cohort, Input, Snapshot } from "../src/contracts";
import { inputDigest } from "../src/operations";

const input: Input = {
  cohort: "sepsis", values: { "Возраст": 0, "age": 0 },
  case_id: "QA", revision: 1, contract_hash: "a".repeat(64), reference: {},
};
const cohort = {
  display_name: "Сепсис", feature_count: 74,
  versions: { name: "ExtraTrees", features: ["Возраст", "Шкала Глазго"], id: "version" },
} as Cohort;

describe("model management", () => {
  it("preserves input, including zero, when switching modes and adding fields", async () => {
    const change = vi.fn(), user = userEvent.setup();
    const picker = (value: Input) => <ModelChooser input={value} cohort={cohort} change={change} disabled={false} />;
    const { rerender } = render(picker(input));
    await user.click(screen.getByRole("button", { name: "Сравнить обе" }));
    expect(change).toHaveBeenLastCalledWith({ ...input, revision: 2, model_mode: "both" });
    rerender(picker(change.mock.calls[0][0]));
    expect(screen.getByText(/заполнено 1 из 2/)).toBeTruthy();
    await user.click(screen.getByRole("button", { name: /Добавить недостающие/ }));
    expect(change.mock.calls[1][0].values).toEqual({ ...input.values, "Шкала Глазго": "" });
    await user.click(screen.getByRole("button", { name: "Исходная" }));
    expect(change.mock.calls[2][0]).toEqual({ ...input, revision: 3 });
  });

  it("keeps the full profile while limiting the comparison and clears the scope on exit", async () => {
    const change = vi.fn(), user = userEvent.setup();
    const both = { ...input, model_mode: "both" as const };
    const picker = (value: Input) => <ModelChooser input={value} cohort={cohort} change={change} disabled={false} />;
    const { rerender } = render(picker(both));
    await user.click(screen.getByRole("button", { name: "Только общие поля" }));
    const shared = change.mock.calls[0][0];
    expect(shared).toEqual({ ...both, revision: 2, shared_only: true });
    expect(await inputDigest(shared)).not.toBe(await inputDigest(both));
    rerender(picker(shared));
    await user.click(screen.getByRole("button", { name: "Экспериментальная" }));
    expect(change.mock.calls[1][0]).toEqual({ ...input, revision: 3, model_mode: "experimental" });
  });

  it("separates zero, omitted and missing values and handles older snapshots", async () => {
    const snapshot = {
      input: { ...input, model_mode: "both", shared_only: true },
      quality: { filled_feature_names: ["Возраст", "age"] },
      prediction: { task: "regression", value: 6 },
      explanation: { method: "shap", base: 4, score: 6, label: null,
        contributions: { "Возраст": 2, age: -1, "Вес": 1 } },
      experiment: { name: "ExtraTrees", used: ["Возраст"] },
    } as Snapshot;
    render(<ExplanationPanel snapshot={snapshot} />);
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Без данных" }));
    expect(screen.getAllByRole("listitem")).toHaveLength(2);
    expect(screen.getByText("Исключено из сравнения")).toBeTruthy();
    expect(screen.getByText("Пропуск")).toBeTruthy();
    await user.click(screen.getByRole("button", { name: "С данными" }));
    expect(screen.getAllByRole("listitem")).toHaveLength(1);
    expect(screen.getByText("Возраст")).toBeTruthy();
    await user.click(screen.getByRole("button", { name: "ExtraTrees" }));
    expect(screen.getByText(/нет проверенного объяснения/)).toBeTruthy();
  });

  it("offers only the original model when candidates are absent", () => {
    render(<ModelChooser input={input} cohort={{...cohort, versions: null}} change={vi.fn()} disabled={false} />);
    expect(screen.getByRole("button", { name: "Экспериментальная" }).hasAttribute("disabled")).toBe(true);
    expect(screen.getByRole("button", { name: "Исходная" }).hasAttribute("disabled")).toBe(false);
  });

  it("distinguishes operations across versions without changing old hashes", async () => {
    expect(await inputDigest({ ...input, model_mode: "original" })).toBe(await inputDigest(input));
    expect(await inputDigest({ ...input, model_mode: "both" })).not.toBe(await inputDigest(input));
  });

  it("renders a saved difference before rounding independently of the catalog", () => {
    const snapshot = {
      input: { ...input, model_mode: "both" },
      quality: { filled_count: 2, total_count: 74 },
      prediction: { task: "regression", value: 6.3323 },
      experiment: { id: "pinned", name: "ExtraTrees", used: ["Возраст"], total: 20,
                    prediction: { task: "regression", value: 7.9566 } },
    } as Snapshot;
    render(<ModelAnswers snapshot={snapshot} />);
    expect(shortAnswer(snapshot)).toBe("CatBoost · SOFA 6,33 / ExtraTrees · SOFA 7,96");
    expect(screen.getByText("+1,62 балла SOFA")).toBeTruthy();
    expect(screen.getByText("Использовано 1 из 20")).toBeTruthy();
  });
});

it.each([
  ["regression", /MAE показывает/],
  ["classification", /F1 учитывает, сколько/],
  ["multiclass", /Macro-F1 усредняет/],
] as const)("explains metrics for %s on demand", (task, expected) => {
  render(<ModelChooser input={input} cohort={{...cohort, task}} change={vi.fn()} disabled={false} />);
  expect(screen.getByText(expected).closest("details")!.open).toBe(false);
});
