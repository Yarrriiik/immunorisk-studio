import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ModelAnswers, ModelChooser } from "../src/ModelVersions";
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
    expect(screen.getByText("+1,62 балла SOFA")).toBeTruthy();
    expect(screen.getByText("Использовано 1 из 20")).toBeTruthy();
  });
});
