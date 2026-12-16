import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SchemaMigration, OperationRecovery } from "../src/Resilience";
import { FeatureEditor } from "../src/Forms";
import {
  inputDigest,
  pendingOperations,
  rememberOperation,
  type PendingOperation,
} from "../src/operations";
import * as network from "../src/api";
import type { CohortSchema, Input } from "../src/contracts";

const schema = {
  cohort: "sepsis",
  contract_hash: "a".repeat(64),
  features: [
    { name: "Возраст", label: "Возраст", type: "numeric" },
    { name: "Глазго", label: "Глазго", type: "numeric" },
    { name: "Ошибка QA", label: "Ошибка QA", type: "numeric" },
  ],
} as CohortSchema;
const source: Input = {
  cohort: "sepsis",
  case_id: "QA",
  contract_hash: "b".repeat(64),
  revision: 0,
  values: { Возраст: 0, "Старый показатель": 12 },
  reference: { sofa: 0 },
};
const entry: PendingOperation = {
  key: "11111111-1111-4111-8111-111111111111",
  owner: "qa",
  kind: "analysis",
  cohort: "sepsis",
  inputHash: "a".repeat(64),
  createdAt: "2026-10-04T00:00:00Z",
};

describe("Explicit draft migration", () => {
  it("requires confirmation, sends exact original and keeps mapped zero", async () => {
    const save = vi
      .spyOn(network, "post")
      .mockResolvedValue({ input: source, version: 8 });
    const applied = vi.fn();
    render(
      <SchemaMigration
        schema={schema}
        source={source}
        version={7}
        applied={applied}
      />,
    );
    const submit = screen.getByRole("button", {
      name: "Сохранить оригинал и перенести профиль",
    });
    expect(submit.hasAttribute("disabled")).toBe(true);
    await userEvent.selectOptions(screen.getByRole("combobox"), "Глазго");
    await userEvent.click(screen.getByRole("checkbox"));
    await userEvent.click(submit);
    expect(save).toHaveBeenCalledWith("/drafts/sepsis/migrate", {
      source,
      expected_version: 7,
      input: {
        ...source,
        contract_hash: schema.contract_hash,
        revision: 1,
        values: { Возраст: 0, Глазго: 12 },
      },
    });
    expect(applied).toHaveBeenCalledOnce();
    expect(source.values).toEqual({ Возраст: 0, "Старый показатель": 12 });
  });
  it("blocks mapping collisions and resets confirmation on mapping edits", async () => {
    render(
      <SchemaMigration
        schema={schema}
        source={source}
        version={7}
        applied={vi.fn()}
      />,
    );
    await userEvent.click(screen.getByRole("checkbox"));
    await userEvent.selectOptions(screen.getByRole("combobox"), "Возраст");
    expect(screen.getByRole("alert").textContent).toContain(
      "Два исходных поля",
    );
    expect((screen.getByRole("checkbox") as HTMLInputElement).checked).toBe(
      false,
    );
    await userEvent.click(screen.getByRole("checkbox"));
    expect(
      screen
        .getByRole("button", { name: "Сохранить оригинал и перенести профиль" })
        .hasAttribute("disabled"),
    ).toBe(true);
  });
  it("preserves source and stays open if another tab causes 409", async () => {
    vi.spyOn(network, "post").mockRejectedValue(
      new network.ApiError(409, {
        code: "draft_conflict",
        message: "Другая вкладка",
        issues: [],
        request_id: "qa",
      }),
    );
    const applied = vi.fn();
    render(
      <SchemaMigration
        schema={schema}
        source={source}
        version={7}
        applied={applied}
      />,
    );
    await userEvent.click(screen.getByRole("checkbox"));
    await userEvent.click(
      screen.getByRole("button", {
        name: "Сохранить оригинал и перенести профиль",
      }),
    );
    expect((await screen.findByRole("alert")).textContent).toBe(
      "Другая вкладка",
    );
    expect(applied).not.toHaveBeenCalled();
  });
});

describe("Persisted operation metadata", () => {
  it("digest is stable across ordering/default reference and retains zero distinction", async () => {
    const hash = await inputDigest(source);
    expect(
      await inputDigest({
        ...source,
        values: { "Старый показатель": 12, Возраст: 0 },
      }),
    ).toBe(hash);
    expect(
      await inputDigest({
        ...source,
        values: { ...source.values, Возраст: null },
      }),
    ).not.toBe(hash);
    expect(await inputDigest({ ...source, reference: {} })).toBe(
      await inputDigest({ ...source, reference: { sofa: null } }),
    );
  });
  it("persists no patient inputs and shows only current account entries", () => {
    rememberOperation(entry);
    expect(pendingOperations("qa")).toEqual([entry]);
    expect(pendingOperations("other")).toEqual([]);
    const serialized = localStorage.getItem(
      "immunorisk-operation:v1:" + entry.key,
    )!;
    expect(serialized).not.toContain("Возраст");
    expect(serialized).not.toContain("case_id");
    localStorage.setItem("immunorisk-operation:v1:bad", "{broken");
    expect(pendingOperations("qa")).toEqual([entry]);
  });
  it("retries only server snapshot persistence without resubmitting analysis", async () => {
    vi.spyOn(network, "api").mockResolvedValue({
      status: "pending_retry",
      calculation: {
        persistence: "pending_retry",
        calculation_id: "a".repeat(32),
        snapshot: {
          prediction: { task: "regression", value: 2, unit: "баллы" },
        },
      },
    });
    const save = vi.spyOn(network, "post").mockResolvedValue({
      status: "saved",
      calculation: { persistence: "saved", analysis: { id: "a".repeat(32) } },
    });
    const repeat = vi.fn(),
      resolved = vi.fn();
    render(
      <OperationRecovery
        entry={entry}
        cohorts={[]}
        repeat={repeat}
        resolved={resolved}
        forget={vi.fn()}
      />,
    );
    await userEvent.click(
      screen.getByRole("button", { name: "Проверить результат" }),
    );
    await userEvent.click(
      await screen.findByRole("button", { name: "Повторить сохранение" }),
    );
    expect(save).toHaveBeenCalledWith(
      `/operations/${entry.key}/retry?kind=analysis`,
      {},
    );
    expect(repeat).not.toHaveBeenCalled();
    expect(resolved).toHaveBeenCalledOnce();
  });
  it("requires explicit history acknowledgement before forgetting unknown response", async () => {
    const forget = vi.fn();
    render(
      <OperationRecovery
        entry={entry}
        cohorts={[]}
        repeat={vi.fn()}
        resolved={vi.fn()}
        forget={forget}
      />,
    );
    await userEvent.click(
      screen.getByRole("button", { name: "Завершить попытку…" }),
    );
    const submit = screen.getByRole("button", {
      name: "Завершить попытку",
      exact: true,
    });
    expect(submit.hasAttribute("disabled")).toBe(true);
    await userEvent.click(screen.getByRole("checkbox"));
    await userEvent.click(submit);
    expect(forget).toHaveBeenCalledOnce();
  });
});

describe("Doctor form navigation", () => {
  it("does not count obsolete fields as active or produce negative empty counts", () => {
    render(
      <FeatureEditor
        schema={schema}
        input={source}
        change={vi.fn()}
        disabled
      />,
    );
    expect(screen.getByRole("button", { name: "Все поля 1" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Заполненные 1" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Пустые 0" })).toBeTruthy();
  });
  const editor = () => {
    function Editor() {
      const [input, setInput] = useState({
        ...source,
        values: { Возраст: 0, Глазго: "", "Ошибка QA": "bad" },
      });
      return (
        <FeatureEditor
          schema={schema}
          input={input}
          change={setInput}
          issues={[
            {
              field: "Ошибка QA",
              severity: "error",
              code: "invalid",
              message: "Введите число",
            },
          ]}
        />
      );
    }
    render(<Editor />);
  };
  it("finds already added fields, including on later pages", async () => {
    editor();
    await userEvent.type(screen.getByRole("searchbox"), "возраст");
    expect(
      screen.getByRole("textbox", { name: "Возраст", exact: true }),
    ).toBeTruthy();
    expect(
      screen.queryByRole("textbox", { name: "Глазго", exact: true }),
    ).toBeNull();
  });
  it("zero is filled and typing into an empty-filter field is not interrupted", async () => {
    editor();
    await userEvent.click(screen.getByRole("button", { name: /^Заполненные/ }));
    expect(
      screen.getByRole("textbox", { name: "Возраст", exact: true }),
    ).toBeTruthy();
    expect(
      screen.queryByRole("textbox", { name: "Глазго", exact: true }),
    ).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: /^Пустые/ }));
    const field = screen.getByRole("textbox", { name: "Глазго", exact: true });
    await userEvent.type(field, "12");
    expect(field).toHaveProperty("value", "12");
    fireEvent.blur(field);
    expect(
      screen.queryByRole("textbox", { name: "Глазго", exact: true }),
    ).toBeNull();
  });
  it("error filter reveals the offending field", async () => {
    editor();
    await userEvent.click(screen.getByRole("button", { name: /^С ошибками/ }));
    expect(
      screen
        .getByRole("textbox", { name: "Ошибка QA", exact: true })
        .getAttribute("aria-invalid"),
    ).toBe("true");
    expect(
      screen.queryByRole("textbox", { name: "Возраст", exact: true }),
    ).toBeNull();
  });
});
