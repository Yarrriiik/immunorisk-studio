import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { act, render, screen, fireEvent } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { FeatureEditor, Importer, Modal } from "../src/Forms";
import * as network from "../src/api";
import type { CohortSchema, Input, ImportPreview } from "../src/contracts";

const schema = {
  cohort: "sepsis",
  contract_hash: "a".repeat(64),
  features: Array.from({ length: 30 }, (_, i) => ({
    name: `Показатель ${i}`,
    label: `Показатель ${i}`,
    type: "numeric",
    required: false,
    unit: null,
  })),
} as CohortSchema;
const imported = {
  values: { "Показатель 0": 0 },
  recognized_columns: ["Показатель 0"],
  unrecognized_columns: [],
  record_count: 1,
  selected_row: 0,
  issues: [],
} as ImportPreview;
const setupImport = async () => {
  render(<Importer schema={schema} apply={vi.fn()} />);
  fireEvent.change(screen.getByLabelText("Содержимое"), {
    target: { value: '{"Показатель 0":0}' },
  });
};

describe("Import product safeguards", () => {
  it("a failed replacement file cannot leave the previously uploaded file selected", async () => {
    vi.spyOn(network, "api")
      .mockResolvedValueOnce({
        upload_id: "old-upload",
        sheets: [{ name: "Данные", row_count: 1 }],
      })
      .mockRejectedValueOnce(new Error("Повреждённый файл"));
    render(<Importer schema={schema} apply={vi.fn()} />);
    const control = screen.getByLabelText("Выбрать файл");
    fireEvent.change(control, {
      target: { files: [new File(["valid"], "valid.csv")] },
    });
    await screen.findByRole("combobox", { name: "Лист" });
    fireEvent.change(control, {
      target: { files: [new File(["broken"], "broken.csv")] },
    });
    await screen.findByRole("alert");
    expect(screen.queryByRole("combobox", { name: "Лист" })).toBeNull();
    expect(
      screen
        .getByRole("button", { name: "Проверить выбранную строку" })
        .hasAttribute("disabled"),
    ).toBe(true);
  });
  it("prevents source edits and applying the previous preview during a new request", async () => {
    let resolve!: (value: ImportPreview) => void;
    vi.spyOn(network, "post")
      .mockResolvedValueOnce(imported)
      .mockImplementationOnce(
        () =>
          new Promise((done) => {
            resolve = done as typeof resolve;
          }),
      );
    await setupImport();
    await userEvent.click(
      screen.getByRole("button", { name: "Проверить выбранную строку" }),
    );
    await screen.findByRole("button", {
      name: "Применить 1 полей к черновику",
    });
    await userEvent.click(
      screen.getByRole("button", { name: "Проверить выбранную строку" }),
    );
    expect(
      (screen.getByLabelText("Содержимое") as HTMLTextAreaElement).disabled,
    ).toBe(true);
    expect(
      (screen.getByLabelText("Формат вставки") as HTMLSelectElement).disabled,
    ).toBe(true);
    expect(
      (screen.getByLabelText(/Строка данных/) as HTMLInputElement).disabled,
    ).toBe(true);
    expect(screen.queryByRole("button", { name: /Применить/ })).toBeNull();
    await act(async () => resolve(imported));
    await screen.findByRole("button", { name: /Применить/ });
  });

  it("a failed repeat cannot leave the previous successful preview applicable", async () => {
    vi.spyOn(network, "post")
      .mockResolvedValueOnce(imported)
      .mockRejectedValueOnce(new Error("Сервер недоступен"));
    await setupImport();
    await userEvent.click(
      screen.getByRole("button", { name: "Проверить выбранную строку" }),
    );
    await screen.findByRole("button", { name: /Применить/ });
    await userEvent.click(
      screen.getByRole("button", { name: "Проверить выбранную строку" }),
    );
    expect(await screen.findByRole("alert")).toHaveProperty(
      "textContent",
      "Сервер недоступен",
    );
    expect(screen.queryByRole("button", { name: /Применить/ })).toBeNull();
  });

  it("changing content invalidates an already completed preview", async () => {
    vi.spyOn(network, "post").mockResolvedValue(imported);
    await setupImport();
    await userEvent.click(
      screen.getByRole("button", { name: "Проверить выбранную строку" }),
    );
    await screen.findByRole("button", { name: /Применить/ });
    fireEvent.change(screen.getByLabelText("Содержимое"), {
      target: { value: "malformed" },
    });
    expect(screen.queryByRole("button", { name: /Применить/ })).toBeNull();
  });
});

it("adding an early schema field opens the page containing it, even after 25 active fields", async () => {
  function Editor() {
    const [input, setInput] = useState({
      cohort: "sepsis",
      case_id: "QA",
      contract_hash: schema.contract_hash,
      revision: 0,
      reference: { sofa: null },
      values: Object.fromEntries(
        schema.features.slice(1, 26).map((f) => [f.name, 1]),
      ),
    } as Input);
    return <FeatureEditor schema={schema} input={input} change={setInput} />;
  }
  render(<Editor />);
  await userEvent.type(screen.getByRole("searchbox"), "Показатель 0");
  await userEvent.click(
    screen.getByRole("button", { name: /Показатель 0.*Добавить/ }),
  );
  expect(screen.getByRole("textbox", { name: "Показатель 0" })).toBeTruthy();
  expect(
    screen.getByRole("button", { name: "Следующая страница показателей" }),
  ).toBeTruthy();
});

it("modal has an accessible name and restores the invoking control's focus", async () => {
  const trigger = document.createElement("button");
  trigger.textContent = "Открыть";
  document.body.appendChild(trigger);
  trigger.focus();
  const view = render(
    <Modal title="Импорт данных" close={vi.fn()}>
      Проверка
    </Modal>,
  );
  expect(screen.getByRole("dialog", { name: "Импорт данных" })).toBeTruthy();
  view.unmount();
  expect(document.activeElement).toBe(trigger);
  trigger.remove();
});
