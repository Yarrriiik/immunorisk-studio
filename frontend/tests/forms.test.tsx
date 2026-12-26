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
      name: "Применить к черновику (полей: 1)",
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

it("previews the actual numeric input, including a nonzero fraction and zero", async () => {
  vi.spyOn(network, "post").mockResolvedValueOnce({
    ...imported,
    values: { A: 0.0001, B: 8.1789, C: 0 },
  });
  await setupImport();
  await userEvent.click(screen.getByText("Проверить выбранную строку"));
  expect(
    (await screen.findAllByRole("definition")).map((e) => e.textContent),
  ).toEqual(["0,0001", "8,1789", "0"]);
});

it("maps pasted columns, repeats the preview and resets mapping on replacement", async () => {
  const post = vi
    .spyOn(network, "post")
    .mockResolvedValueOnce({ ...imported, unrecognized_columns: ["Лет"] })
    .mockResolvedValue(imported);
  await setupImport();
  const check = screen.getByText("Проверить выбранную строку");
  await userEvent.click(check);
  fireEvent.change(screen.getByLabelText("Точное название признака"), {
    target: { value: "Показатель 1" },
  });
  await userEvent.click(screen.getByText(/Добавить сопоставление/));
  expect(post).toHaveBeenLastCalledWith(
    "/imports/preview",
    expect.objectContaining({ mapping: { Лет: "Показатель 1" } }),
  );
  fireEvent.change(screen.getByLabelText("Содержимое"), {
    target: { value: '{"a":1}' },
  });
  await userEvent.click(check);
  expect(post).toHaveBeenLastCalledWith(
    "/imports/preview",
    expect.objectContaining({ mapping: {} }),
  );
});

it("allows retry after conflicting mappings without retyping the original data", async () => {
  const post = vi
    .spyOn(network, "post")
    .mockResolvedValueOnce({ ...imported, unrecognized_columns: ["Лет"] })
    .mockResolvedValueOnce({
      ...imported,
      issues: [
        { code: "mapping_conflict", severity: "error", message: "Конфликт" },
      ],
    })
    .mockResolvedValueOnce(imported);
  await setupImport();
  await userEvent.click(screen.getByText("Проверить выбранную строку"));
  fireEvent.change(screen.getByLabelText("Точное название признака"), {
    target: { value: "Показатель 0" },
  });
  await userEvent.click(screen.getByText(/Добавить сопоставление/));
  expect(
    (screen.getByText(/Применить к черновику/) as HTMLButtonElement).disabled,
  ).toBe(true);
  await userEvent.click(screen.getByText("Сбросить сопоставления"));
  expect(post).toHaveBeenLastCalledWith(
    "/imports/preview",
    expect.objectContaining({ mapping: {}, content: '{"Показатель 0":0}' }),
  );
});

it("does not silently preview the first row for an invalid row number", async () => {
  await setupImport();
  const field = screen.getByLabelText(/Строка данных/);
  const check = screen.getByText(
    "Проверить выбранную строку",
  ) as HTMLButtonElement;
  for (const value of ["", "0", "-1", "1.5", "1001"]) {
    fireEvent.change(field, { target: { value } });
    expect(check.disabled).toBe(true);
    expect(screen.getByRole("alert").textContent).toContain("номер строки");
  }
  fireEvent.change(field, { target: { value: "2" } });
  expect(check.disabled).toBe(false);
});

const described = {
  ...schema,
  features: [
    { ...schema.features[0], unit: "лет", unit_status: "reviewed", hint: "Возраст · от 0" },
    { ...schema.features[1], unit: "баллы", unit_status: "reviewed", hint: "целое число · от 3 до 15" },
    { ...schema.features[2], unit: "мг", unit_status: "needs_review" },
  ],
} as CohortSchema;

it("connects field rules and actual model scope to each input", async () => {
  const input = {
    values: { "Показатель 0": 0, "Показатель 1": 8, "Показатель 2": "" },
    model_mode: "both", shared_only: true,
  } as Input;
  render(<FeatureEditor schema={described} input={input} change={vi.fn()} experimentFields={["Показатель 0"]} />);
  const note = (i: number) => {
    const field = screen.getByRole("textbox", { name: "Показатель " + i });
    return document.getElementById(field.getAttribute("aria-describedby")!.split(" ")[0])!.textContent;
  };
  expect(note(0)).toMatch(/Обе модели.*лет.*65,5/);
  expect(note(1)).toMatch(/Вне расчёта.*баллы.*целое число.*от 3 до 15/);
  expect(note(2)).toContain("единица не подтверждена");
  expect(note(2)).not.toContain("мг");
  await userEvent.click(screen.getByText("Как вводить значения и пропуски"));
  expect(screen.getByText(/медианой/).textContent).toContain("CatBoost");
});

it("shows only verified import units without rescaling values", async () => {
  vi.spyOn(network, "post").mockResolvedValueOnce({...imported,
    values: {"Показатель 0": 4.03, "Показатель 2": 1}});
  render(<Importer schema={described} apply={vi.fn()} />);
  fireEvent.change(screen.getByLabelText("Содержимое"), {target: {value:'{}'}});
  await userEvent.click(screen.getByText("Проверить выбранную строку"));
  expect(await screen.findByText("Показатель 0 (лет)")).toBeTruthy();
  expect(screen.getByText("4,03")).toBeTruthy();
  expect(screen.queryByText(/мг/)).toBeNull();
});

it("searches descriptions without merging repeated measurements or changing submitted keys", async () => {
  const change = vi.fn();
  const features = ["MCV", "MCV.1", "MCH"].map(name => ({...schema.features[0],name,label:name}));
  const input = {values: {MCV: 0}} as Input;
  render(<FeatureEditor schema={{...schema, features}} input={input} change={change}/>);
  await userEvent.type(screen.getByRole("searchbox"), "средний объем");
  expect(screen.getByRole("textbox", {name: "MCV"})).toBeTruthy();
  expect(screen.queryByText("MCH")).toBeNull();
  await userEvent.click(screen.getByRole("button", {name:/MCV\.1.*Добавить/}));
  expect(change.mock.calls[0][0].values).toEqual({MCV:0, "MCV.1":""});
});
