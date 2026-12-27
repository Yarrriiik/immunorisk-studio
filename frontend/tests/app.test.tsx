import { describe, it, expect, vi, afterEach } from "vitest";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import * as network from "../src/api";
import { App } from "../src/main";
import type { Analysis, CohortSchema, Input, Draft } from "../src/contracts";
import {
  inputDigest,
  pendingOperations,
  rememberOperation,
} from "../src/operations";

vi.mock("../src/Scene", () => ({
  Scene: () => null,
  Dock: () => null,
  Mark: () => null,
}));

const input = {
  cohort: "sepsis",
  case_id: "QA-copy",
  contract_hash: "a".repeat(64),
  revision: 0,
  reference: { sofa: 0 },
  values: { Возраст: 0 },
} as Input;
const schema = {
  cohort: "sepsis",
  contract_hash: input.contract_hash,
  feature_count: 1,
  min_present_features: 1,
  features: [
    {
      name: "Возраст",
      label: "Возраст",
      type: "numeric",
      unit: null,
      required: false,
    },
  ],
} as unknown as CohortSchema;
const record = {
  id: "a".repeat(32),
  kind: "baseline",
  parent_id: null,
  snapshot: {
    input,
    model: {
      id: "model",
      contract_hash: input.contract_hash,
      task: "regression",
      target_col: "SOFA",
    },
    prediction: { task: "regression", value: 2.5, unit: "баллы" },
    quality: { filled_count: 1, total_count: 1 },
    created_at: "2026-10-03T00:00:00+00:00",
  },
} as Analysis;

function wire() {
  vi.spyOn(network, "post").mockImplementation((path, data, key) =>
    network.api(path, {
      method: "POST",
      body: data === undefined ? undefined : JSON.stringify(data),
      headers: key ? { "Idempotency-Key": key } : undefined,
    }),
  );
  vi.stubGlobal("matchMedia", () => ({
    matches: false,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));
  vi.spyOn(window, "scrollTo").mockImplementation(() => {});
  HTMLElement.prototype.animate = vi.fn(() => ({
    cancel: vi.fn(),
  })) as unknown as typeof HTMLElement.prototype.animate;
  return vi.spyOn(network, "api").mockImplementation(async (path, options) => {
    if (path === "/cohorts")
      return [
        {
          cohort: "sepsis",
          display_name: "Сепсис",
          available: true,
          feature_count: 1,
          task: "regression",
        },
      ];
    if (path === "/auth/session")
      return {
        user: { username: "qa", display_name: "QA", specialization: null },
        csrf_token: "qa",
      };
    if (path === "/cohorts/sepsis/schema") return schema;
    if (path.startsWith("/examples"))
      return [
        { id: "synthetic", title: "Синтетический", synthetic: true, input },
      ];
    if (path === "/analyses/" + record.id) return record;
    if (path === "/cases" && options?.method === "POST") {
      const data = JSON.parse(options.body as string);
      return {
        id: data.id,
        input: data.input,
        version: data.expected_version + 1,
        updated_at: record.snapshot.created_at,
      };
    }
    if (path === "/drafts/sepsis") {
      if (options?.method === "PUT") {
        const data = JSON.parse(options.body as string);
        return {
          input: data.input,
          version: data.expected_version + 1,
          updated_at: record.snapshot.created_at,
        };
      }
      return { input, version: 7, updated_at: record.snapshot.created_at };
    }
    throw new Error("Unexpected QA request " + path);
  });
}

afterEach(() => {
  // Unmount while pending route effects can still use the browser stubs.
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  location.hash = "/";
});

function caseWire() {
  const mock = wire(),
    original = mock.getMockImplementation()!;
  let active: Draft = {
    id: "b".repeat(32),
    input: structuredClone(input),
    version: 7,
    updated_at: record.snapshot.created_at,
  };
  const saved = new Map([[active.id!, structuredClone(active)]]);
  mock.mockImplementation(async (path, options) => {
    if (path === "/drafts/sepsis") {
      if (options?.method === "PUT") {
        const body = JSON.parse(options.body as string);
        active = { ...active, input: body.input, version: active.version + 1 };
        saved.set(active.id!, structuredClone(active));
      }
      return structuredClone(active);
    }
    if (path === "/cases" && options?.method === "POST") {
      const body = JSON.parse(options.body as string);
      active = {
        id: body.id,
        input: body.input,
        version: active.version + 1,
        updated_at: record.snapshot.created_at,
      };
      saved.set(active.id!, structuredClone(active));
      return structuredClone(active);
    }
    if (path.startsWith("/cases?"))
      return {
        active_id: active.id,
        next_cursor: null,
        items: [...saved.values()].map((draft) => ({
          id: draft.id,
          case_id: draft.input.case_id,
          updated_at: draft.updated_at,
          contract_hash: draft.input.contract_hash,
          filled_count: 1,
          field_count: 1,
        })),
      };
    if (path.includes("/select?")) {
      const id = path.split("/")[2];
      active = {
        ...structuredClone(saved.get(id)!),
        version: active.version + 1,
      };
      return structuredClone(active);
    }
    if (path.startsWith("/cases/"))
      return structuredClone(saved.get(path.split("/")[2]));
    if (path === "/imports/preview")
      return {
        values: { Возраст: 99 },
        issues: [],
        record_count: 1,
        selected_row: 0,
        unrecognized_columns: [],
        recognized_columns: ["Возраст"],
      };
    return original(path, options);
  });
  return { mock, saved };
}

describe("Multiple case workflow", () => {
  it("flushes edits, creates a blank case and restores the previous input on switching", async () => {
    location.hash = "/studio/sepsis";
    const { mock, saved } = caseWire();
    render(<App />);
    await userEvent.type(
      await screen.findByRole("textbox", { name: "Возраст", exact: true }),
      "7",
    );
    await userEvent.click(
      screen.getByRole("button", { name: "Кейсы / переключить" }),
    );
    await userEvent.click(
      await screen.findByText("Создать новый кейс или копию"),
    );
    await userEvent.clear(
      await screen.findByLabelText("Обезличенный ID нового кейса"),
    );
    await userEvent.type(
      screen.getByLabelText("Обезличенный ID нового кейса"),
      "QA-B",
    );
    await userEvent.click(
      screen.getByRole("button", { name: "Новый пустой кейс" }),
    );
    await waitFor(() =>
      expect(
        (
          screen.getByRole("textbox", {
            name: "Возраст",
            exact: true,
          }) as HTMLInputElement
        ).value,
      ).toBe(""),
    );
    await userEvent.type(
      screen.getByRole("textbox", { name: "Возраст", exact: true }),
      "42",
    );
    await userEvent.click(
      screen.getByRole("button", { name: "Кейсы / переключить" }),
    );
    await userEvent.click(
      await screen.findByRole("button", { name: /QA-copy.*Заполнено/ }),
    );
    await waitFor(() =>
      expect(
        (
          screen.getByRole("textbox", {
            name: "Возраст",
            exact: true,
          }) as HTMLInputElement
        ).value,
      ).toBe("07"),
    );
    expect(
      [...saved.values()].find((draft) => draft.input.case_id === "QA-B")!.input
        .values,
    ).toEqual({ Возраст: "42" });
    const writes = mock.mock.calls.filter(
      ([, options]) => options?.method === "PUT",
    );
    expect(writes).toHaveLength(2);
  });
  it("keeps edits visible and does not open the library after an autosave conflict", async () => {
    location.hash = "/studio/sepsis";
    const { mock } = caseWire(),
      original = mock.getMockImplementation()!;
    mock.mockImplementation(async (path, options) => {
      if (options?.method === "PUT")
        throw new network.ApiError(409, {
          code: "draft_conflict",
          message: "QA другая вкладка",
          request_id: "qa",
          issues: [],
        });
      return original(path, options);
    });
    render(<App />);
    await userEvent.type(
      await screen.findByRole("textbox", { name: "Возраст", exact: true }),
      "8",
    );
    await userEvent.click(
      screen.getByRole("button", { name: "Кейсы / переключить" }),
    );
    expect((await screen.findByRole("alert")).textContent).toContain(
      "QA другая вкладка",
    );
    expect(
      screen.queryByRole("dialog", { name: "Кейсы и черновики" }),
    ).toBeNull();
    expect(
      (
        screen.getByRole("textbox", {
          name: "Возраст",
          exact: true,
        }) as HTMLInputElement
      ).value,
    ).toBe("08");
  });
  it("imports into a new case by default and preserves the previous profile", async () => {
    location.hash = "/studio/sepsis";
    const { saved } = caseWire();
    render(<App />);
    await screen.findByRole("textbox", { name: "Возраст", exact: true });
    await userEvent.click(screen.getByRole("button", { name: "Импорт ↓" }));
    await userEvent.type(
      screen.getByLabelText("Содержимое"),
      '{{"Возраст":99}',
    );
    await userEvent.click(
      screen.getByRole("button", { name: "Проверить выбранную строку" }),
    );
    await userEvent.click(
      await screen.findByRole("button", { name: "Выбрать кейс для импорта" }),
    );
    const name = screen.getByLabelText(/Обезличенный ID нового кейса/);
    await userEvent.clear(name);
    await userEvent.type(name, "QA-IMPORT");
    await userEvent.click(
      screen.getByRole("button", { name: "Импортировать в новый кейс" }),
    );
    await waitFor(() => expect(saved.size).toBe(2));
    expect(saved.get("b".repeat(32))!.input).toEqual(input);
    const imported = [...saved.values()].find(
      (draft) => draft.input.case_id === "QA-IMPORT",
    )!;
    expect(imported.input.values).toEqual({ Возраст: 99 });
    expect(imported.input.reference).toEqual({ sofa: null });
  });
  it("retries the original saved case even after a different case became active", async () => {
    location.hash = "/studio/sepsis";
    const { mock, saved } = caseWire(),
      original = mock.getMockImplementation()!;
    const draftId = "c".repeat(32),
      key = "11111111-1111-4111-8111-111111111111";
    saved.set(draftId, {
      id: draftId,
      input,
      version: 5,
      updated_at: record.snapshot.created_at,
    });
    rememberOperation({
      key,
      owner: "qa",
      kind: "analysis",
      cohort: "sepsis",
      draftId,
      inputHash: await inputDigest(input),
      createdAt: record.snapshot.created_at,
    });
    mock.mockImplementation(async (path, options) =>
      path.startsWith("/operations/")
        ? { status: "not_found", calculation: null }
        : original(path, options),
    );
    const send = vi
      .spyOn(network, "post")
      .mockResolvedValue({ persistence: "saved", analysis: record });
    render(<App />);
    await userEvent.click(
      await screen.findByRole("button", { name: "Проверить результат" }),
    );
    await userEvent.click(
      await screen.findByRole("button", { name: "Повторить исходный запрос" }),
    );
    await screen.findByRole("heading", { name: "Прогноз по шкале SOFA" });
    expect(mock).toHaveBeenCalledWith(`/cases/${draftId}`);
    expect(send).toHaveBeenCalledWith("/analyses", input, key);
  });
});

describe("Draft lifecycle after direct links and refresh", () => {
  it.each([false, true])(
    "retrying an unrecorded request preserves its key and rejects changed input (%s)",
    async (changed) => {
      location.hash = "/studio/sepsis";
      const key = "11111111-1111-4111-8111-111111111111";
      rememberOperation({
        key,
        owner: "qa",
        kind: "analysis",
        cohort: "sepsis",
        createdAt: "2026-10-04T00:00:00Z",
        inputHash: await inputDigest(
          changed ? { ...input, values: { Возраст: 42 } } : input,
        ),
      });
      const api = wire(),
        original = api.getMockImplementation()!;
      api.mockImplementation(async (path, options) =>
        path.startsWith("/operations/")
          ? { status: "not_found", calculation: null }
          : original(path, options),
      );
      const post = vi
        .spyOn(network, "post")
        .mockResolvedValue({ persistence: "saved", analysis: record });
      render(<App />);
      await userEvent.click(
        await screen.findByRole("button", { name: "Проверить результат" }),
      );
      await userEvent.click(
        await screen.findByRole("button", {
          name: "Повторить исходный запрос",
        }),
      );
      if (changed) {
        expect((await screen.findByRole("alert")).textContent).toContain(
          "Сохранённый черновик изменился",
        );
        expect(post).not.toHaveBeenCalled();
        expect(pendingOperations("qa")).toHaveLength(1);
      } else {
        await screen.findByRole("heading", { name: "Прогноз по шкале SOFA" });
        expect(post).toHaveBeenCalledWith("/analyses", input, key);
        expect(pendingOperations("qa")).toHaveLength(0);
      }
    },
  );
  it("never autosaves an obsolete schema and only migrates after confirmation", async () => {
    location.hash = "/studio/sepsis";
    const api = wire(),
      original = api.getMockImplementation()!;
    const obsolete = {
      ...input,
      contract_hash: "b".repeat(64),
      values: { Возраст: 0, "Старое поле QA": 42 },
    };
    api.mockImplementation(async (path, options) => {
      if (path === "/drafts/sepsis" && !options?.method)
        return { input: obsolete, version: 7 };
      return original(path, options);
    });
    const post = vi
      .spyOn(network, "post")
      .mockImplementation(async (_, data) => ({
        input: (data as { input: Input }).input,
        version: 8,
      }));
    render(<App />);
    const field = await screen.findByRole("textbox", {
      name: "Возраст",
      exact: true,
    });
    expect(field.hasAttribute("disabled")).toBe(true);
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 1100));
    });
    expect(
      api.mock.calls.some(([, options]) => options?.method === "PUT"),
    ).toBe(false);
    expect(screen.getByText(/Старое поле QA/)).toBeTruthy();
    await userEvent.click(screen.getByRole("checkbox"));
    await userEvent.click(
      screen.getByRole("button", {
        name: "Сохранить оригинал и перенести профиль",
      }),
    );
    await waitFor(() =>
      expect(
        screen
          .getByRole("textbox", { name: "Возраст", exact: true })
          .hasAttribute("disabled"),
      ).toBe(false),
    );
    const sent = post.mock.calls.find(
      ([path]) => path === "/drafts/sepsis/migrate",
    )!;
    const payload = sent[1] as { source: Input; input: Input };
    expect(payload.source).toEqual(obsolete);
    expect(payload.input.values).toEqual({ Возраст: 0 });
  });
  it("restores a lost calculation response after full application remount with one POST", async () => {
    location.hash = "/studio/sepsis";
    const api = wire(),
      original = api.getMockImplementation()!;
    const post = vi
      .spyOn(network, "post")
      .mockRejectedValue(new Error("QA ответ потерян после commit"));
    api.mockImplementation(async (path, options) => {
      if (path.startsWith("/operations/"))
        return {
          status: "saved",
          calculation: { persistence: "saved", analysis: record },
        };
      return original(path, options);
    });
    const first = render(<App />);
    await screen.findByRole("textbox", { name: "Возраст", exact: true });
    await userEvent.click(
      screen.getByRole("button", { name: "Получить результат ↗" }),
    );
    await screen.findByRole("alert");
    expect(pendingOperations("qa")).toHaveLength(1);
    first.unmount();
    render(<App />);
    await userEvent.click(
      await screen.findByRole("button", { name: "Проверить результат" }),
    );
    await screen.findByRole("heading", { name: "Прогноз по шкале SOFA" });
    expect(
      post.mock.calls.filter(([path]) => path === "/analyses"),
    ).toHaveLength(1);
    expect(pendingOperations("qa")).toHaveLength(0);
  });
  it("a draft conflict keeps the edited form open instead of silently navigating away", async () => {
    location.hash = "/studio/sepsis";
    const api = wire();
    const original = api.getMockImplementation()!;
    api.mockImplementation(async (path, options) => {
      if (options?.method === "PUT")
        throw new network.ApiError(409, {
          code: "draft_conflict",
          message: "Черновик изменён в другой вкладке",
          request_id: "qa",
          issues: [],
        });
      return original(path, options);
    });
    render(<App />);
    await userEvent.type(
      await screen.findByRole("textbox", { name: "Возраст", exact: true }),
      "5",
    );
    await userEvent.click(
      screen.getByRole("button", { name: "История", exact: true }),
    );
    await screen.findByRole("alert");
    expect(
      screen.getByRole("textbox", { name: "Возраст", exact: true }),
    ).toHaveProperty("value", "05");
    expect(location.hash).toBe("#/studio/sepsis");
    expect(
      screen.queryByRole("heading", { name: "История исследования." }),
    ).toBeNull();
    await userEvent.click(
      screen.getByRole("button", { name: "Загрузить сохранённый черновик" }),
    );
    await userEvent.click(
      screen.getByRole("button", { name: "История", exact: true }),
    );
    await screen.findByRole("heading", { name: "История исследования." });
  });
  it("does not offer a new demo session while restoring an existing login", async () => {
    location.hash = "/studio/sepsis";
    const api = wire();
    const original = api.getMockImplementation()!;
    api.mockImplementation(async (path, options) =>
      path === "/auth/session"
        ? new Promise(() => {})
        : original(path, options),
    );
    render(<App />);
    expect(screen.getByRole("status").textContent).toBe(
      "Восстанавливаем сессию…",
    );
    expect(
      screen.queryByRole("button", { name: "Открыть локальную сессию ↗" }),
    ).toBeNull();
    expect(
      screen
        .getByRole("button", { name: "В студию ↗" })
        .hasAttribute("disabled"),
    ).toBe(true);
    expect(
      screen
        .getByRole("button", { name: "Войти в аккаунт" })
        .hasAttribute("disabled"),
    ).toBe(true);
  });
  it("warns before a reload can discard an edit still awaiting autosave", async () => {
    location.hash = "/studio/sepsis";
    wire();
    render(<App />);
    const field = await screen.findByRole("textbox", {
      name: "Возраст",
      exact: true,
    });
    const clean = new Event("beforeunload", { cancelable: true });
    window.dispatchEvent(clean);
    expect(clean.defaultPrevented).toBe(false);
    await userEvent.type(field, "5");
    const dirty = new Event("beforeunload", { cancelable: true });
    window.dispatchEvent(dirty);
    expect(dirty.defaultPrevented).toBe(true);
  });
  it("editing a result copy creates a separate case using the current server version", async () => {
    location.hash = "/result/" + record.id;
    const api = wire();
    render(<App />);
    await userEvent.click(
      await screen.findByRole("button", { name: "Редактировать копию входа" }),
    );
    await screen.findByRole("textbox", { name: "Возраст", exact: true });
    const write = api.mock.calls.find(
      ([path, options]) => path === "/cases" && options?.method === "POST",
    );
    expect(write).toBeTruthy();
    const data = JSON.parse(write![1]!.body as string);
    expect(data.expected_version).toBe(7);
    expect(data.input.values).toEqual({ Возраст: 0 });
    expect(data.input.revision).toBe(1);
  });

  it("opening an unchanged existing draft does not write a new version", async () => {
    location.hash = "/studio/sepsis";
    const api = wire();
    render(<App />);
    await screen.findByRole("textbox", { name: "Возраст", exact: true });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 1100));
    });
    expect(
      api.mock.calls.some(([, options]) => options?.method === "PUT"),
    ).toBe(false);
  });
});

describe("Scenario result presentation", () => {
  it("uses normalized inputs for the preview, invalidates a stale answer, and opens a saved snapshot with its parent", async () => {
    location.hash = "/compare/" + record.id;
    const mock = wire(),
      original = mock.getMockImplementation()!;
    let latest: Analysis | null = null;
    mock.mockImplementation(async (path, options) => {
      if (path.endsWith("/scenarios/preview")) {
        const candidate = JSON.parse(options!.body as string).input as Input;
        latest = {
          ...structuredClone(record),
          id: "c".repeat(32),
          kind: "scenario",
          parent_id: record.id,
          snapshot: {
            ...structuredClone(record.snapshot),
            input: {
              ...candidate,
              values: {
                Возраст: Number(
                  String(candidate.values.Возраст).replace(",", "."),
                ),
              },
            },
            prediction: { task: "regression", value: 1, unit: "баллы" },
          },
        };
        return {
          preview_id: "qa-preview",
          parent_id: record.id,
          snapshot: latest.snapshot,
          changed_features:
            latest.snapshot.input.values.Возраст === 0 ? [] : ["Возраст"],
          expires_at: "2026-10-08T00:00:00Z",
        };
      }
      if (path.endsWith("/scenarios") && options?.method === "POST")
        return { persistence: "saved", calculation_id: "qa", analysis: latest };
      if (latest && path === "/analyses/" + latest.id) return latest;
      return original(path, options);
    });
    render(<App />);
    const field = await screen.findByRole("textbox", {
      name: "Возраст",
      exact: true,
    });
    await userEvent.clear(field);
    await userEvent.type(field, "0,0");
    await userEvent.click(
      screen.getByRole("button", { name: "Пересчитать ↗" }),
    );
    await screen.findByText("ИЗМЕНЁННЫЕ ПОКАЗАТЕЛИ");
    expect(
      screen.getByText("ИЗМЕНЁННЫЕ ПОКАЗАТЕЛИ").nextElementSibling?.textContent,
    ).toBe("0");
    expect(screen.getByText("Изменений показателей нет.")).toBeTruthy();
    await userEvent.clear(field);
    await userEvent.type(field, "2,5");
    await userEvent.click(
      screen.getByRole("button", { name: "Пересчитать ↗" }),
    );
    const normalized = await screen.findByRole("region", {
      name: "Изменённые показатели",
    });
    await waitFor(() =>
      expect(
        within(normalized)
          .getByRole("rowheader", { name: "Возраст" })
          .closest("tr")!.textContent,
      ).toContain("02,5+2,5"),
    );
    expect(
      screen.getByRole("region", { name: "Разница ответов модели" })
        .textContent,
    ).toContain("−1,5");
    await userEvent.clear(field);
    await userEvent.type(field, "3");
    expect(
      screen.getByText("Вход изменён. Пересчитайте сценарий."),
    ).toBeTruthy();
    expect(
      screen.queryByRole("region", { name: "Разница ответов модели" }),
    ).toBeNull();
    expect(
      screen
        .getByRole("button", { name: "Сохранить сценарий" })
        .hasAttribute("disabled"),
    ).toBe(true);
    await userEvent.click(
      screen.getByRole("button", { name: "Пересчитать ↗" }),
    );
    await waitFor(() =>
      expect(
        screen
          .getByRole("button", { name: "Сохранить сценарий" })
          .hasAttribute("disabled"),
      ).toBe(false),
    );
    await userEvent.click(
      screen.getByRole("button", { name: "Сохранить сценарий" }),
    );
    await userEvent.click(
      await screen.findByRole("button", {
        name: "Открыть сохранённый сценарий ↗",
      }),
    );
    await screen.findByRole("heading", {
      name: "Сравнение с исходным анализом",
    });
    expect(
      screen.getByRole("region", { name: "Изменённые показатели" }).textContent,
    ).toContain("03+3");
    expect(
      screen.getByRole("region", { name: "Показатели сохранённого снимка" })
        .textContent,
    ).toContain("Возраст3");
  });
});

describe("History filters", () => {
  it("includes the last microsecond of the selected local day", async () => {
    location.hash = "/history";
    const mock = wire();
    const original = mock.getMockImplementation()!;
    let end: string | null = null;
    mock.mockImplementation(async (path, options) => {
      if (!path.startsWith("/analyses?")) return original(path, options);
      end = new URLSearchParams(path.split("?")[1]).get("end");
      return { items: [], next_cursor: null };
    });
    render(<App />);
    fireEvent.change(await screen.findByLabelText("По дату"), {
      target: { value: "2026-12-16" },
    });
    await waitFor(() => expect(end).toMatch(/\.999999Z$/));
    expect(Date.parse(end!)).toBe(new Date(2026, 11, 17).getTime() - 1);
  });

  it("ignores an older load-more response after the search changes", async () => {
    location.hash = "/history";
    const mock = wire();
    const original = mock.getMockImplementation()!;
    let finish!: (page: unknown) => void;
    const slowPage = new Promise((resolve) => {
      finish = resolve;
    });
    mock.mockImplementation(async (path, options) => {
      if (!path.startsWith("/analyses?")) return original(path, options);
      const params = new URLSearchParams(path.split("?")[1]);
      if (params.has("cursor")) return slowPage;
      if (params.has("q")) return { items: [], next_cursor: null };
      return { items: [record], next_cursor: "page2" };
    });
    render(<App />);
    await userEvent.click(await screen.findByText("Загрузить ещё"));
    await userEvent.type(screen.getByRole("searchbox"), "missing");
    await screen.findByText(/Записи не найдены/);
    await act(async () => finish({ items: [], next_cursor: null }));
    expect(screen.queryByText(/QA-copy/)).toBeNull();
    expect(screen.getByText(/Записи не найдены/)).toBeTruthy();
  });
});

describe("Optional examples", () => {
  function missingExamples() {
    const mock = wire();
    const original = mock.getMockImplementation()!;
    mock.mockImplementation(async (path, options) => {
      if (path.startsWith("/examples")) throw new Error("offline");
      if (path === "/drafts/sepsis" && !options?.method)
        throw new network.ApiError(404, {
          code: "draft_not_found",
          message: "No draft",
          issues: [],
          request_id: "test",
        });
      return original(path, options);
    });
  }

  it("offers a blank manual profile if examples fail", async () => {
    location.hash = "/studio/sepsis";
    missingExamples();
    render(<App />);
    await screen.findByText(/Учебные примеры недоступны/);
    const field = screen.getByLabelText(
      "Идентификатор кейса",
    ) as HTMLInputElement;
    expect(field.value).toMatch(/^CASE-/);
    expect(
      screen.getByRole("button", { name: /Синтетический пример/ }),
    ).toHaveProperty("disabled", true);
    expect(screen.getByRole("button", { name: /Импорт/ })).toHaveProperty(
      "disabled",
      false,
    );
  });

  it("still opens a stored calculation if examples fail", async () => {
    location.hash = "/result/" + record.id;
    missingExamples();
    render(<App />);
    await screen.findByRole("button", { name: /Сравнить сценарий/ });
    expect(screen.getByRole("link", { name: /PDF/ })).toBeTruthy();
  });
});
