import {
  useEffect,
  useId,
  useRef,
  useState,
  type ReactNode,
  type RefObject,
} from "react";
import type {
  CohortSchema,
  Field,
  Input,
  Issue,
  Example,
  ImportPreview,
  Upload,
} from "./contracts";
import { api, post } from "./api";
import { filled } from "./logic";
import { valueText } from "./presentation";
import { indicatorMeaning, indicatorSearch } from "./indicators";

export function Modal({
  title,
  close,
  children,
  returnFocus,
}: {
  returnFocus?: RefObject<HTMLElement | null>;
  title: string;
  close: () => void;
  children: ReactNode;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  useEffect(() => {
    const previous = returnFocus?.current ?? document.activeElement;
    dialog.current?.showModal();
    return () => {
      dialog.current?.close();
      if (previous instanceof HTMLElement) previous.focus();
    };
  }, [returnFocus]);
  return (
    <dialog
      ref={dialog}
      aria-labelledby={titleId}
      onKeyDown={(e) => {
        if (e.key !== "Tab") return;
        const controls = Array.from(
          dialog.current?.querySelectorAll<HTMLElement>(
            'button:not([disabled]), a[href], summary, input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
          ) ?? [],
        ).filter((element) => element.getClientRects().length > 0);
        const first = controls[0],
          last = controls[controls.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last?.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first?.focus();
        }
      }}
      onCancel={(e) => {
        e.preventDefault();
        close();
      }}
      onClick={(e) => {
        if (e.target === dialog.current) close();
      }}
    >
      <div className="dialog-head">
        <h2 id={titleId}>{title}</h2>
        <button onClick={close} aria-label="Закрыть панель">
          ×
        </button>
      </div>
      <div className="dialog-body">{children}</div>
    </dialog>
  );
}

function reviewedUnit(field: Field) {
  return field.unit_status === "reviewed" ? field.unit : null;
}

// Keep validation rules (including aliases and bounds) in the server schema.
function fieldDescription(field: Field) {
  const unit = reviewedUnit(field);
  const format = field.type === "categorical"
    ? "Категория из исходной таблицы"
    : unit
      ? unit === "безразм." ? "Безразмерное отношение" : `Единица: ${unit}`
      : /код/i.test(field.hint ?? "") ? "" : "Число · единица не подтверждена";
  const example = unit === "лет"
    ? "65,5 — это 65 лет и 6 месяцев. Дни отдельно не считаются."
    : unit === "%" ? "Для 25% введите 25." : "";
  const meaning = unit === "лет" ? "" : indicatorMeaning(field.name);
  return [meaning, format, field.hint, example].filter(Boolean).join(" · ");
}

export function FeatureEditor({
  experimentFields,
  schema,
  input,
  change,
  disabled = false,
  issues = [],
}: {
  schema: CohortSchema;
  input: Input;
  change: (input: Input) => void;
  disabled?: boolean;
  issues?: Issue[];
  experimentFields?: string[];
}) {
  const [query, setQuery] = useState(""),
    [page, setPage] = useState(0),
    [filter, setFilter] = useState<"all" | "filled" | "empty" | "errors" | "model">(
      "all",
    ),
    [editing, setEditing] = useState<string | null>(null);
  const fields = useRef<HTMLDivElement>(null);
  const experimental = input.model_mode && input.model_mode !== "original"
    ? new Set(experimentFields) : null;
  const active = schema.features.filter((f) =>
    Object.hasOwn(input.values, f.name),
  );
  const match = indicatorSearch(query);
  const matches = schema.features.filter(
    (f) =>
      match(f.name, f.label) &&
      !Object.hasOwn(input.values, f.name),
  );
  const errorNames = new Set(
    issues
      .filter((issue) => issue.severity === "error" && issue.field)
      .map((issue) => issue.field),
  );
  const firstError = active.findIndex(field => errorNames.has(field.name));
  const showFields = (position = 0) => {
    setQuery("");
    setFilter("all");
    setEditing(null);
    setPage(Math.floor(position / 24));
    requestAnimationFrame(() => {
      const field = fields.current?.querySelectorAll("input")[position % 24];
      field?.focus({ preventScroll: true });
      field?.scrollIntoView({ block: "center" });
    });
  };
  const populated = (name: string) => filled({ value: input.values[name] }) > 0;
  const populatedCount = active.filter((field) => populated(field.name)).length;
  const visible = active.filter(
    (field) =>
      match(field.name, field.label) &&
      (field.name === editing ||
        filter === "all" ||
        (filter === "model" && experimental?.has(field.name)) ||
        (filter === "filled" && populated(field.name)) ||
        (filter === "empty" && !populated(field.name)) ||
        (filter === "errors" && errorNames.has(field.name))),
  );
  const pages = Math.max(1, Math.ceil(visible.length / 24)),
    index = Math.min(page, pages - 1);
  const update = (name: string, value: string) =>
    change({
      ...input,
      revision: input.revision + 1,
      values: { ...input.values, [name]: value },
    });
  return (
    <>
      <details className="reading-guide">
        <summary>Как вводить значения и пропуски</summary>
        <p>Введите число без единицы измерения. Для дробной части подходят запятая и точка. У возраста дробная часть означает долю года. Под полями указаны ограничения ввода. Медицинские нормы здесь не проверяются.</p>
        <p>Сверьте единицы и коды с исходной таблицей. Студия их не пересчитывает. Если значение неизвестно, оставьте поле пустым. Ноль считается введённым значением.</p>
        <p>{input.model_mode !== "experimental" && "CatBoost учитывает пропуски. "}
          {experimental && "Экспериментальная модель заменяет пропущенное число медианой — серединой упорядоченного ряда значений при обучении."}</p>
        <p>Если у сокращения есть расшифровка, её тоже можно ввести в поиске. Суффиксы .1, .2 и _2 обозначают разные столбцы.</p>
        {schema.cohort !== "sepsis" && <p>В названиях клеток CD обозначает маркер. Знаки + и − рядом с ним показывают, выявлен ли маркер. «Абс.» и abs означают абсолютное количество без указания масштаба.</p>}
        <p>Если два поля отмечены как дубли, при заполнении обоих укажите одинаковые значения. Студия не копирует их автоматически.</p>
      </details>
      <div className="form-tools">
        <label className="search-field">
          <span className="sr-only">Найти показатель в полной схеме</span>
          <input
            type="search"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setPage(0);
            }}
            placeholder={`Поиск по всем полям (${schema.features.length})…`}
            disabled={disabled}
          />
        </label>
      </div>
      <div
        className="feature-filters"
        role="group"
        aria-label="Показать показатели"
      >
        {(
          [
            ["all", "Все поля", active.length],
            ...(experimental ? [
              ["model", "Поля экспериментальной", active.filter(f => experimental.has(f.name)).length] as const,
            ] : []),
            ["filled", "Заполненные", populatedCount],
            ["empty", "Пустые", active.length - populatedCount],
            [
              "errors",
              "С ошибками",
              active.filter((field) => errorNames.has(field.name)).length,
            ],
          ] as const
        ).map(([value, label, count]) => (
          <button
            type="button"
            key={value}
            aria-pressed={filter === value}
            disabled={disabled}
            onClick={() => {
              setFilter(value);
              setPage(0);
              setEditing(null);
            }}
          >
            {label} <span>{count}</span>
          </button>
        ))}
      </div>
      {query && (
        <section className="feature-picker" aria-label="Найденные показатели">
          <span className="label">НАЙДЕНО / {matches.length}</span>
          {matches.slice(0, 20).map((f) => (
            <button
              key={f.name}
              disabled={disabled}
              onClick={() => {
                update(f.name, "");
                setQuery("");
                setFilter("all");
                const position = schema.features
                  .filter(
                    (candidate) =>
                      candidate.name === f.name ||
                      Object.hasOwn(input.values, candidate.name),
                  )
                  .findIndex((candidate) => candidate.name === f.name);
                setPage(Math.floor(position / 24));
              }}
              type="button"
            >
              <span>{f.label}{reviewedUnit(f) && <small> ({f.unit})</small>}{experimental?.has(f.name) && " · экспериментальная"}
                {indicatorMeaning(f.name) && <small className="indicator-meaning">{indicatorMeaning(f.name)}</small>}
              </span>
              <span>Добавить +</span>
            </button>
          ))}
          {!matches.length && (
            <p>
              Новых показателей не найдено. Уже добавленные поля находятся ниже.
            </p>
          )}
          {matches.length > 20 && (
            <p className="field-note">Показаны первые 20. Уточните название.</p>
          )}
        </section>
      )}
      <section className="form-section">
        <div className="form-section-head">
          <h2>
            <span>01</span>{" "}
            {input.cohort === "il2_postcovid"
              ? "Профиль IL-2"
              : "Показатели профиля"}
          </h2>
          <span>
            Полей в форме: {active.length} · заполнено: {populatedCount}
          </span>
        </div>
        <div className="fields" ref={fields}>
          {visible.slice(index * 24, (index + 1) * 24).map((f, i) => {
            const error = issues.find(
              (issue) => issue.field === f.name && issue.severity === "error",
            );
            const id = `feature-${index * 24 + i}`;
            return (
              <div className="field" key={f.name}>
                <div className="field-label-row">
                  <label className="field-label" htmlFor={id}>
                    {f.label}
                  </label>
                  <button
                    type="button"
                    disabled={disabled}
                    aria-label={`Убрать поле ${f.label}`}
                    onClick={() => {
                      const values = { ...input.values };
                      delete values[f.name];
                      change({
                        ...input,
                        revision: input.revision + 1,
                        values,
                      });
                    }}
                  >
                    ×
                  </button>
                </div>
                <input
                  type="text"
                  id={id}
                  inputMode={f.type === "numeric" ? "decimal" : "text"}
                  value={input.values[f.name] ?? ""}
                  disabled={disabled}
                  onChange={(e) => update(f.name, e.target.value)}
                  onFocus={() => setEditing(f.name)}
                  onBlur={() => setEditing(null)}
                  aria-invalid={!!error}
                  aria-describedby={`${id}-note ${id}-error`}
                  autoComplete="off"
                />
                <span className="field-error" id={`${id}-error`}>
                  {error?.message}
                </span>
                <span className="field-note" id={`${id}-note`}>
                  {experimental && <span className="model-field-hint">
                    {experimental.has(f.name)
                      ? input.model_mode === "both" ? "Обе модели" : "Входит в расчёт"
                      : input.shared_only || input.model_mode === "experimental" ? "Вне расчёта" : "Только CatBoost"} ·{" "}
                  </span>}
                  {fieldDescription(f)}
                </span>
              </div>
            );
          })}
        </div>
        {!active.length && (
          <p>
            Добавьте показатель через поиск или загрузите синтетический пример.
          </p>
        )}
        {active.length > 0 && !visible.length && (
          <p role="status">
            В текущем профиле по этим условиям ничего нет.{" "}
            <button type="button" className="text-link" disabled={disabled} onClick={() => showFields()}>
              Сбросить поиск и фильтр
            </button>
          </p>
        )}
        {firstError >= 0 && (
          <button type="button" className="text-link" disabled={disabled} onClick={() => showFields(firstError)}>
            К первой ошибке · {active[firstError].name}
          </button>
        )}
        {pages > 1 && (
          <div className="pagination">
            <button
              type="button"
              className="secondary"
              aria-label="Предыдущая страница показателей"
              disabled={index === 0}
              onClick={() => setPage(index - 1)}
            >
              ←
            </button>
            <span>
              Поля {index * 24 + 1}–{Math.min((index + 1) * 24, visible.length)}{" "}
              / {visible.length}
            </span>
            <button
              type="button"
              className="secondary"
              aria-label="Следующая страница показателей"
              disabled={index === pages - 1}
              onClick={() => setPage(index + 1)}
            >
              →
            </button>
          </div>
        )}
      </section>
    </>
  );
}

export function Examples({
  examples,
  apply,
}: {
  examples: Example[];
  apply: (example: Example) => void;
}) {
  return (
    <div className="examples-list">
      {examples.map((e) => (
        <button className="secondary" key={e.id} onClick={() => apply(e)}>
          <span>
            {e.title}
            <small>
              {Object.keys(e.input.values).length} признаков · {e.input.case_id}
            </small>
          </span>
          <span>↗</span>
        </button>
      ))}
      <p>
        Все значения созданы для демонстрации интерфейса. Они не описывают
        реального пациента и не задают клинические нормы.
      </p>
    </div>
  );
}

export function Importer({
  schema,
  apply,
  chooseDestination = false,
}: {
  schema: CohortSchema;
  apply: (values: Input["values"]) => void;
  chooseDestination?: boolean;
}) {
  const units = new Map(schema.features.map(f => [f.name, reviewedUnit(f)]));
  const fileInput = useRef<HTMLInputElement>(null);
  const [text, setText] = useState(""),
    [source, setSource] = useState<"json" | "text">("json"),
    [upload, setUpload] = useState<Upload | null>(null),
    [sheet, setSheet] = useState(""),
    [row, setRow] = useState("1"),
    [result, setResult] = useState<ImportPreview | null>(null),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false),
    [mapping, setMapping] = useState<Record<string, string>>({}),
    [unknown, setUnknown] = useState(""),
    [target, setTarget] = useState("");
  const work = async (fn: () => Promise<void>) => {
    setBusy(true);
    setError("");
    try {
      await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Ошибка импорта.");
    } finally {
      setBusy(false);
    }
  };
  const maxRow =
    upload?.sheets.find((s) => s.name === sheet)?.row_count ?? 1000;
  const rowNumber = Number(row);
  const validRow =
    Number.isInteger(rowNumber) && rowNumber >= 1 && rowNumber <= maxRow;
  const inspect = (columns = mapping) =>
    work(async () => {
      setResult(null);
      const preview = upload
        ? await post<ImportPreview>("/imports/select", {
            upload_id: upload.upload_id,
            cohort: schema.cohort,
            contract_hash: schema.contract_hash,
            sheet,
            row_index: rowNumber - 1,
            mapping: columns,
          })
        : await post<ImportPreview>("/imports/preview", {
            source,
            cohort: schema.cohort,
            contract_hash: schema.contract_hash,
            content: text,
            row_index: rowNumber - 1,
            mapping: columns,
          });
      setResult(preview);
      setUnknown(preview.unrecognized_columns[0] ?? "");
      setTarget("");
    });
  const reset = () => {
    setResult(null);
    setError("");
    setMapping({});
    setTarget("");
  };
  return (
    <>
      <p>
        CSV / JSON / TXT / XLSX · до 2 МБ и 1000 строк. Применяется один
        выбранный профиль. Сверьте единицы до импорта. Студия не пересчитывает значения.
      </p>
      <label className="upload-control">
        Выбрать файл
        <input
          ref={fileInput}
          type="file"
          accept=".csv,.json,.txt,.xlsx"
          disabled={busy}
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (!file) return;
            reset();
            setUpload(null);
            setSheet("");
            setRow("1");
            work(async () => {
              if (file.size > 2_000_000)
                throw new Error("Максимальный размер файла — 2 МБ.");
              const body = new FormData();
              body.append("file", file);
              const up = await api<Upload>("/imports/upload", {
                method: "POST",
                body,
              });
              setUpload(up);
              setSheet(up.sheets[0].name);
              setRow("1");
            });
          }}
        />
      </label>
      {!upload && (
        <>
          <label className="field-label" htmlFor="import-source">
            Формат вставки
          </label>
          <select
            id="import-source"
            disabled={busy}
            value={source}
            onChange={(e) => {
              setSource(e.target.value as "json" | "text");
              reset();
            }}
          >
            <option value="json">JSON</option>
            <option value="text">CSV / название: значение</option>
          </select>
          <label className="field-label" htmlFor="import-text">
            Содержимое
          </label>
          <textarea
            id="import-text"
            disabled={busy}
            rows={7}
            value={text}
            onChange={(e) => {
              setText(e.target.value);
              reset();
            }}
            spellCheck={false}
          />
        </>
      )}
      {upload && (
        <>
          <label className="field-label" htmlFor="import-sheet">
            Лист
          </label>
          <select
            id="import-sheet"
            disabled={busy}
            value={sheet}
            onChange={(e) => {
              setSheet(e.target.value);
              setRow("1");
              reset();
            }}
          >
            {upload.sheets.map((s) => (
              <option key={s.name} value={s.name}>
                {s.name} · строк: {s.row_count}
              </option>
            ))}
          </select>
          <button
            className="text-link"
            disabled={busy}
            onClick={() => {
              if (fileInput.current) fileInput.current.value = "";
              setUpload(null);
              setRow("1");
              reset();
            }}
          >
            Вставить текст вместо файла
          </button>
        </>
      )}
      <label className="field-label" htmlFor="import-row">
        Строка данных (с 1, без заголовка, с учётом пустых строк)
      </label>
      <input
        id="import-row"
        disabled={busy}
        type="number"
        min={1}
        max={maxRow}
        aria-invalid={!validRow}
        value={row}
        onChange={(e) => {
          setRow(e.target.value);
          reset();
        }}
      />
      {!validRow && (
        <p className="field-error" role="alert">
          Введите целый номер строки от 1 до {maxRow}.
        </p>
      )}
      <button
        className="primary"
        onClick={() => inspect()}
        disabled={busy || (!upload && !text) || !validRow}
      >
        {busy ? "Читаем…" : "Проверить выбранную строку"}
      </button>
      {error && (
        <p className="error-banner" role="alert">
          {error}
        </p>
      )}
      {Object.keys(mapping).length > 0 && (
        <button
          className="text-link"
          disabled={busy}
          onClick={() => {
            setMapping({});
            inspect({});
          }}
        >
          Сбросить сопоставления
        </button>
      )}
      {result && (
        <div className="import-result">
          <h3>
            Предпросмотр / строка {result.selected_row + 1} из{" "}
            {result.record_count}
          </h3>
          <p>
            Распознано: {result.recognized_columns.length}. Не распознано:{" "}
            {result.unrecognized_columns.length}.
          </p>
          {result.issues.map((i, index) => (
            <p
              key={index}
              className={i.severity === "error" ? "field-error" : "field-note"}
            >
              {i.field && `${i.field}: `}
              {i.message}
            </p>
          ))}
          {result.unrecognized_columns.length > 0 && (
            <div className="mapping">
              <h3>Сопоставить вручную</h3>
              <label htmlFor="mapping-source" className="field-label">
                Исходный столбец
              </label>
              <select
                id="mapping-source"
                value={unknown}
                onChange={(e) => setUnknown(e.target.value)}
              >
                {result.unrecognized_columns.map((n) => (
                  <option key={n}>{n}</option>
                ))}
              </select>
              <label className="field-label" htmlFor="mapping-target">
                Точное название признака
              </label>
              <input
                type="text"
                id="mapping-target"
                list="mapping-names"
                value={target}
                onChange={(e) => setTarget(e.target.value)}
              />
              <datalist id="mapping-names">
                {schema.features
                  .filter((f) =>
                    f.name.toLowerCase().includes(target.toLowerCase()),
                  )
                  .slice(0, 40)
                  .map((f) => (
                    <option key={f.name} value={f.name} />
                  ))}
              </datalist>
              <button
                className="secondary"
                disabled={!schema.features.some((f) => f.name === target)}
                onClick={() => {
                  const next = { ...mapping, [unknown]: target };
                  setMapping(next);
                  inspect(next);
                }}
              >
                Добавить сопоставление и проверить снова
              </button>
            </div>
          )}
          <dl className="import-values">
            {Object.entries(result.values)
              .slice(0, 60)
              .map(([k, v]) => (
                <div key={k}>
                  <dt>{k}{units.get(k) && ` (${units.get(k)})`}</dt>
                  <dd>{valueText(v)}</dd>
                </div>
              ))}
          </dl>
          {Object.keys(result.values).length > 60 && (
            <p className="field-note">
              Показаны первые 60 значений. Все распознанные поля доступны после
              применения.
            </p>
          )}
          <button
            className="primary"
            disabled={busy || result.issues.some((i) => i.severity === "error")}
            onClick={() => apply(result.values)}
          >
            {chooseDestination
              ? "Выбрать кейс для импорта"
              : `Применить к черновику (полей: ${Object.keys(result.values).length})`}
          </button>
          <p className="field-note">
            {chooseDestination
              ? "На следующем шаге можно создать новый кейс или подтвердить замену текущего. "
              : "Значения в черновике заменятся выбранной строкой. "}
            Нераспознанные столбцы не попадут в модель.
          </p>
        </div>
      )}
    </>
  );
}
