import { useEffect, useState } from "react";
import { api } from "./api";
import type { CasePage, CohortSchema, Input } from "./contracts";

export const newCaseId = () => `Кейс-${crypto.randomUUID().slice(0, 8)}`;

export function CaseLibrary({
  schema,
  current,
  select,
  create,
}: {
  schema: CohortSchema;
  current: Input;
  select: (id: string) => Promise<void>;
  create: (caseId: string, duplicate: boolean) => Promise<void>;
}) {
  const [page, setPage] = useState<CasePage | null>(null);
  const [query, setQuery] = useState("");
  const [name, setName] = useState(newCaseId);
  const [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const url = (cursor?: string) => {
    const params = new URLSearchParams({ cohort: schema.cohort, q: query });
    if (cursor) params.set("cursor", cursor);
    return `/cases?${params}`;
  };
  useEffect(() => {
    let live = true;
    setPage(null);
    setError("");
    const timer = setTimeout(() => {
      api<CasePage>(url())
        .then((result) => {
          if (live) setPage(result);
        })
        .catch((cause) => {
          if (live)
            setError(
              cause instanceof Error
                ? cause.message
                : "Не удалось загрузить кейсы.",
            );
        });
    }, 150);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [query, schema.cohort]);
  const run = async (action: () => Promise<void>) => {
    setBusy(true);
    setError("");
    try {
      await action();
    } catch (cause) {
      setError(
        cause instanceof Error ? cause.message : "Не удалось открыть кейс.",
      );
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="case-library">
      <p>
        Сейчас открыт <strong>{current.case_id}</strong>. Перед переключением
        изменения сохраняются. Каждый кейс имеет отдельный черновик.
      </p>
      <details className="case-create" aria-label="Создать кейс">
        <summary>Создать новый кейс или копию</summary>
        <div className="case-create-fields">
          <label htmlFor="new-case-id">Обезличенный ID нового кейса</label>
          <input
            id="new-case-id"
            type="text"
            maxLength={100}
            value={name}
            disabled={busy}
            onChange={(event) => setName(event.target.value)}
          />
          <div className="recovery-actions">
            <button
              className="primary"
              disabled={busy || !name.trim()}
              onClick={() => run(() => create(name.trim(), false))}
            >
              Новый пустой кейс
            </button>
            <button
              className="secondary"
              disabled={busy || !name.trim()}
              onClick={() => run(() => create(name.trim(), true))}
            >
              Копия текущего кейса
            </button>
          </div>
        </div>
      </details>
      <label htmlFor="case-search">Найти сохранённый кейс</label>
      <input
        id="case-search"
        type="search"
        maxLength={100}
        value={query}
        disabled={busy}
        onChange={(event) => setQuery(event.target.value)}
        placeholder="По обезличенному ID…"
      />
      {error && (
        <p className="field-error" role="alert">
          {error}
        </p>
      )}
      {!page && !error && <p role="status">Загружаем кейсы…</p>}
      {page?.items.length === 0 && <p>Кейсов по этому запросу нет.</p>}
      <div className="case-list">
        {page?.items.map((item) => (
          <button
            className="case-item"
            key={item.id}
            disabled={busy || item.id === page.active_id}
            onClick={() => run(() => select(item.id))}
          >
            <span className="case-item-title">
              {item.case_id}
              {item.id === page.active_id && <small>Открыт</small>}
            </span>
            <span>
              Заполнено {item.filled_count} из {item.field_count} добавленных
              полей
            </span>
            <span>
              {new Date(item.updated_at).toLocaleString("ru-RU")}
              {item.contract_hash !== schema.contract_hash
                ? " · требуется перенос схемы"
                : ""}
            </span>
          </button>
        ))}
      </div>
      {page?.next_cursor && (
        <button
          className="secondary"
          disabled={busy}
          onClick={() =>
            run(async () => {
              const next = await api<CasePage>(url(page.next_cursor!));
              setPage({ ...next, items: [...page.items, ...next.items] });
            })
          }
        >
          Показать ещё
        </button>
      )}
    </div>
  );
}

export function ImportDestination({
  current,
  busy,
  apply,
}: {
  current: Input;
  busy: boolean;
  apply: (newId: string | null) => Promise<void>;
}) {
  const [destination, setDestination] = useState<"new" | "current">("new");
  const [name, setName] = useState(newCaseId);
  const [confirmed, setConfirmed] = useState(false);
  return (
    <div className="import-destination">
      <p>Предпросмотр проверен. Выберите, куда сохранить показатели.</p>
      <fieldset disabled={busy}>
        <legend>Кейс для импорта</legend>
        <label>
          <input
            type="radio"
            name="destination"
            checked={destination === "new"}
            onChange={() => setDestination("new")}
          />
          Создать новый кейс
        </label>
        <label>
          <input
            type="radio"
            name="destination"
            checked={destination === "current"}
            onChange={() => {
              setDestination("current");
              setConfirmed(false);
            }}
          />
          Заменить показатели текущего: {current.case_id}
        </label>
      </fieldset>
      {destination === "new" ? (
        <div className="field">
          <label htmlFor="import-case-id">Обезличенный ID нового кейса</label>
          <input
            id="import-case-id"
            aria-describedby="import-case-note"
            value={name}
            type="text"
            maxLength={100}
            disabled={busy}
            onChange={(event) => setName(event.target.value)}
          />
          <span id="import-case-note" className="field-note">
            Текущий кейс сохранится. Наблюдаемая SOFA нового кейса останется
            пустой.
          </span>
        </div>
      ) : (
        <label className="migration-confirm">
          <input
            type="checkbox"
            disabled={busy}
            checked={confirmed}
            onChange={(event) => setConfirmed(event.target.checked)}
          />
          Я подтверждаю замену показателей текущего кейса; его ID и наблюдаемая
          SOFA сохранятся
        </label>
      )}
      <button
        className="primary"
        disabled={busy || (destination === "new" ? !name.trim() : !confirmed)}
        onClick={() => apply(destination === "new" ? name.trim() : null)}
      >
        {busy
          ? "Сохраняем…"
          : destination === "new"
            ? "Импортировать в новый кейс"
            : "Заменить показатели"}
      </button>
    </div>
  );
}
