import { useEffect, useState } from "react";
import type {
  Analysis,
  Cohort,
  CohortSchema,
  Draft,
  DraftArchive,
  Input,
  OperationStatus,
} from "./contracts";
import { api, post } from "./api";
import { Modal } from "./Forms";
import { Prediction } from "./Prediction";
import { operationUrl, type PendingOperation } from "./operations";

export function ArchiveViewer({ cohort }: { cohort: Input["cohort"] }) {
  const [archives, setArchives] = useState<DraftArchive[] | null>(null),
    [error, setError] = useState("");
  useEffect(() => {
    let live = true;
    api<DraftArchive[]>(`/drafts/${cohort}/archives`)
      .then((items) => {
        if (live) setArchives(items);
      })
      .catch((cause) => {
        if (live)
          setError(
            cause instanceof Error
              ? cause.message
              : "Не удалось открыть архив.",
          );
      });
    return () => {
      live = false;
    };
  }, [cohort]);
  return (
    <div className="draft-archives">
      <p>
        Исходные профили до переноса схемы. Архивы доступны только в вашем
        аккаунте и не меняются при редактировании текущего черновика.
      </p>
      {error && (
        <p className="field-error" role="alert">
          {error}
        </p>
      )}
      {!archives && !error && <p role="status">Загружаем архив…</p>}
      {archives?.length === 0 && <p>Переносов схемы ещё не было.</p>}
      {archives?.map((archive) => (
        <details key={archive.id}>
          <summary>
            {archive.input.case_id} · версия {archive.version} ·{" "}
            {new Date(archive.created_at).toLocaleString("ru-RU")}
          </summary>
          <dl className="import-values">
            {Object.entries(archive.input.values).map(([name, value]) => (
              <div key={name}>
                <dt>{name}</dt>
                <dd>{String(value ?? "Пропуск")}</dd>
              </div>
            ))}
          </dl>
          <a
            className="secondary"
            href={`/api/v1/drafts/${cohort}/archives/${archive.id}/export`}
          >
            Скачать оригинал JSON ↓
          </a>
        </details>
      ))}
    </div>
  );
}

export function SchemaMigration({
  schema,
  source,
  version,
  applied,
}: {
  schema: CohortSchema;
  source: Input;
  version: number;
  applied: (saved: Draft) => void;
}) {
  const known = new Set(schema.features.map((field) => field.name));
  const unknown = Object.keys(source.values).filter((name) => !known.has(name));
  const [mapping, setMapping] = useState<Record<string, string>>({});
  const [confirmed, setConfirmed] = useState(false),
    [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const kept = Object.fromEntries(
    Object.entries(source.values).filter(([name]) => known.has(name)),
  );
  const targets = [
    ...Object.keys(kept),
    ...Object.values(mapping).filter(Boolean),
  ];
  const collision = targets.length !== new Set(targets).size;
  const archivedOnly = unknown.filter((name) => !mapping[name]);
  const migrate = async () => {
    setBusy(true);
    setError("");
    try {
      const values = { ...kept };
      for (const name of unknown)
        if (mapping[name]) values[mapping[name]] = source.values[name];
      const saved = await post<Draft>(`/drafts/${source.cohort}/migrate`, {
        source,
        expected_version: version,
        input: {
          ...source,
          contract_hash: schema.contract_hash,
          revision: source.revision + 1,
          values,
        },
      });
      applied(saved);
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : "Не удалось перенести профиль.",
      );
    } finally {
      setBusy(false);
    }
  };
  return (
    <section
      className="migration-panel"
      aria-label="Обновление схемы черновика"
    >
      <span className="label">СХЕМА ОБНОВИЛАСЬ</span>
      <h2>Сначала проверьте перенос показателей.</h2>
      <p>
        Исходный профиль остаётся без изменений. Ввод и расчёт доступны после
        подтверждения переноса; сервер сохранит оригинал в архиве.
      </p>
      <p>
        {Object.keys(kept).length} полей совпадают по точному названию.
        Совпадение имени не подтверждает единицы и смысл показателя.
      </p>
      {unknown.map((name, index) => (
        <div className="migration-field" key={name}>
          <label htmlFor={`migration-${index}`}>
            {name} <span>· {String(source.values[name] ?? "Пропуск")}</span>
          </label>
          <select
            id={`migration-${index}`}
            value={mapping[name] ?? ""}
            disabled={busy}
            onChange={(event) => {
              setMapping({ ...mapping, [name]: event.target.value });
              setConfirmed(false);
            }}
          >
            <option value="">Оставить только в архиве</option>
            {schema.features.map((field) => (
              <option key={field.name} value={field.name}>
                {field.label}
              </option>
            ))}
          </select>
        </div>
      ))}
      {collision && (
        <p className="field-error" role="alert">
          Два исходных поля указывают на один показатель. Измените
          сопоставление.
        </p>
      )}
      <p>
        {archivedOnly.length
          ? `${archivedOnly.length} полей останутся только в исходном архиве и не войдут в новый расчёт.`
          : "Все исходные поля войдут в новый профиль."}
      </p>
      <label className="migration-confirm">
        <input
          type="checkbox"
          checked={confirmed}
          disabled={busy}
          onChange={(event) => setConfirmed(event.target.checked)}
        />
        Я проверил сопоставление и список полей, остающихся в архиве
      </label>
      {error && (
        <p className="field-error" role="alert">
          {error}
        </p>
      )}
      <button
        type="button"
        className="primary"
        disabled={busy || !confirmed || collision}
        onClick={migrate}
      >
        {busy
          ? "Сохраняем оригинал…"
          : "Сохранить оригинал и перенести профиль"}
      </button>
    </section>
  );
}

export function OperationRecovery({
  entry,
  cohorts,
  resolved,
  repeat,
  forget,
}: {
  entry: PendingOperation;
  cohorts: Cohort[];
  resolved: (record: Analysis) => Promise<void>;
  repeat: (entry: PendingOperation) => Promise<OperationStatus>;
  forget: () => void;
}) {
  const [status, setStatus] = useState<OperationStatus | null>(null),
    [busy, setBusy] = useState(false),
    [error, setError] = useState(""),
    [closing, setClosing] = useState(false),
    [confirmed, setConfirmed] = useState(false);
  const run = async (request: () => Promise<OperationStatus>) => {
    setBusy(true);
    setError("");
    try {
      const next = await request();
      setStatus(next);
      if (next.calculation?.persistence === "saved")
        await resolved(next.calculation.analysis);
    } catch (cause) {
      setError(
        cause instanceof Error ? cause.message : "Не удалось проверить расчёт.",
      );
    } finally {
      setBusy(false);
    }
  };
  return (
    <section className="operation-recovery" aria-label="Незавершённая операция">
      <span className="label">ВОССТАНОВЛЕНИЕ РАСЧЁТА</span>
      <h2>
        {cohorts.find((cohort) => cohort.cohort === entry.cohort)
          ?.display_name ?? entry.cohort}{" "}
        · {entry.kind === "analysis" ? "исходный расчёт" : "сценарий"}
      </h2>
      <p>
        Ответ предыдущего запроса не подтверждён. Проверьте сохранённый
        результат перед новой попыткой.
      </p>
      <div className="recovery-actions">
        <button
          type="button"
          className="secondary"
          disabled={busy}
          onClick={() => run(() => api<OperationStatus>(operationUrl(entry)))}
        >
          {busy ? "Проверяем…" : "Проверить результат"}
        </button>
        {status?.status === "pending_retry" && (
          <button
            type="button"
            className="primary"
            disabled={busy}
            onClick={() =>
              run(() => post<OperationStatus>(operationUrl(entry, true), {}))
            }
          >
            Повторить сохранение
          </button>
        )}
        {status?.status === "not_found" && (
          <button
            type="button"
            className="primary"
            disabled={busy}
            onClick={() => run(() => repeat(entry))}
          >
            Повторить исходный запрос
          </button>
        )}
        <button
          type="button"
          className="text-link"
          disabled={busy}
          onClick={() => setClosing(true)}
        >
          Завершить попытку…
        </button>
      </div>
      {status?.status === "not_found" && (
        <p>
          Сервер пока не нашёл расчёт. Повтор использует прежний идентификатор и
          проверяет соответствие исходному профилю.
        </p>
      )}
      {status?.calculation?.persistence === "pending_retry" && (
        <div>
          <Prediction answer={status.calculation.snapshot.prediction} compact />
          <p>Ответ вычислен. Повторное сохранение не вызывает модель заново.</p>
        </div>
      )}
      {error && (
        <p className="field-error" role="alert">
          {error}
        </p>
      )}
      {closing && (
        <Modal
          title="Завершить неподтверждённую попытку?"
          close={() => setClosing(false)}
        >
          <p>
            Результат мог сохраниться, даже если ответ не пришёл в браузер.
            Завершение попытки не удаляет его. Следующий расчёт может создать
            ещё один снимок.
          </p>
          <label className="migration-confirm">
            <input
              type="checkbox"
              checked={confirmed}
              onChange={(event) => setConfirmed(event.target.checked)}
            />
            Я проверил историю и хочу начать отдельную попытку
          </label>
          <button
            type="button"
            className="primary"
            disabled={!confirmed}
            onClick={forget}
          >
            Завершить попытку
          </button>
        </Modal>
      )}
    </section>
  );
}
