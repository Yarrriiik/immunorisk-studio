import { useState } from "react";
import { indicatorMeaning, indicatorSearch } from "./indicators";
import type { Snapshot, Input } from "./contracts";
import { filled, changes } from "./logic";
import { delta, magnitude, valueText, targets, taskHelp } from "./presentation";

export function SourceReview({ snapshot }: { snapshot: Snapshot }) {
  const notes = snapshot.quality.issues?.filter(i => i.severity === "warning" && i.code === "source_review") ?? [];
  if (!notes.length) return null;
  return (
    <details className="snapshot-warnings source-review" open={notes.length === 1}>
      <summary>Сверьте с исходными данными · {notes.map(n => n.field).join(", ")}</summary>
      <ul>
        {notes.map((n, i) => <li key={i}>{notes.length > 1 && <b>{n.field}: </b>}{n.message}</li>)}
      </ul>
    </details>
  );
}

export function SnapshotSummary({ snapshot }: { snapshot: Snapshot }) {
  const reference = snapshot.input.reference.sofa,
    warnings = (snapshot.quality.issues ?? []).filter(
      (issue) => issue.severity === "warning" && issue.code !== "source_review",
    );
  const both = snapshot.input.model_mode === "both";
  const experiment = snapshot.input.model_mode === "experimental" ? snapshot.experiment : undefined;
  const count = snapshot.input.shared_only && snapshot.experiment
    ? snapshot.experiment.used.length : experiment?.used.length ?? snapshot.quality.filled_count;
  const total = experiment?.total ?? snapshot.quality.total_count;
  return (
    <section
      className="snapshot-summary"
      aria-label="Контекст сохранённого расчёта"
    >
      <dl className="snapshot-facts">
        <div>
          <dt>Что прогнозируем</dt>
          <dd>{targets[snapshot.prediction.task]}</dd>
        </div>
        <div>
          <dt>{both ? "Передано в CatBoost" : "Заполнено показателей"}</dt>
          <dd>
            {count}{" "}
            <small>из {total}</small>
          </dd>
        </div>
        <div>
          <dt>{both ? "Без значения в CatBoost" : "Не заполнено в схеме"}</dt>
          <dd>
            {total - count}
          </dd>
        </div>
      </dl>
      <p className="field-note">
        {count < total && "Неполный профиль. "}
        {snapshot.input.shared_only && "CatBoost получает только общие значения. "}
        По числу заполненных полей нельзя судить о точности прогноза.
      </p>
      <details className="reading-guide">
        <summary>{snapshot.prediction.task === "regression" ? "Как читать баллы SOFA" : "Как читать вероятности и классы"}</summary>
        <p>{taskHelp[snapshot.prediction.task]}</p>
        <p>{snapshot.prediction.task === "regression"
          ? "Сама шкала имеет диапазон от 0 до 24 баллов. Значение на экране рассчитала модель. Его можно сравнить с отдельно введённым наблюдаемым баллом."
          : "Проценты показывают вероятность по оценке модели. По ним нельзя определить, насколько точен конкретный прогноз. Разницу вероятностей измеряем в процентных пунктах (п. п.). Например, рост с 20% до 25% даёт +5 п. п."}</p>
        {snapshot.prediction.task === "multiclass" && (
          <p>Метки групп в исходной таблице — {snapshot.prediction.probabilities.map(p => p.label).join(", ")}.</p>
        )}
        <p>Поле в таблице — «{snapshot.model.target_col}».</p>
        <p>Версии на момент расчёта · {experiment?.name ?? "CatBoost"} {snapshot.model.id?.slice(0, 12)}
          {both && snapshot.experiment && ` · ${snapshot.experiment.name} ${snapshot.experiment.id.slice(0, 12)}`}</p>
      </details>
      {snapshot.prediction.task === "regression" && reference != null && (
        <div className="reference-comparison">
          <span>
            Наблюдаемая SOFA <b>{magnitude(reference)}</b>
          </span>
          <span>
            {snapshot.input.model_mode === "both" ? "CatBoost" : "Прогноз"} − наблюдаемая{" "}
            <b>{delta(snapshot.prediction.value - reference)}</b>
          </span>
          <p className="field-note">
            {snapshot.prediction.value === reference ? "Прогноз совпал с введённым баллом." :
              `Прогноз ${both ? "CatBoost " : ""}${snapshot.prediction.value > reference ? "выше" : "ниже"} введённого балла.`}{" "}
            Наблюдаемое значение служит только для сравнения и не влияет на прогноз.
          </p>
        </div>
      )}
      <SourceReview snapshot={snapshot} />
      {warnings.length > 0 && (
        <details className="snapshot-warnings">
          <summary>Примечания к входным данным · {warnings.length}</summary>
          <ul>
            {warnings.map((issue, index) => (
              <li key={index}>
                {issue.field && <b>{issue.field}: </b>}
                {issue.message}
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}
export function SavedInputs({
  values,
  units,
}: {
  values: Input["values"];
  units?: Record<string, string>;
}) {
  const [query, setQuery] = useState(""),
    [filter, setFilter] = useState<"all" | "filled" | "empty">("all"),
    [page, setPage] = useState(0);
  const match = indicatorSearch(query);
  const entries = Object.entries(values).filter(
    ([name, value]) =>
      match(name) &&
      (filter === "all" ||
        (filter === "filled"
          ? filled({ value }) > 0
          : filled({ value }) === 0)),
  );
  const pages = Math.max(1, Math.ceil(entries.length / 24)),
    index = Math.min(page, pages - 1);
  return (
    <section
      className="saved-inputs"
      aria-label="Показатели сохранённого снимка"
    >
      <h3>Входные показатели</h3>
      <p className="field-note">
        Здесь сохранены значения профиля после проверки формата. В профиле могут быть поля, которые модель не использовала.
      </p>
      <label className="search-field">
        <span className="sr-only">Найти показатель в снимке</span>
        <input
          type="search"
          value={query}
          placeholder="Название или расшифровка…"
          onChange={(event) => {
            setQuery(event.target.value);
            setPage(0);
          }}
        />
      </label>
      <div
        className="feature-filters"
        role="group"
        aria-label="Фильтр сохранённых показателей"
      >
        {(
          [
            ["all", "Все"],
            ["filled", "Со значением"],
            ["empty", "Пропуски"],
          ] as const
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            aria-pressed={filter === key}
            onClick={() => {
              setFilter(key);
              setPage(0);
            }}
          >
            {label}
          </button>
        ))}
      </div>
      <p className="field-note" role="status">
        Найдено: {entries.length}. На странице:{" "}
        {entries.slice(index * 24, (index + 1) * 24).length}.
      </p>
      {entries.length ? (
        <table className="readout-table input-readout">
          <caption className="sr-only">Сохранённые входные значения</caption>
          <thead>
            <tr>
              <th scope="col">Показатель</th>
              <th scope="col">Значение</th>
            </tr>
          </thead>
          <tbody>
            {entries
              .slice(index * 24, (index + 1) * 24)
              .map(([name, value]) => (
                <tr key={name}>
                  <th scope="row">{name}{units?.[name] && ` (${units[name]})`}
                    {indicatorMeaning(name) && <small className="indicator-meaning">{indicatorMeaning(name)}</small>}
                  </th>
                  <td>{valueText(value)}</td>
                </tr>
              ))}
          </tbody>
        </table>
      ) : (
        <p>Показателей по этому фильтру нет.</p>
      )}
      {pages > 1 && (
        <nav className="pagination" aria-label="Страницы сохранённого входа">
          <button
            className="secondary"
            disabled={index === 0}
            onClick={() => setPage(index - 1)}
          >
            Назад
          </button>
          <span>
            {index + 1} / {pages}
          </span>
          <button
            className="secondary"
            disabled={index === pages - 1}
            onClick={() => setPage(index + 1)}
          >
            Далее
          </button>
        </nav>
      )}
    </section>
  );
}
export function InputChanges({
  before,
  after,
  normalized,
  names,
  units,
}: {
  units?: Record<string, string>;
  before: Input["values"];
  after: Input["values"];
  normalized: boolean;
  names?: string[];
}) {
  const [expanded, setExpanded] = useState(false);
  const changed = names ?? changes(before, after),
    visible = expanded ? changed : changed.slice(0, 12);
  return (
    <section className="input-changes" aria-label="Изменённые показатели">
      <div className="section-heading">
        <h3>Изменения показателей</h3>
        <span>{changed.length}</span>
      </div>
      <p className="field-note">
        {normalized
          ? "Сравниваем профили после проверки формата. Разница — новое значение минус исходное."
          : "Правки формы до пересчёта. Числовой формат будет проверен при расчёте."}
      </p>
      {changed.length === 0 ? (
        <p>Изменений показателей нет.</p>
      ) : (
        <>
          <div
            className="readout-scroll"
            tabIndex={0}
            role="region"
            aria-label="Таблица изменений входа"
          >
            <table className="readout-table">
              <caption className="sr-only">Изменённые входные значения</caption>
              <thead>
                <tr>
                  <th scope="col">Показатель</th>
                  <th scope="col">Было</th>
                  <th scope="col">Стало</th>
                  <th scope="col">Разница</th>
                </tr>
              </thead>
              <tbody>
                {visible.map((name) => {
                  const a = before[name],
                    b = after[name];
                  return (
                    <tr key={name}>
                      <th scope="row">{name}{units?.[name] && ` (${units[name]})`}</th>
                      <td>{valueText(a, Object.hasOwn(before, name))}</td>
                      <td>{valueText(b, Object.hasOwn(after, name))}</td>
                      <td>
                        {typeof a === "number" && typeof b === "number"
                          ? delta(b - a)
                          : "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {changed.length > 12 && (
            <button
              className="text-link"
              onClick={() => setExpanded(!expanded)}
            >
              {expanded
                ? "Свернуть список"
                : `Показать все изменения (${changed.length})`}
            </button>
          )}
        </>
      )}
    </section>
  );
}
