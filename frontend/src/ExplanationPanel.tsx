import { useState } from "react";
import { indicatorMeaning, indicatorSearch } from "./indicators";
import type { Explanation, Prediction, Snapshot } from "./contracts";
import { delta, magnitude, valueText, groupCode } from "./presentation";
import "./explanations.css";

const methods = {
  shap: "SHAP · базовый ответ CatBoost и вклады отдельных полей",
  path: "ExtraTrees · средние изменения прогноза по пути от корня до листа",
  linear: "Линейная модель · свободный член и вклады после стандартизации",
};

type View = { name: string; answer: Prediction; explanation?: Explanation; used: string[] };

export function ExplanationPanel({ snapshot }: { snapshot: Snapshot }) {
  const [index, setIndex] = useState(0);
  const versions: View[] = [];
  if (snapshot.input.model_mode !== "experimental") {
    versions.push({ name: "CatBoost", answer: snapshot.prediction, explanation: snapshot.explanation,
      used: snapshot.input.shared_only ? snapshot.experiment!.used : snapshot.quality.filled_feature_names });
  }
  if (snapshot.experiment) {
    const exp = snapshot.experiment;
    versions.push({ name: exp.name, answer: exp.prediction, explanation: exp.explanation, used: exp.used });
  }
  const view = versions[index] ?? versions[0];
  return (
    <section className="explain" aria-label="Объяснение прогноза">
      <div className="explain-head">
        <h2>Что повлияло на прогноз</h2>
        {versions.length > 1 && <div role="group" aria-label="Объяснить ответ" className="scope-control">
          {versions.map((v, i) => <button key={v.name} type="button" aria-pressed={i === index}
            onClick={() => setIndex(i)}>{v.name}</button>)}
        </div>}
      </div>
      {view?.explanation
        ? <Contributions key={view.name} snapshot={snapshot} view={view} explanation={view.explanation} />
        : <p>Для этого снимка нет проверенного объяснения. Можно рассчитать копию профиля.</p>}
    </section>
  );
}

function Contributions({ snapshot, view, explanation: e }: {
  snapshot: Snapshot; view: View; explanation: Explanation;
}) {
  const [filter, setFilter] = useState("all");
  const [expanded, setExpanded] = useState(false);
  const [query, setQuery] = useState("");
  const used = new Set(view.used);
  const sorted = Object.entries(e.contributions).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const peak = Math.abs(sorted[0]?.[1]) || 1;
  const match = indicatorSearch(query);
  const rows = sorted.filter(([name]) =>
    (filter === "all" || (filter === "filled") === used.has(name)) &&
    match(name));
  const visible = expanded ? rows : rows.slice(0, 5);
  const missing = sorted.filter(([name]) => !used.has(name));
  const sum = (items: typeof rows) => items.reduce((total, [, v]) => total + v, 0);
  const clipping = view.answer.task === "regression" && Math.abs(e.score - view.answer.value) > 1e-7;
  return (
    <>
      <p>База — начальная оценка модели. Плюс повышает её, минус снижает.{" "}
        {e.label === null ? "Вклады указаны в баллах SOFA." :
          `Показана внутренняя оценка для ${view.answer.task === "multiclass" ? "группы " + groupCode(e.label) : "класса " + e.label} до перевода в вероятность. Это не проценты.`}</p>
      <div className="score-strip">
        <div>База<b>{magnitude(e.base)}</b></div>
        <div>Сумма вкладов<b>{delta(sum(sorted))}</b></div>
        <div>{e.label === null ? "Оценка модели" : "До перевода в проценты"}<b>{magnitude(e.score)}</b></div>
      </div>
      {clipping && <p>Итоговый прогноз ограничен диапазоном 0–24 балла.</p>}
      <details className="reading-guide">
        <summary>Как получилась оценка?</summary>
        <p>{methods[e.method]}.</p>
        <p>К базе прибавляем все вклады с учётом знака, включая скрытые фильтром. Округляем только для показа. Длина полосы показывает величину вклада по сравнению с самым большим по модулю.</p>
        <p>Пропуск тоже может влиять на оценку. Вклады объясняют этот расчёт и не показывают эффект лечения.</p>
      </details>
      <div className="effect-tools">
        <div role="group" aria-label="Фильтр вкладов" className="scope-control">
          {[["all", "Все вклады"], ["filled", "С данными"], ["missing", "Без данных"]].map(([key, title]) =>
            <button type="button" key={key} aria-pressed={filter === key}
              onClick={() => { setFilter(key); setExpanded(false); }}>{title}</button>)}
        </div>
        <input type="search" aria-label="Найти вклад показателя" placeholder="Поиск по названию…"
          value={query} onChange={event => { setQuery(event.target.value); setExpanded(false); }} />
      </div>
      <p>{rows.length ? `Показано ${visible.length} из ${rows.length} по величине вклада` :
        "Нет совпадений. Измените поиск или фильтр вкладов."}</p>
      <ol className="effect-list">
        {visible.map(([name, value]) => {
          const raw = snapshot.input.values[name];
          const width = Math.abs(value) / peak * 50;
          return <li key={name}>
            <div>{name}{indicatorMeaning(name) && <small>{indicatorMeaning(name)}</small>}
              <small>{used.has(name)
              ? `${valueText(raw)} ${snapshot.quality.units?.[name] ?? ""}`
              : raw == null ? "Пропуск" : "Исключено из сравнения"}</small></div>
            <div aria-hidden="true" className="effect-track">
              <i style={{ left: (value < 0 ? 50 - width : 50) + "%", width: width + "%" }}
                className={value < 0 ? "negative" : ""} />
            </div>
            <b>{delta(value)}</b>
          </li>;
        })}
      </ol>
      {rows.length > 5 && <button className="text-link" type="button" onClick={() => setExpanded(!expanded)}>
        {expanded ? "Свернуть до пяти" : `Показать все вклады (${rows.length})`}
      </button>}
      {missing.length > 0 && <p>Поля без данных ({missing.length}) дали в сумме {delta(sum(missing))}.
        {e.method === "shap" ? " CatBoost учитывает пропуски." :
          " Для пропущенных числовых значений использованы медианы обучения."}</p>}
    </>
  );
}
