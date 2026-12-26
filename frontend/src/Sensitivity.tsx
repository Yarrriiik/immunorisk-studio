import { useState } from "react";
import type { Analysis, Prediction } from "./contracts";
import { post, ApiError } from "./api";
import { magnitude, delta, valueText, percent, groupCode } from "./presentation";
import "./sensitivity.css";

type Sweep = {
  features: string[]; feature: string; linked: string[]; baseline: number;
  minimum: number | null; maximum: number | null; integer: boolean;
  points: { x: number; primary: Prediction; secondary: Prediction | null }[];
};

export function Sensitivity({ analysis, openScenario }: {
  analysis: Analysis;
  openScenario?: () => void;
}) {
  const [data, setData] = useState<Sweep>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [open, setOpen] = useState(false);
  const [bounds, setBounds] = useState(["", ""]);
  const snapshot = analysis.snapshot;
  const [low, high] = bounds.map(s => Number(s.trim().replace(",", ".")));
  const problems = [low, high].map((n, i) => {
    if (!data) return "";
    const field = i ? "«До»" : "«От»";
    if (!bounds[i].trim() || !Number.isFinite(n)) return field + " — введите число.";
    if (data.integer && !Number.isInteger(n)) return field + " — введите целое число.";
    if (data.minimum != null && n < data.minimum) return field + " — минимум " + data.minimum + ".";
    if (data.maximum != null && n > data.maximum) return field + " — максимум " + data.maximum + ".";
    if (i ? n < data.baseline : n > data.baseline)
      return field + " — включите в диапазон исходное значение " + valueText(data.baseline) + ".";
    if (low === high) return "Границы должны различаться.";
    return "";
  });
  const problem = problems.find(Boolean);
  async function load(feature?: string, custom = false) {
    if (custom && problem) return;
    setError("");
    setBusy(true);
    try {
      const result = await post<Sweep>("/analyses/" + analysis.id + "/sensitivity",
        custom ? { feature, low, high } : { feature });
      setData(result);
      setBounds([valueText(result.points[0].x), valueText(result.points.at(-1)!.x)]);
      setOpen(true);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Не удалось получить график. Проверьте соединение.");
    } finally { setBusy(false); }
  }
  const unit = data && snapshot.quality.units?.[data.feature];
  return <section className="sensitivity" aria-label="Чувствительность прогноза">
    <div className="explain-head">
      <h2>Как меняется прогноз</h2>
      <button className="text-link" type="button" disabled={busy} aria-expanded={open}
        onClick={() => data ? setOpen(!open) : load()}>{busy ? "Расчёт…" : open ? "Скрыть график" : "Показать график"}</button>
    </div>
    <p>Проверьте один показатель. Выбор точки не меняет запись в истории и не переносится в сценарий.</p>
    {error && !data && <p role="alert">{error}</p>}
    {open && data && <>
      <div className="sweep-controls">
        <label>Показатель{unit && ", " + unit}<select value={data.feature} disabled={busy} onChange={e => load(e.target.value)}>
          {data.features.map(k => <option key={k}>{k}</option>)}
        </select></label>
        {bounds.map((v, i) => <label key={i}>{i ? "До" : "От"}
          <input disabled={busy} inputMode={data.integer ? "numeric" : "decimal"} value={v}
            aria-invalid={!!problems[i]} aria-describedby="range-help"
            onChange={e => {
              setError("");
              setBounds(bounds.map((old,j) => i === j ? e.target.value : old));
            }} />
        </label>)}
        <button type="button" disabled={busy || !!problem} onClick={() => load(data.feature, true)}>Обновить график</button>
      </div>
      <p id="range-help">
        {(data.integer || data.minimum != null || data.maximum != null) &&
          <strong>{data.integer ? "Целые числа" : "Числа"}
            {data.minimum != null && " от " + valueText(data.minimum)}
            {data.maximum != null && " до " + valueText(data.maximum)}.{" "}</strong>}
        Исходное значение — {valueText(data.baseline)}.
        {data.linked.length > 0 && " Вместе меняется дублирующее поле «" + data.linked.join(", ") + "»."}
        {" "}«От» и «До» меняют только диапазон просмотра. Включите исходное значение. При смене показателя границы сбросятся.
        {" "}<button className="text-link" type="button" disabled={busy} onClick={() => load(data.feature)}>Сбросить диапазон</button></p>
      {(problem || error) && !busy && <p role="alert">
        {problem || error} Показан предыдущий график. Его диапазон — {valueText(data.points[0].x)}–{valueText(data.points.at(-1)!.x)}.
      </p>}
      {!problem && !error && !busy && (low !== data.points[0].x || high !== data.points.at(-1)!.x) &&
        <p role="status">Новые границы ещё не применены. Нажмите «Обновить график».</p>}
      {snapshot.input.model_mode === "both" && ![data.feature, ...data.linked].some(k => snapshot.experiment!.used.includes(k))
        && <p>Этот показатель использует только CatBoost. Ответ второй модели остаётся постоянным.</p>}
      <Graph key={JSON.stringify([data.feature, data.points[0].x, data.points.at(-1)!.x])}
        data={data} analysis={analysis} />
      {openScenario && <div className="scenario-link">
        <p>Для нескольких изменений или сохранения откройте сценарий. Он начнётся с данных сохранённого расчёта.</p>
        <button type="button" className="text-link" onClick={() => openScenario()}>Открыть форму сценария ↗</button>
      </div>}
    </>}
  </section>;
}

function score(pred: Prediction, label: string) {
  if (pred.task === "regression") return pred.value;
  if (pred.task === "classification") return pred.positive_probability * 100;
  return pred.probabilities.find(p => String(p.label) === label)!.probability * 100;
}

function decision(p: Prediction) {
  if (p.task === "regression") return null;
  return <div className="point-decision">{p.task === "classification"
    ? `Класс ${p.predicted_label} · порог ${percent(p.threshold)}`
    : `Выбор модели — группа ${groupCode(p.predicted_label)}`}</div>;
}

function Graph({data, analysis}: {data: Sweep; analysis: Analysis}) {
  const { points, baseline, feature } = data;
  const { prediction, experiment, input, quality } = analysis.snapshot;
  const ref = points.findIndex(p => p.x === baseline);
  const [index, select] = useState(ref);
  const [label, setLabel] = useState(prediction.task === "multiclass" ? String(prediction.predicted_label) : "1");
  const regression = prediction.task === "regression";
  const fmt = (y: number) => regression ? magnitude(y) : percent(y / 100);
  const metric = prediction.task === "multiclass"
    ? `Вероятность группы ${groupCode(label)}`
    : "Вероятность резистентности";
  const series = [{ name: input.model_mode === "experimental" ? experiment!.name : "CatBoost",
    values: points.map(p => score(p.primary, label)) }];
  if (points[0].secondary) series.push({name: experiment!.name, values: points.map(p => score(p.secondary!, label))});
  const flat = series.filter(s => s.values.every(v => v === s.values[ref]));
  const all = series.flatMap(s => s.values);
  const lo = Math.min(...all), hi = Math.max(...all);
  const pad = Math.max((hi - lo) * .12, regression ? .05 : .1);
  const bottom = regression ? lo - pad : Math.max(0, lo - pad);
  const top = regression ? hi + pad : Math.min(100, hi + pad);
  const x = (i: number) => 100 * (points[i].x - points[0].x) / (points.at(-1)!.x - points[0].x);
  const y = (v: number) => 100 * (top - v) / (top - bottom);
  function pick(e: React.PointerEvent<HTMLDivElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    const pos = (e.clientX - rect.left) / rect.width * 100;
    select(points.reduce((best, _, i) => Math.abs(x(i)-pos) < Math.abs(x(best)-pos) ? i : best, 0));
  }
  const unit = quality.units?.[feature] ?? "";
  const axis = unit ? feature + ", " + unit : feature;
  return <>
    <div className="explain-head">
      <h3>{regression ? "Прогноз SOFA для выбранной точки, баллы" : metric + " в выбранной точке, %"}</h3>
      {prediction.task === "multiclass" && <label>Группа <select value={label} onChange={e => setLabel(e.target.value)}>
        {prediction.probabilities.map(p => <option key={p.label} value={p.label}>{groupCode(p.label)}</option>)}</select></label>}
    </div>
    <p>Выберите точку нажатием или стрелками на ползунке. Ответ обновится сразу.
      {prediction.task === "multiclass" && " Линия показывает вероятность выбранной группы, даже когда лидирует другая."}
      {prediction.task === "classification" && " Класс 1 означает резистентность."}</p>
    <div className="score-strip" aria-live="polite" aria-atomic="true">
      <div>{axis}<b>{valueText(points[index].x)}</b>{index === ref ? "Исходная точка" : "Выбрано"}</div>
      {series.map((s, j) => <div key={s.name}><span className={"legend line" + j}>{s.name}</span>
        <b>{fmt(s.values[index])}</b>Было {fmt(s.values[ref])} · Δ {delta(s.values[index] - s.values[ref])}{!regression && " п. п."}
        {decision(j === 0 ? points[index].primary : points[index].secondary!)}
      </div>)}
    </div>
    {flat.length > 0 && <p className="flat-note">
      {flat.length === 2
        ? `У обеих моделей ${regression ? "прогноз" : "вероятность выбранного класса"} не меняется в проверенных точках.`
        : `${flat[0].name} даёт ${fmt(flat[0].values[ref])} во всех точках этого графика.`}
      {" "}Попробуйте другой показатель.
    </p>}
    <div className="sweep-plot" aria-hidden="true"
      onPointerDown={e => {
        if (!e.isPrimary || e.button !== 0) return;
        e.currentTarget.setPointerCapture(e.pointerId);
        pick(e);
      }}
      onPointerMove={e => {
        if ((e.buttons & 1) && e.currentTarget.hasPointerCapture(e.pointerId)) pick(e);
      }}>
      {[0,1,2,3,4].map(t => <div className="gridline" key={t} style={{top:t*25+"%"}}>
        <span>{fmt(top - (top-bottom)*t/4)}</span></div>)}
      <svg viewBox="0 0 100 100" preserveAspectRatio="none">
        <path d={"M"+x(ref)+" 0v100"} stroke="currentColor" strokeDasharray="4 4" vectorEffect="non-scaling-stroke"/>
        <path d={"M"+x(index)+" 0v100"} stroke="currentColor" vectorEffect="non-scaling-stroke"/>
        {series.map((s,j) => <polyline key={j} className={"line"+j} vectorEffect="non-scaling-stroke"
          points={s.values.map((v,i)=>x(i)+","+y(v)).join(" ")} />)}
      </svg>
      {series.map((s,j) => s.values.map((v,i) =>
        <i key={j+"-"+i} className={"line"+j+(i === index ? " selected" : "")}
          style={{left:x(i)+"%",top:y(v)+"%"}} />))}
    </div>
    <div className="sweep-axis"><span>{valueText(points[0].x)}</span><span>{axis}</span><span>{valueText(points.at(-1)!.x)}</span></div>
    <input type="range" min={0} max={points.length-1} value={index} aria-label="Точка на графике"
      aria-valuetext={`${feature} ${valueText(points[index].x)} ${unit}`.trim()} onChange={e => select(Number(e.target.value))} />
    <p>Пунктир — значение из сохранённого расчёта. Δ — разница между выбранной и исходной точками {regression ? "в баллах SOFA" : "в процентных пунктах (п. п.)"}.</p>
    <button className="text-link" type="button" disabled={index === ref} onClick={() => select(ref)}>Вернуться к исходной точке</button>
    <details><summary>Все точки графика ({points.length})</summary>
      <table>
        <caption>{regression ? "Прогноз в баллах SOFA" : `${metric}, %`}</caption>
        <thead><tr><th scope="col">{axis}</th>{series.map(s => <th scope="col" key={s.name}>{s.name}</th>)}</tr></thead>
        <tbody>{points.map((p,i) => <tr key={i} className={i===ref ? "baseline" : ""}>
          <td>{valueText(p.x)}{i === ref && " (исходное)"}</td>{series.map(s => <td key={s.name}>{fmt(s.values[i])}</td>)}
        </tr>)}</tbody></table>
    </details>
  </>;
}
