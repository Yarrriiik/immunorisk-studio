import type { Prediction as Answer } from "./contracts";
import { regressionScale } from "./logic";
import { number, magnitude, delta, percent, groupCode } from "./presentation";
export { number } from "./presentation";
function groupProbability(p: Extract<Answer, {task: "multiclass"}>) {
  return p.probabilities.find(entry => entry.label === p.predicted_label)?.probability;
}

export function answerText(p: Answer) {
  if (p.task === "regression") return `SOFA ${magnitude(p.value)}`;
  if (p.task === "classification")
    return `Резистентность · ${percent(p.positive_probability)} при пороге ${percent(p.threshold)} · класс ${p.predicted_label} (${p.predicted_label ? "да" : "нет"})`;
  const score = groupProbability(p);
  return `Группа ${groupCode(p.predicted_label)}${score == null ? "" : " · " + percent(score)}`;
}
function ProbabilityBar({
  label,
  probability,
  threshold,
}: {
  label: string;
  probability: number;
  threshold?: number;
}) {
  return (
    <div className="probability-row">
      <div>
        <span>{label}</span>
        <b>{percent(probability)}</b>
      </div>
      <div
        className="probability-track"
        role="meter"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={probability * 100}
        aria-valuetext={percent(probability)}
      >
        <span
          className="probability-fill"
          style={{ width: `${probability * 100}%` }}
        />
        {threshold !== undefined && (
          <span
            className="probability-threshold"
            style={{ left: `${threshold * 100}%` }}
          />
        )}
      </div>
    </div>
  );
}
export function Prediction({
  answer,
  compact = false,
}: {
  answer: Answer;
  compact?: boolean;
}) {
  if (answer.task === "regression")
    return (
      <div className="regression-answer">
        <div className={compact ? "compare-number" : "result-value"}>
          {magnitude(answer.value)}
        </div>
        <div className="result-unit">Прогноз в баллах SOFA</div>
        {!compact && <p className="field-note">SOFA отражает нарушения работы шести систем органов. Модель оценивает сумму баллов, поэтому прогноз может быть дробным.</p>}
      </div>
    );
  const groupScore = answer.task === "multiclass" ? groupProbability(answer) : undefined;
  const probabilities =
    answer.task === "classification"
      ? [
          { label: 0, probability: 1 - answer.positive_probability },
          { label: 1, probability: answer.positive_probability },
        ]
      : answer.probabilities;
  return (
    <div className="class-answer">
      <span className="label">
        {answer.task === "classification" ? "ВЕРОЯТНОСТЬ РЕЗИСТЕНТНОСТИ" : "ВЫБОР МОДЕЛИ"}
      </span>
      <div className={compact ? "compare-number" : "class-value"}>
        {answer.task === "classification"
          ? percent(answer.positive_probability)
          : `Группа ${groupCode(answer.predicted_label)}`}
      </div>
      <div className="result-unit">
        {answer.task === "classification" ? <>
          <span>{answer.predicted_label === 1 ? "Модель ожидает резистентность" : "Модель не ожидает резистентности"}</span>
          {" · класс "}{answer.predicted_label}
          <div>Порог для класса 1 — {percent(answer.threshold)}</div>
        </> : groupScore != null && <>Вероятность этой группы по оценке модели — {percent(groupScore)}</>}
      </div>
      <div className="probabilities">
        {probabilities.map((p) => (
          <ProbabilityBar
            key={`${typeof p.label}:${p.label}`}
            label={answer.task === "classification" ? `Класс ${p.label} · ${p.label === 1 ? "есть резистентность" : "нет резистентности"}` : `Группа ${groupCode(p.label)}`}
            probability={p.probability}
            threshold={answer.task === "classification" && p.label === 1 ? answer.threshold : undefined}
          />
        ))}
      </div>
      <p className="field-note">
        {answer.task === "classification"
          ? compact ? "Модель сравнивает вероятность с порогом до округления."
            : "Метка на полосе показывает порог. Если вероятность достигает порога, модель выбирает класс 1. Сравнение идёт до округления."
          : compact ? "Номер группы не указывает на тяжесть состояния."
            : "Модель выбрала группу с наибольшей вероятностью. Номер группы не указывает на тяжесть состояния. Медицинская расшифровка групп не подтверждена."}
      </p>
    </div>
  );
}
export function PairPlot({ before, after }: { before: Answer; after: Answer }) {
  if (before.task === "regression" && after.task === "regression") {
    const scale = regressionScale(before.value, after.value),
      difference = after.value - before.value;
    return (
      <section
        className="pair-plot comparison-outcome"
        aria-label="Разница ответов модели"
      >
        <div className="difference-heading">
          <span className="label">СЦЕНАРИЙ − ИСХОДНЫЙ</span>
          <strong>
            {delta(difference)} <small>баллы SOFA</small>
          </strong>
        </div>
        <p>
          {difference === 0
            ? "Ответ модели не изменился."
            : `В сценарии прогноз SOFA ${difference > 0 ? "выше" : "ниже"}. Разница рассчитана до округления.`}
        </p>
        <dl className="comparison-values">
          <div>
            <dt>01 / Исходный</dt>
            <dd>
              {magnitude(before.value)} <small>SOFA</small>
            </dd>
          </div>
          <div>
            <dt>02 / Сценарий</dt>
            <dd>
              {magnitude(after.value)} <small>SOFA</small>
            </dd>
          </div>
        </dl>
        <svg
          viewBox="0 0 600 150"
          role="img"
          aria-label={`Исходный ответ ${magnitude(before.value)}, сценарий ${magnitude(after.value)} SOFA`}
        >
          <line x1="60" y1="65" x2="540" y2="65" className="plot-axis" />
          <line
            x1={scale.x(before.value)}
            y1="65"
            x2={scale.x(after.value)}
            y2="65"
            className="plot-link"
          />
          <circle
            cx={scale.x(before.value)}
            cy="65"
            r="10"
            className="plot-baseline"
          />
          <circle
            cx={scale.x(after.value)}
            cy="65"
            r="5"
            className="plot-candidate"
          />
          <text x={scale.x(before.value)} y="30" textAnchor="middle">
            01 / {magnitude(before.value)}
          </text>
          <text x={scale.x(after.value)} y="102" textAnchor="middle">
            02 / {magnitude(after.value)}
          </text>
          <text x="60" y="140">
            {number(scale.lo)}
          </text>
          <text x="540" y="140" textAnchor="end">
            {number(scale.hi)}
          </text>
        </svg>
        <div className="plot-legend">
          <span>01 — исходный</span>
          <span>02 — сценарий</span>
        </div>
        <p className="field-note">
          Границы графика зависят от этих двух прогнозов. Они не задают медицинскую норму.
        </p>
      </section>
    );
  }
  if (before.task === "classification" && after.task === "classification")
    return (
      <section
        className="pair-plot comparison-outcome"
        aria-label="Разница вероятностей"
      >
        <div className="difference-heading">
          <span className="label">ВЕРОЯТНОСТЬ РЕЗИСТЕНТНОСТИ · СЦЕНАРИЙ − ИСХОДНЫЙ</span>
          <strong>
            {delta(
              (after.positive_probability - before.positive_probability) * 100,
            )}{" "}
            <small>п.п.</small>
          </strong>
        </div>
        <p>
          Класс {before.predicted_label} → класс {after.predicted_label} ·{" "}
          {before.predicted_label === after.predicted_label
            ? before.positive_probability === after.positive_probability
              ? "прогноз не изменился"
              : "вероятность изменилась, выбор модели остался прежним"
            : "модель выбрала другой класс"}
        </p>
        <div className="probability-comparison">
          <ProbabilityBar
            label="Исходный анализ"
            probability={before.positive_probability}
            threshold={before.threshold}
          />
          <ProbabilityBar
            label="Сценарий"
            probability={after.positive_probability}
            threshold={after.threshold}
          />
        </div>
        <p className="field-note">
          Отметки показывают пороги. В исходном расчёте — {percent(before.threshold)}, в сценарии — {percent(after.threshold)}.
          Разница выражена в процентных пунктах, до округления вероятностей.
        </p>
      </section>
    );
  if (before.task === "multiclass" && after.task === "multiclass") {
    const labels = [
      ...new Set(
        [...before.probabilities, ...after.probabilities].map(
          (pair) => pair.label,
        ),
      ),
    ];
    return (
      <section
        className="pair-plot comparison-outcome"
        aria-label="Сравнение распределений классов"
      >
        <span className="label">ВЕРОЯТНОСТИ ПО ГРУППАМ</span>
        <h3>
          Группа {groupCode(before.predicted_label)} → группа {groupCode(after.predicted_label)}
        </h3>
        <p>
          {before.predicted_label === after.predicted_label
            ? "Модель выбрала ту же группу."
            : "Модель выбрала другую группу."}
        </p>
        <div
          className="readout-scroll"
          tabIndex={0}
          role="region"
          aria-label="Таблица вероятностей классов"
        >
          <table className="readout-table">
            <caption>Разница вероятностей: сценарий − исходный, п.п.</caption>
            <thead>
              <tr>
                <th scope="col">Группа</th>
                <th scope="col">Исходный</th>
                <th scope="col">Сценарий</th>
                <th scope="col">Разница</th>
              </tr>
            </thead>
            <tbody>
              {labels.map((label) => {
                const a = before.probabilities.find(
                    (pair) => pair.label === label,
                  ),
                  b = after.probabilities.find((pair) => pair.label === label);
                return (
                  <tr key={`${typeof label}:${label}`}>
                    <th scope="row">{groupCode(label)}</th>
                    <td>{a ? percent(a.probability) : "Нет в снимке"}</td>
                    <td>{b ? percent(b.probability) : "Нет в снимке"}</td>
                    <td>
                      {a && b
                        ? `${delta((b.probability - a.probability) * 100)} п.п.`
                        : "—"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="field-note">
          Номера групп не указывают на тяжесть состояния.
          Разницу считаем в процентных пунктах (п.п.) до округления.
        </p>
      </section>
    );
  }
  return (
    <p role="status">Ответы разных типов нельзя сопоставить на одной шкале.</p>
  );
}
