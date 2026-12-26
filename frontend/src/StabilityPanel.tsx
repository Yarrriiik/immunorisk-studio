import type { Prediction, Snapshot, StabilityReport } from "./contracts";
import { magnitude, percent, valueText, groupCode } from "./presentation";
import "./stability.css";

function title(report: StabilityReport, snapshot: Snapshot) {
  return report.source === "original" ? "CatBoost" : snapshot.experiment!.name;
}

function change(amount: number, answer: Prediction) {
  if (answer.task !== "regression") return magnitude(amount * 100) + " п. п.";
  const plural = new Intl.PluralRules("ru-RU", {maximumFractionDigits: 2}).select(amount);
  const unit = plural === "one" ? "балл" : plural === "many" ? "баллов" : "балла";
  return `${magnitude(amount)} ${unit} SOFA`;
}

function summary(report: StabilityReport, answer: Prediction) {
  if (report.status === "unavailable") return "Проверка недоступна";
  if (report.status === "insufficient" || report.max_shift === null) return "Недостаточно данных";
  const count = report.omissions + report.variations;
  const metric = answer.task === "multiclass"
    ? `вероятности группы ${groupCode(answer.predicted_label)}`
    : answer.task === "classification" ? "вероятности резистентности" : "прогноза";
  const classes = answer.task === "regression" ? "" : answer.task === "multiclass"
    ? report.flips ? `Проверок со сменой группы — ${report.flips} из ${count}. ` : "Группа сохранилась. "
    : report.flips
    ? `Проверок со сменой класса — ${report.flips} из ${count}. ` : "Класс сохранился. ";
  return classes + (report.max_shift <= 1e-12
    ? "Оценка не изменилась"
    : `Максимальное изменение ${metric} — ${change(report.max_shift, answer)}`);
}

function exampleLabel(snapshot: Snapshot, fields: string[], value: number | null) {
  const key = fields[0];
  const name = key === "лет" || key === "age" ? "Возраст" : key === "sex" ? "Пол" : key;
  if (value === null) return `Без поля «${name}»`;
  const unit = snapshot.quality.units?.[key];
  return `${name}${unit ? " (" + unit + ")" : ""} — с ${valueText(snapshot.input.values[key])} до ${valueText(Number(value.toPrecision(12)))}`;
}

function measure(answer: Prediction, label?: string | number) {
  if (answer.task === "regression") return magnitude(answer.value);
  if (answer.task === "classification") return percent(answer.positive_probability);
  return percent(answer.probabilities.find(p => p.label === label)!.probability);
}

function agreement(snapshot: Snapshot) {
  if (snapshot.input.model_mode !== "both" || !snapshot.experiment) return null;
  const cat = snapshot.input.shared_only ? snapshot.prediction : snapshot.other_scope;
  const exp = snapshot.experiment.prediction;
  if (!cat || cat.task !== exp.task) return null;
  if (cat.task === "regression" && exp.task === "regression") {
    return "На общих полях разница между моделями — " + change(Math.abs(cat.value - exp.value), cat);
  }
  if (cat.task !== "regression" && exp.task !== "regression") {
    const same = cat.predicted_label === exp.predicted_label;
    if (cat.task === "multiclass") {
      return same ? `На общих полях обе модели выбрали группу ${groupCode(cat.predicted_label)}`
        : `На общих полях группы различаются. CatBoost — ${groupCode(cat.predicted_label)}, ${snapshot.experiment.name} — ${groupCode(exp.predicted_label)}`;
    }
    return same ? "На общих полях обе модели выбрали класс " + cat.predicted_label
      : `На общих полях классы различаются. CatBoost — ${cat.predicted_label}, ${snapshot.experiment.name} — ${exp.predicted_label}`;
  }
  return null;
}

function ModelCheck({ report, snapshot }: { report: StabilityReport; snapshot: Snapshot }) {
  const answer = report.source === "original" ? snapshot.prediction : snapshot.experiment!.prediction;
  const label = answer.task === "multiclass" ? answer.predicted_label : undefined;
  return (
    <section className="stability-model">
      {snapshot.stability!.length > 1 && <h4>{title(report, snapshot)}</h4>}
      {report.status === "unavailable" ? <p>Проверку выполнить не удалось. Сам прогноз сохранён в расчёте.</p>
      : report.status === "insufficient" ? <p>Добавьте ещё один показатель. После пропуска должно остаться достаточно данных для расчёта.</p>
      : <>
        <p>Проверок с пропуском — {report.omissions}. С изменением числа — {report.variations}.
          {report.omissions === 0 && " Для проверки пропуска нужно больше полей."}
          {answer.task === "classification" && ` Смотрим вероятность класса 1. Порог — ${percent(answer.threshold)}.`}
          {answer.task === "multiclass" && ` Отслеживаем вероятность группы ${groupCode(answer.predicted_label)}, даже если модель выбрала другую группу.`}
        </p>
        {report.examples.map(({ fields, value, prediction, flipped }, i) => (
          <div className="stability-case" key={i}>
            <span>{exampleLabel(snapshot, fields, value)}</span>
            <strong>{measure(answer, label)} → {measure(prediction, label)}
              {answer.task === "regression" && " SOFA"}
              {flipped && prediction.task !== "regression" && answer.task !== "regression" &&
                <small>{answer.task === "multiclass"
                  ? `Группа ${groupCode(answer.predicted_label)} → ${groupCode(prediction.predicted_label)}`
                  : `Класс ${answer.predicted_label} → ${prediction.predicted_label}`}</small>}
            </strong>
          </div>
        ))}
      </>}
    </section>
  );
}

export function StabilityPanel({ snapshot }: { snapshot: Snapshot }) {
  if (!snapshot.stability?.length) return null;
  const comparison = agreement(snapshot);
  const tested = snapshot.stability.some(r => r.status === "ready");
  return (
    <details className="stability">
      <summary>
        <span className="stability-heading">Устойчивость прогноза</span>
        {snapshot.stability.map(r => <span className="stability-summary" key={r.source}>
          <b>{title(r, snapshot)}</b>
          <span>{summary(r, r.source === "original" ? snapshot.prediction : snapshot.experiment!.prediction)}</span>
        </span>)}
        {comparison && <span className="stability-comparison">{comparison}</span>}
      </summary>
      {tested && <p>По очереди пропускаем по одному показателю. Для чисел с известной шкалой также пробуем ±10%, для целых — шаг в единицу. Дубли меняем вместе. Ниже показаны самые заметные изменения.</p>}
      {snapshot.stability.map(report => <ModelCheck key={report.source} report={report} snapshot={snapshot} />)}
      {tested && <p>{snapshot.prediction.task !== "regression" && "П. п. — процентные пункты. "}
        Проверки не меняют исходные данные. Устойчивый ответ тоже может быть ошибочным.</p>}
    </details>
  );
}
