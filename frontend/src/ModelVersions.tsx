import type { Cohort, Input, Mode, Snapshot } from "./contracts";
import { Prediction, answerText } from "./Prediction";
import { delta, percent, magnitude } from "./presentation";
import "./versions.css";

const modes: Record<Mode, string> = {
  original: "Исходная",
  experimental: "Экспериментальная",
  both: "Сравнить обе",
};

export function ModelChooser({ cohort, input, change, disabled }: {
  cohort: Cohort;
  input: Input;
  change: (value: Input) => void;
  disabled: boolean;
}) {
  const versions = cohort.versions;
  const mode = input.model_mode ?? "original";
  const names = versions?.features ?? [];
  const used = names.filter((key) => String(input.values[key] ?? "").trim());
  const missing = names.filter((key) => !Object.hasOwn(input.values, key));
  const select = (value: Mode) => {
    const next = { ...input, revision: input.revision + 1 };
    if (value === "original") delete next.model_mode;
    else next.model_mode = value;
    change(next);
  };
  return (
    <section className="version-picker" aria-label="Выбор модели">
      <div className="version-head">
        <h2>Модель расчёта</h2>
        <span>Один профиль · {cohort.display_name}</span>
      </div>
      <div className="version-options" role="group" aria-label="Режим расчёта">
        {(Object.keys(modes) as Mode[]).map((value) => (
          <button type="button" key={value} aria-pressed={mode === value}
            disabled={disabled || (value !== "original" && !names.length)}
            onClick={() => select(value)}>
            {modes[value]}
          </button>
        ))}
      </div>
      <div className="version-info" aria-live="polite">
        {mode !== "experimental" && <p>CatBoost · {cohort.feature_count} полей</p>}
        {mode !== "original" && versions && names.length > 0 && (
          <p>{versions.name} · заполнено {used.length} из {names.length}</p>
        )}
      </div>
      {versions?.unavailable && <p role="status">{versions.unavailable}</p>}
      {versions && names.length > 0 && mode !== "original" && (
        <>
          <p>{mode === "both"
            ? "Обе версии получат один профиль. Экспериментальная использует только отмеченные поля."
            : "Остальные поля сохранятся в профиле и не повлияют на ответ."}</p>
          {used.length === 0 && <p className="field-error">Заполните хотя бы одно поле экспериментальной модели.</p>}
          {missing.length > 0 && <button className="text-link" type="button" disabled={disabled}
            onClick={() => change({ ...input, revision: input.revision + 1,
              values: { ...input.values, ...Object.fromEntries(missing.map(k => [k, ""])) } })}>
            Добавить недостающие поля модели ({missing.length}) +
          </button>}
        </>
      )}
      {versions && <details>
        <summary>О версиях и качестве моделей</summary>
        <div className="version-meta">
          <div>
            <b>CatBoost · {cohort.feature_count} полей</b>
            <p>{versions.historical ?? "Оценка недоступна"}</p>
            <p>Исторический результат. Состав тестовой выборки неизвестен.</p>
            {cohort.model_id && <code>{cohort.model_id.slice(0, 12)}</code>}
          </div>
          <div>
            <b>{versions.name}{names.length ? ` · ${names.length} полей` : ""}</b>
            <p>{versions.evaluation}</p>
            <p>Среднее по трём разбиениям для процедуры подбора. Отдельной проверки итоговой версии нет.</p>
            <code>{versions.id.slice(0, 12)}</code>
          </div>
        </div>
        <p>Оценки получены разными способами. Сравнивать их напрямую нельзя. {versions.note}</p>
        {!!names.length && <details>
          <summary>Входы экспериментальной модели ({names.length})</summary>
          <ul>{names.map(name => <li key={name}>{name}</li>)}</ul>
        </details>}
      </details>}
    </section>
  );
}

export function versionTitle(snapshot: Snapshot) {
  if (snapshot.input.model_mode === "both") return "Сравнение моделей";
  return snapshot.experiment?.name ?? "CatBoost";
}

export function shortAnswer(snapshot: Snapshot) {
  return answerText(snapshot.prediction) + (snapshot.input.model_mode === "both" && snapshot.experiment
    ? " / " + answerText(snapshot.experiment.prediction) : "");
}

function ModelDelta({ snapshot }: { snapshot: Snapshot }) {
  const a = snapshot.prediction, b = snapshot.experiment!.prediction;
  if (a.task === "regression" && b.task === "regression")
    return <strong>{delta(b.value - a.value)} балла SOFA</strong>;
  if (a.task === "classification" && b.task === "classification")
    return <strong>Класс 1 · {delta((b.positive_probability - a.positive_probability) * 100)} п. п.</strong>;
  if (a.task === "multiclass" && b.task === "multiclass")
    return <div className="version-deltas">{b.probabilities.map(p => {
      const first = a.probabilities.find(v => v.label === p.label);
      return first && <b key={p.label}>{p.label} · {delta((p.probability - first.probability) * 100)} п. п.</b>;
    })}</div>;
  return null;
}

export function ModelAnswers({ snapshot }: { snapshot: Snapshot }) {
  const exp = snapshot.experiment;
  if (!exp) return <Prediction answer={snapshot.prediction} compact />;
  const both = snapshot.input.model_mode === "both";
  const ref = snapshot.input.reference.sofa;
  return (
    <section className="version-answers" aria-label={versionTitle(snapshot)}>
      <div className={both ? "version-pair" : ""}>
        {both && <article>
          <span className="label">01 / ИСХОДНАЯ</span>
          <h3>CatBoost</h3>
          <p>Заполнено {snapshot.quality.filled_count} из {snapshot.quality.total_count}</p>
          <Prediction answer={snapshot.prediction} compact />
        </article>}
        <article>
          <span className="label">{both ? "02 / " : ""}ЭКСПЕРИМЕНТАЛЬНАЯ</span>
          <h3>{exp.name}</h3>
          <p>Использовано {exp.used.length} из {exp.total}</p>
          <Prediction answer={exp.prediction} compact />
          {both && ref != null && exp.prediction.task === "regression" &&
            <p>Относительно наблюдаемой SOFA {magnitude(ref)} · {delta(exp.prediction.value - ref)}</p>}
        </article>
      </div>
      {both && <div className="version-difference">
        <p>Экспериментальная минус исходная</p>
        <ModelDelta snapshot={snapshot} />
        {snapshot.prediction.task !== "regression" && exp.prediction.task !== "regression" &&
          <p>{snapshot.prediction.predicted_label === exp.prediction.predicted_label
            ? "Классы совпали." : "Модели выбрали разные классы."}
            {snapshot.prediction.task === "classification" && exp.prediction.task === "classification" &&
              ` Пороги — ${percent(snapshot.prediction.threshold)} и ${percent(exp.prediction.threshold)}.`}</p>}
        <p>Разница рассчитана до округления. Она не показывает, какая модель точнее.</p>
      </div>}
      <details>
        <summary>Поля, использованные экспериментальной моделью ({exp.used.length})</summary>
        <ul>{exp.used.map(name => <li key={name}>{name}</li>)}</ul>
        <code>{exp.id}</code>
      </details>
    </section>
  );
}
