import type { Cohort, Input, Mode, Snapshot } from "./contracts";
import { Prediction, answerText } from "./Prediction";
import { delta, percent, magnitude, metricHelp } from "./presentation";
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
    if (value !== "both") delete next.shared_only;
    change(next);
  };
  const scope = (shared: boolean) => {
    const next = { ...input, revision: input.revision + 1 };
    if (shared) next.shared_only = true;
    else delete next.shared_only;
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
      {names.length > 0 && mode === "original" &&
        <p>Для первого расчёта подойдёт CatBoost. Выберите «Сравнить обе», чтобы проверить ответ другого алгоритма на этом профиле.</p>}
      {versions?.unavailable && <p role="status">{versions.unavailable}</p>}
      {versions && names.length > 0 && mode !== "original" && (
        <>
          {mode === "both" && (
            <div role="group" aria-label="Поля для сравнения" className="scope-control">
              <button type="button" disabled={disabled} aria-pressed={!input.shared_only}
                onClick={() => scope(false)}>Все доступные поля</button>
              <button type="button" disabled={disabled} aria-pressed={!!input.shared_only}
                onClick={() => scope(true)}>Только общие поля</button>
            </div>
          )}
          <p>{mode === "both"
            ? input.shared_only
              ? `Обе модели получат одинаковые значения (${used.length}). Остальные поля сохранятся в профиле. У CatBoost они будут пропусками.`
              : "Модели используют разные наборы полей. Выберите «Только общие поля», чтобы обе получили одни и те же значения."
            : "Эта версия использует часть полей. Остальные сохранятся в профиле и не повлияют на ответ."}</p>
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
        <p>Экспериментальная версия решает ту же задачу другим алгоритмом на отобранных полях. Так можно проверить, как меняется прогноз. Преимущество этой версии пока не доказано.</p>
        <p>{metricHelp[cohort.task]}</p>
        <div className="version-meta">
          <div>
            <b>CatBoost · {cohort.feature_count} полей</b>
            <p>{versions.historical ?? "Оценка недоступна"}</p>
            {versions.historical && <p>Оценка из старого отчёта. Точный состав проверочной выборки неизвестен.</p>}
            {cohort.model_id && <code>Версия {cohort.model_id.slice(0, 12)}</code>}
          </div>
          <div>
            <b>{versions.name}{names.length ? ` · ${names.length} полей` : ""}</b>
            <p>{versions.evaluation}</p>
            <p>Среднее по трём проверкам при подборе модели. Итоговую версию отдельно не проверяли.</p>
            <code>Версия {versions.id.slice(0, 12)}</code>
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
  if (snapshot.input.model_mode === "both") return snapshot.input.shared_only ? "Сравнение · общие поля" : "Сравнение моделей";
  return snapshot.experiment ? `Экспериментальная · ${snapshot.experiment.name}` : "Исходная · CatBoost";
}

export function shortAnswer(snapshot: Snapshot) {
  const first = answerText(snapshot.prediction);
  if (snapshot.input.model_mode !== "both" || !snapshot.experiment) return first;
  return `CatBoost · ${first} / ${snapshot.experiment.name} · ${answerText(snapshot.experiment.prediction)}`;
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
      return first && <b key={`${typeof p.label}:${p.label}`}>Класс {p.label} · {delta((p.probability - first.probability) * 100)} п. п.</b>;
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
      {both && <p className="comparison-scope">{snapshot.input.shared_only ? "Только общие поля" : "Все доступные поля"}</p>}
      <div className={both ? "version-pair" : ""}>
        {both && <article>
          <span className="label">01 / ИСХОДНАЯ</span>
          <h3>CatBoost</h3>
          <p>Использовано {snapshot.input.shared_only ? exp.used.length : snapshot.quality.filled_count} из {snapshot.quality.total_count}</p>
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
        <p>{snapshot.prediction.task !== "regression" && "Разница вероятностей указана в процентных пунктах (п. п.). "}
          Разницу считаем до округления. Она не показывает, какая модель точнее.</p>
        <details>
          <summary>Почему ответы могут отличаться?</summary>
          <p>CatBoost и {exp.name} по-разному учитывают сочетания показателей и пропуски.
            {snapshot.input.shared_only
              ? " В этом расчёте обе версии получили одни и те же значения."
              : " В режиме «Все доступные поля» CatBoost также может учитывать дополнительные показатели."}
            {snapshot.prediction.task === "classification" && " Каждая версия сравнивает вероятность класса 1 со своим порогом."}</p>
        </details>
      </div>}
      {both && snapshot.other_scope && <ScopeCheck snapshot={snapshot} />}
      <details>
        <summary>Поля, использованные экспериментальной моделью ({exp.used.length})</summary>
        <ul>{exp.used.map(name => <li key={name}>{name}</li>)}</ul>
      </details>
    </section>
  );
}


function ScopeCheck({ snapshot }: { snapshot: Snapshot }) {
  const common = snapshot.experiment!.used;
  const extra = snapshot.quality.filled_feature_names.filter(k => !common.includes(k));
  const full = snapshot.input.shared_only ? snapshot.other_scope! : snapshot.prediction;
  const shared = snapshot.input.shared_only ? snapshot.prediction : snapshot.other_scope!;
  const show = (p: Snapshot["prediction"]) => p.task === "classification"
    ? `Класс ${p.predicted_label} · вероятность класса 1 — ${percent(p.positive_probability)}`
    : p.task === "multiclass"
      ? `Класс ${p.predicted_label} · ${percent(p.probabilities.find(v => v.label === p.predicted_label)!.probability)}`
      : answerText(p);
  return (
    <div className="scope-check">
      <h3>Как влияет состав данных</h3>
      {extra.length ? <>
        <p>Здесь оба ответа дал CatBoost. Во втором расчёте мы оставили только значения, доступные обеим моделям.</p>
        <div className="version-meta">
          <div>Все доступные · {snapshot.quality.filled_count}<b>{show(full)}</b></div>
          <div>Только общие · {common.length}<b>{show(shared)}</b></div>
        </div>
        <details>
          <summary>Дополнительные поля CatBoost ({extra.length})</summary>
          <ul>{extra.map(k => <li key={k}>{k}</li>)}</ul>
        </details>
      </> : <p>Все заполненные поля общие. Оба режима дают одинаковые результаты.</p>}
    </div>
  );
}
