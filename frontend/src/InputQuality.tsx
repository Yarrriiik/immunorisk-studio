import type { InputReport, Input, Validation } from "./contracts";
import { valueText } from "./presentation";
import "./input-quality.css";

const basis = {
  catboost: "CatBoost ранжирует поля по среднему изменению прогноза при разбиениях в деревьях.",
  trees: "ExtraTrees ранжирует поля по среднему снижению неоднородности в деревьях.",
  coefficient: "Использованы модули стандартизованных коэффициентов. Для нескольких классов взято среднее, для категорий — сумма по кодам.",
};

export function InputQuality({ quality, input, edit, available }: {
  quality: Validation;
  input?: Input;
  edit?: (next: Input) => void;
  available?: string[];
}) {
  const reports = quality.reports;
  if (!reports?.length) return null;
  const missing = input && edit ? [...new Set(reports.flatMap(r => r.missing))]
    .filter(k => !Object.hasOwn(input.values, k) && (!input.shared_only || available?.includes(k))) : [];
  return <section className="input-quality" aria-label="Качество входных данных">
    <h2>Качество входных данных</h2>
    <p>Сравниваем введённые значения с данными исследования. Эта проверка не определяет точность прогноза или медицинскую норму.</p>
    {reports.some(r => r.approximate) && <p>В переносной версии границы округлены наружу. Небольшие отклонения могут остаться незамеченными. Поля с менее чем 10 наблюдениями и постоянные значения исключены из сверки.</p>}
    <details className="reading-guide">
      <summary>Как читать эти числа?</summary>
      <p>«Заполнено для модели» показывает, сколько полей модель получила из профиля. Отдельно считаем заполненные ведущие поля — до пяти самых важных для этой модели в целом.</p>
      <p>«Вне диапазона» учитывает только сверенные значения. Например, «2 из 5» означает, что два значения из пяти оказались вне проверяемого диапазона. Прочерк означает, что сравнить значения не удалось.</p>
    </details>
    <div className="quality-grid">
      {reports.map(r => <Report key={r.name} report={r} quality={quality} />)}
    </div>
    {!!missing.length && input && edit && <button className="text-link" type="button" onClick={() =>
      edit({ ...input, revision: input.revision + 1,
        values: { ...input.values, ...Object.fromEntries(missing.map(k => [k, ""])) } })}>
      Добавить пустые поля из списка ({missing.length}) +
    </button>}
  </section>;
}

function Report({report: r, quality}: {report: InputReport; quality: Validation}) {
  const checked = r.used - r.unchecked.length;
  const outside = [...r.below, ...r.above];
  const values = quality.normalized_input.values;
  const blocked = new Set(r.withheld);
  const known = r.priority.length - r.withheld.length - r.missing.length;
  return <article>
    <h3>{r.name}</h3>
    <div className="quality-metrics">
      <div>Заполнено для модели<b>{r.used} из {r.total}</b></div>
      <div>Из ведущих полей<b>{r.priority.length ? `${known} из ${r.priority.length}` : "—"}</b></div>
      <div>Вне диапазона<b>{checked ? outside.length + " из " + checked : "—"}</b></div>
    </div>
    {r.excluded > 0 && <p>Заполнено, но исключено режимом сравнения — {r.excluded}.</p>}
    {!!r.missing.length && <div className="quality-gaps">
      <strong>Пропуски среди ведущих полей</strong>
      <ul>{r.missing.map(k => <li key={k}>{k}</li>)}</ul>
    </div>}
    {r.withheld.length > 0 && <p>Вне общих полей — {r.withheld.join(", ")}.</p>}
    <details>
      <summary>Как выбраны ведущие поля</summary>
      <p>В отдельном расчёте сильнее могут влиять другие показатели.</p>
      <p>{basis[r.method]} Это не рекомендация по обследованию.</p>
      <ol>{r.priority.map(k => <li key={k}>{k} · {blocked.has(k) ? "вне сравнения" : r.missing.includes(k) ? "пропуск" : "заполнено"}</li>)}</ol>
    </details>
    {r.reference_rows === null
      ? <p>Диапазоны не проверены. Локальная таблица отсутствует или не прошла проверку.</p>
      : <>
        <p>{r.method === "catboost" ? "Размеченная часть исходной таблицы" : "Обучающая таблица модели"} · {r.reference_rows} строк.
          {r.method === "catboost" && " Точное разбиение на обучение и тест не сохранилось."}</p>
        {outside.length > 0 && <details className="quality-flags">
          <summary>{r.approximate ? "Вне округлённого диапазона" : "За пределами выборки"} ({outside.length})</summary>
          <p>Сверьте значения, единицы и исходную запись. Выход за диапазон сам по себе не означает ошибку.</p>
          <ul tabIndex={0} aria-label="Значения вне диапазона">{outside.map(k => <li key={k}><span>{k}</span>
            <b>{valueText(values[k])} {quality.units?.[k]} · {r.below.includes(k) ? "ниже" : "выше"}</b>
          </li>)}</ul>
        </details>}
        {checked > 0 && !outside.length && <p>Все сверенные значения в пределах {r.approximate ? "округлённого диапазона" : "выборки"}.</p>}
        {r.unchecked.length > 0 && <details>
          <summary>Без сравнения с диапазоном ({r.unchecked.length})</summary>
          <p>Категории, коды и поля без доступного диапазона не сравниваются.</p>
          <ul>{r.unchecked.map(k => <li key={k}>{k}</li>)}</ul>
        </details>}
      </>}
  </article>;
}
