import { useState } from "react";
import type { Cohort } from "./contracts";
import { Dock, Mark } from "./Scene";
export const kinds = {
  regression: "Регрессия SOFA",
  classification: "Класс резистентности",
  multiclass: "Многоклассовый ответ",
};
export function Landing({
  cohorts,
  index,
  select,
  open,
  method,
  paused,
  pause,
}: {
  cohorts: Cohort[];
  index: number;
  select: (i: number) => void;
  open: () => void;
  method: () => void;
  paused: boolean;
  pause: () => void;
}) {
  const [step, setStep] = useState(0),
    c = cohorts[index];
  if (!c)
    return (
      <section className="workspace">
        <h1>Подключаем студию…</h1>
        <p>Загружаем доступные направления.</p>
      </section>
    );
  return (
    <>
      <section className="living-hero">
        <div className="hero-overline">
          <span>ИССЛЕДОВАТЕЛЬСКИЙ АТЛАС</span>
          <span>ЧЕТЫРЕ НАПРАВЛЕНИЯ / ОДНА СРЕДА</span>
        </div>
        <h1 className="hero-wordmark" aria-label="Immunorisk">
          IMMUNO<span>RISK</span>
          <i>
            <Mark />
          </i>
        </h1>
        <div className="living-stage" data-composition={index}>
          <div className="stage-art">
            <Dock />
          </div>
          <div className="stage-label">
            <span className="live-dot" /> СТРУКТУРА ИССЛЕДОВАНИЯ{" "}
            <span>0{index + 1} / 04</span>
          </div>
          <div className="stage-copy">
            <h2>
              Исследуйте данные.
              <br />
              Сравнивайте
              <br />
              результаты.
            </h2>
            <p>
              От одного профиля —<br />к следующему вопросу.
            </p>
          </div>
          <div className="scene-coordinate">
            <span>{c.cohort.toUpperCase()}</span>
            <span>{kinds[c.task]}</span>
            <span>
              ПРИЗНАКИ В СХЕМЕ / <b>{c.feature_count}</b>
            </span>
          </div>
          <button
            className="portal-button"
            onClick={open}
            disabled={!c.available}
            aria-label={`Открыть студию — ${c.display_name}`}
          >
            <span className="portal-arrow" aria-hidden="true">
              ↗
            </span>
            <span>{c.available ? "Открыть студию" : "Модель недоступна"}</span>
          </button>
          <div className="stage-bottom">
            <span>АБСТРАКТНАЯ ГЕОМЕТРИЯ / НЕ МЕДИЦИНСКАЯ ШКАЛА</span>
            <button onClick={pause} aria-pressed={paused}>
              {paused ? "Продолжить движение" : "Остановить движение"} Ⅱ
            </button>
          </div>
        </div>
        <div
          className="cohort-selector"
          role="group"
          aria-label="Направление исследования"
        >
          {cohorts.map((item, i) => (
            <button
              key={item.cohort}
              onClick={() => select(i)}
              aria-pressed={index === i}
            >
              <span className="selector-index">0{i + 1}</span>
              <span>{item.cohort === "ihd" ? "ИБС" : item.display_name}</span>
              <span className="selector-arrow" aria-hidden="true">
                ↗
              </span>
            </button>
          ))}
        </div>
      </section>
      <section className="atlas-study">
        <span className="section-index">01 / НАПРАВЛЕНИЕ</span>
        <div className="study-grid">
          <div>
            <h2>{c.display_name}</h2>
            <span className="study-subtitle">
              Собственная схема.
              <br />
              Собственный тип ответа.
            </span>
          </div>
          <div>
            <p>
              {c.task === "regression"
                ? "Показатели профиля становятся входом для регрессии SOFA. Сохраните исходный ответ, измените данные в отдельном сценарии и сравните два состояния."
                : "Исследуйте ответ модели классификации. Сохраните распределение вероятностей и сравните его с отдельным сценарием."}
            </p>
            <button
              className="text-link"
              onClick={open}
              disabled={!c.available}
            >
              Открыть направление ↗
            </button>
          </div>
        </div>
      </section>
      <section className="live-example">
        <div className="example-heading">
          <div>
            <span className="section-index">02 / ПРОЙТИ ОДИН КЕЙС</span>
            <h2>
              От данных
              <br />к сравнению.
            </h2>
          </div>
          <p>
            Восемь синтетических профилей.
            <br />
            Результаты вычисляет ваша локальная модель.
          </p>
        </div>
        <div
          className="example-tabs"
          role="group"
          aria-label="Этап исследования"
        >
          {["Профиль", "Результат", "Сценарий"].map((name, i) => (
            <button
              key={name}
              onClick={() => setStep(i)}
              aria-pressed={step === i}
            >
              <span>0{i + 1}</span>
              {name}
              <span aria-hidden="true">{step === i ? "↗" : "+"}</span>
            </button>
          ))}
        </div>
        <div className="example-content" data-step={step}>
          <div className="example-explanation">
            <span className="label">
              {c.cohort.toUpperCase()} / 0{step + 1}
            </span>
            <h3>
              {
                [
                  "Собрать профиль.",
                  "Зафиксировать ответ.",
                  "Сравнить изменение.",
                ][step]
              }
            </h3>
            <p>
              {
                [
                  "Загрузите основной или расширенный синтетический пример. Каждый показатель связан с точным названием в схеме модели.",
                  "Расчёт сохраняет вход, ответ и идентификатор модели. Можно вернуться к этому снимку в истории.",
                  "Измените один или несколько входов. Новый ответ сравнивается с исходным; сохранение создаёт отдельную запись.",
                ][step]
              }
            </p>
            <span className="demo-badge">
              Синтетические данные · реальный инференс
            </span>
          </div>
          <div className="example-data">
            <div className="example-card is-active">
              <span className="label">
                {["ВХОД", "СНИМОК", "СРАВНЕНИЕ"][step]}
              </span>
              <div className="live-step-symbol" aria-hidden="true">
                {["{ x }", "ƒ(x)", "Δ x"][step]}
              </div>
              <p>
                {
                  [
                    "Точные названия · пропуски видимы",
                    "Вход + ответ + версия модели",
                    "Два состояния · один кейс",
                  ][step]
                }
              </p>
            </div>
          </div>
        </div>
        <button className="text-link" onClick={open}>
          Исследовать пример в студии ↗
        </button>
      </section>
      <section className="method-strip">
        <span className="section-index">03 / КОНТЕКСТ РАСЧЁТА</span>
        <h2>
          У каждого ответа
          <br />
          есть основание.
        </h2>
        <div className="method-flow">
          {[
            ["01", "Схема входов", "Название, тип и привязка поля."],
            ["02", "Модель", "Модель собственного направления."],
            ["03", "Расчёт", "Ответ и контекст выполнения."],
            ["04", "Снимок", "Данные, связанные с результатом."],
          ].map(([n, t, p]) => (
            <div key={n}>
              <span>{n}</span>
              <h3>{t}</h3>
              <p>{p}</p>
            </div>
          ))}
        </div>
        <div className="method-foot">
          <p>
            Учебный исследовательский проект.
            <br />
            Табличные модели CatBoost, локальное выполнение.
          </p>
          <button className="text-link" onClick={method}>
            Метод и ограничения ↗
          </button>
        </div>
      </section>
    </>
  );
}
