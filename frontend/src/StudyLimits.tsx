import type { Input } from "./contracts";
import "./study-limits.css";
import studyLimits from "./studyLimits.json";

// Cohort-level findings from qa/SCIENTIFIC_REVIEW.md. Never use research
// benchmark scores as confidence estimates for an individual prediction.
export const findings: Record<Input["cohort"], { headline: string; evidence: string; meaning: string }> = studyLimits;

export function StudyLimits({ cohort, mode = "original", scenario = false }: {
  cohort: Input["cohort"];
  mode?: Input["model_mode"];
  scenario?: boolean;
}) {
  const finding = findings[cohort];
  if (!finding) return null;
  return (
    <details className="study-limits" key={cohort}>
      <summary>
        <span>Ограничения исследования</span>
        {finding.headline}
      </summary>
      <div>
        <p>{finding.evidence}</p>
        <p>{finding.meaning}</p>
        {scenario ? <p>Разница между сценариями показывает реакцию модели. Она не доказывает, что изменение показателя вызовет такой эффект у человека.</p>
          : mode === "both" ? <p>Даже если обе модели согласны, они могут ошибаться на одних и тех же примерах.</p>
          : mode === "experimental" ? <p>При подборе алгоритма проверяли несколько вариантов. Итоговую модель на новой независимой выборке ещё не проверяли.</p>
          : <p>Состав проверочной выборки CatBoost неизвестен. Переносимость результата на новые данные не подтверждена.</p>}
      </div>
    </details>
  );
}
