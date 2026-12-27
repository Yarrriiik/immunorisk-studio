import type { Input } from "./contracts";
import "./study-limits.css";

// Cohort-level findings from qa/SCIENTIFIC_REVIEW.md. Never use research
// benchmark scores as confidence estimates for an individual prediction.
export const findings: Record<Input["cohort"], { headline: string; evidence: string; meaning: string }> = {
  ihd: {
    headline: "В данных мало случаев резистентности.",
    evidence: "При втором измерении резистентность отметили в 13 из 101 записи. В исследовании алгоритмы пропускали часть таких случаев.",
    meaning: "Низкая оценка не исключает резистентность. По проценту на экране нельзя судить о точности ответа для конкретного человека.",
  },
  il2_postcovid: {
    headline: "На выбор группы могут влиять пропуски в анализах.",
    evidence: "В исследовании группу удавалось частично определить даже по тому, какие поля заполнены. Из 59 записей только 6 относятся к группе 3.",
    meaning: "При проверке алгоритмы редко распознавали группу 3. Даже если модель выбрала другую группу, исключать группу 3 по этому ответу нельзя.",
  },
  sepsis: {
    headline: "Прогноз будущего ухудшения не проверяли.",
    evidence: "В выборке 55 записей с оценкой SOFA. Часть показателей, например креатинин и число тромбоцитов, входит и в саму шкалу.",
    meaning: "Мы не знаем, все ли анализы взяли до оценки SOFA. Поэтому результат стоит читать как оценку балла по имеющимся данным, без прогноза на конкретный срок.",
  },
  peritonitis: {
    headline: "Балл SOFA известен лишь для небольшой части записей.",
    evidence: "В исходной таблице SOFA указана в 50 из 696 записей. Неизвестно, насколько эти случаи похожи на остальные.",
    meaning: "Для остальных записей ошибку проверить нельзя. Кроме того, коды причин перитонита в таблице и её описании расходятся.",
  },
};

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
