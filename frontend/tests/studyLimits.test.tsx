import { expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { StudyLimits } from "../src/StudyLimits";

it.each([
  ["ihd", /мало случаев резистентности/, /13 из 101/],
  ["il2_postcovid", /пропуски в анализах/, /Из 59 записей только 6/],
  ["sepsis", /будущего ухудшения/, /55 записей/],
  ["peritonitis", /небольшой части записей/, /50 из 696/],
] as const)("shows one collapsed study note for %s", async (cohort, headline, evidence) => {
  const user = userEvent.setup();
  const { container } = render(<StudyLimits cohort={cohort} />);
  const details = container.querySelector("details")!;
  expect(details.open).toBe(false);
  expect(details.querySelector("summary")!.textContent).toMatch(headline);
  await user.click(screen.getByText("Ограничения исследования"));
  expect(details.open).toBe(true);
  expect(details.textContent).toMatch(evidence);
  expect(details.textContent).toMatch(/CatBoost/);
  expect(details.textContent).not.toMatch(/F1|MAE|%/);
});

it("resets on a cohort change and explains the active context only", async () => {
  const user = userEvent.setup();
  const { rerender, container } = render(<StudyLimits cohort="ihd" mode="experimental" />);
  await user.click(screen.getByText("Ограничения исследования"));
  expect(screen.getByText(/Итоговую модель/)).toBeTruthy();
  rerender(<StudyLimits cohort="peritonitis" mode="both" />);
  expect(container.querySelector("details")!.open).toBe(false);
  expect(screen.queryByText(/13 из 101/)).toBeNull();
  expect(screen.getByText(/обе модели согласны/)).toBeTruthy();
  rerender(<StudyLimits cohort="peritonitis" mode="both" scenario />);
  expect(screen.getByText(/реакцию модели/)).toBeTruthy();
  expect(screen.queryByText(/обе модели согласны/)).toBeNull();
});
