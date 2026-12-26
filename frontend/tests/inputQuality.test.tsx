import { expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { InputQuality } from "../src/InputQuality";
import type { Input, InputReport, Validation } from "../src/contracts";

const input = {cohort:"sepsis", values:{Возраст:0, Вес:""}, model_mode:"both", shared_only:true,
  case_id:"QA", contract_hash:"a".repeat(64), reference:{}, revision:2} as Input;
const report: InputReport = {
  name:"CatBoost", method:"catboost", used:1, total:74, excluded:0,
  priority:["Возраст","Вес","Рост","Глюкоза"], missing:["Вес","Рост"], withheld:["Глюкоза"],
  reference_rows:55, below:["Возраст"], above:[], unchecked:[],
};
const quality = {reports:[report], normalized_input:input, units:{Возраст:"лет"}} as Validation;

it("reports zero and keeps excluded fields separate from missing inputs", async () => {
  const edit = vi.fn(), user = userEvent.setup();
  render(<InputQuality input={input} edit={edit} quality={quality} available={["Возраст","Рост","Вес"]}/>);
  await user.click(screen.getByText(/За пределами выборки/));
  expect(screen.getByText("0 лет · ниже")).toBeTruthy();
  expect(screen.getByText(/Вне общих полей — Глюкоза/)).toBeTruthy();
  await user.click(screen.getByRole("button", {name:/Добавить пустые поля/}));
  expect(edit).toHaveBeenCalledWith({...input, revision:3, values:{Возраст:0, Вес:"", Рост:""}});
});

it("distinguishes missing reference data from a successful range check and reads old snapshots", () => {
  const {rerender} = render(<InputQuality quality={{...quality, reports:[{...report,
    below:[], reference_rows:null, unchecked:["Возраст"]}]}}/>);
  expect(screen.getByText(/Диапазоны не проверены/)).toBeTruthy();
  expect(screen.queryByText(/в пределах выборки/)).toBeNull();
  rerender(<InputQuality quality={{...quality,reports:undefined}}/>);
  expect(screen.queryByRole("region")).toBeNull();
});

it("uses comparable fields as the denominator and distinguishes zero from an unavailable check", () => {
  const {rerender, container} = render(<InputQuality quality={{...quality, reports:[{...report,
    used:3, unchecked:["Вес"], below:[]}]}}/>);
  const metrics = () => [...container.querySelectorAll(".quality-metrics b")].map(b => b.textContent);
  expect(metrics()).toEqual(["3 из 74", "1 из 4", "0 из 2"]);
  rerender(<InputQuality quality={{...quality, reports:[{...report,
    below:[], unchecked:["Возраст"]}]}}/>);
  expect(metrics().at(-1)).toBe("—");
});

it("labels expanded portable ranges without promising an exact match", () => {
  render(<InputQuality quality={{...quality, reports:[{...report, approximate:true, below:[]}]}}/>);
  expect(screen.getByText(/границы округлены наружу/)).toBeTruthy();
  expect(screen.getByText(/в пределах округлённого диапазона/)).toBeTruthy();
});
