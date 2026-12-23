import { expect, it, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Sensitivity } from "../src/Sensitivity";
import type { Analysis } from "../src/contracts";
import { post } from "../src/api";

vi.mock("../src/api", () => ({post: vi.fn(), ApiError: Error}));
const prob = (p: number) => ({
  task: "multiclass", predicted_label: p > .5 ? "A" : "B",
  probabilities: [{label:"A", probability:p}, {label:"B", probability:1-p}],
});
const analysis = {id:"test", snapshot:{input:{}, quality:{}, prediction:prob(.6)}} as unknown as Analysis;
const graph = {feature:"X", features:["X"], linked:[], baseline:1,
  points:[{x:1,primary:prob(.6)}, {x:2,primary:prob(.2)}]};

it("plots a fixed class across a change of predicted label", async () => {
  const user = userEvent.setup();
  vi.mocked(post).mockResolvedValue(graph);
  render(<Sensitivity analysis={analysis}/>);
  await user.click(screen.getByText("Показать график"));
  fireEvent.change(await screen.findByRole("slider"), { target: { value: "1" } });
  expect(screen.getByText("20%", {selector:"b"})).toBeTruthy();
  await user.selectOptions(screen.getByLabelText("Класс"), "B");
  expect(screen.getByText("80%", {selector:"b"})).toBeTruthy();
  expect(screen.getByText(/\+40 п\. п\./)).toBeTruthy();
});

it("accepts decimal commas and retains the last graph after a failed request", async () => {
  const user = userEvent.setup();
  vi.mocked(post).mockResolvedValueOnce(graph).mockRejectedValueOnce(new Error("Ошибка диапазона"));
  render(<Sensitivity analysis={analysis}/>);
  await user.click(screen.getByText("Показать график"));
  fireEvent.change(await screen.findByLabelText("От"), {target:{value:"0,5"}});
  await user.click(screen.getByText("Обновить график"));
  expect(post).toHaveBeenLastCalledWith("/analyses/test/sensitivity",{feature:"X",low:.5,high:2});
  expect((await screen.findByRole("alert")).textContent).toContain("Показан предыдущий график");
  expect(screen.getByRole("slider")).toBeTruthy();
});

it("explains an unchanged forecast and resets the selection without a new request", async () => {
  const user = userEvent.setup();
  const result = {task:"regression", value:6.3323};
  const saved = {...analysis, snapshot:{...analysis.snapshot, prediction:result}} as Analysis;
  vi.mocked(post).mockClear().mockResolvedValue({...graph, points:[1,2].map(x => ({x, primary:result}))});
  render(<Sensitivity analysis={saved}/>);
  await user.click(screen.getByText("Показать график"));
  const slider = await screen.findByRole("slider") as HTMLInputElement;
  fireEvent.change(slider, {target:{value:"1"}});
  expect(screen.getByText(/CatBoost даёт 6,33 во всех точках/)).toBeTruthy();
  await user.click(screen.getByText("Вернуться к исходной точке"));
  expect(slider.value).toBe("0");
  expect(post).toHaveBeenCalledTimes(1);
});
