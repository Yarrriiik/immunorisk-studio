import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi } from "vitest";
import { ImportDestination } from "../src/Cases";
import type { Input } from "../src/contracts";
const current = { case_id: "QA-current" } as Input;

describe("Import destination", () => {
  it("requires explicit acknowledgement for replacement and resets it when reselected", async () => {
    const apply = vi.fn().mockResolvedValue(undefined);
    render(<ImportDestination current={current} busy={false} apply={apply} />);
    expect(
      (
        screen.getByRole("radio", {
          name: "Создать новый кейс",
        }) as HTMLInputElement
      ).checked,
    ).toBe(true);
    await userEvent.click(
      screen.getByRole("radio", { name: /Заменить показатели текущего/ }),
    );
    expect(
      screen
        .getByRole("button", { name: "Заменить показатели" })
        .hasAttribute("disabled"),
    ).toBe(true);
    await userEvent.click(screen.getByRole("checkbox"));
    await userEvent.click(
      screen.getByRole("button", { name: "Заменить показатели" }),
    );
    expect(apply).toHaveBeenCalledWith(null);
    await userEvent.click(
      screen.getByRole("radio", { name: "Создать новый кейс" }),
    );
    await userEvent.click(
      screen.getByRole("radio", { name: /Заменить показатели текущего/ }),
    );
    expect((screen.getByRole("checkbox") as HTMLInputElement).checked).toBe(
      false,
    );
  });
  it("blocks submitting a whitespace identifier and locks controls during saving", async () => {
    const apply = vi.fn();
    const view = render(
      <ImportDestination current={current} busy={false} apply={apply} />,
    );
    const name = screen.getByLabelText(/Обезличенный ID нового кейса/);
    await userEvent.clear(name);
    await userEvent.type(name, "   ");
    expect(screen.getByRole("button").hasAttribute("disabled")).toBe(true);
    view.rerender(<ImportDestination current={current} busy apply={apply} />);
    expect(name.hasAttribute("disabled")).toBe(true);
    expect(apply).not.toHaveBeenCalled();
  });
});
