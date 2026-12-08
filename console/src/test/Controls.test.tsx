import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Controls } from "../components/Controls";
import { PlanLog } from "../components/PlanLog";
import { ModelPanel } from "../components/ModelPanel";
import { kindOf } from "../components/ExitChip";
import { REASON_WORDS } from "../protocol";
import { overlayText } from "../components/CameraPanel";

afterEach(cleanup);

const base = { attached: true, stopped: null, asks: [], says: [], onStop: vi.fn(), onSubmit: vi.fn(), onAnswer: vi.fn() };

describe("Controls", () => {
  it("sends STOP, a typed statement and a task, and the answer to a question", async () => {
    const onStop = vi.fn(), onSubmit = vi.fn(), onAnswer = vi.fn();
    render(<Controls {...base} onStop={onStop} onSubmit={onSubmit} onAnswer={onAnswer} asks={[{ ask_id: "q1", question: "which cup?" }]} />);
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "STOP" }));
    expect(onStop).toHaveBeenCalledOnce();
    await user.type(screen.getByLabelText("WT statement"), "pick a{enter}");
    expect(onSubmit).toHaveBeenCalledWith("statement", "pick a");
    await user.type(screen.getByLabelText("Task in plain language"), "tidy the table");
    await user.click(screen.getAllByRole("button", { name: "Send" })[1]);
    expect(onSubmit).toHaveBeenLastCalledWith("task", "tidy the table");
    expect(screen.getByText("which cup?")).toBeTruthy();
    await user.type(screen.getByLabelText("Answer"), "the red one");
    await user.click(screen.getByRole("button", { name: "Answer" }));
    expect(onAnswer).toHaveBeenCalledWith("q1", "the red one");
  });

  it("disables everything until a session is attached, and STOP once stopped", () => {
    const { rerender } = render(<Controls {...base} attached={false} />);
    expect((screen.getByRole("button", { name: "STOP" }) as HTMLButtonElement).disabled).toBe(true);
    rerender(<Controls {...base} stopped="operator_stop" />);
    expect((screen.getByRole("button", { name: "STOP" }) as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByRole("status").textContent).toContain("operator_stop");
  });
});

describe("overlay and plan", () => {
  const record = {
    step: 2, status: "failed" as const, reason: "slipped", statement: "put a on b", verb: "put", time_model: 1.5, time_exec: 3,
    model_response: { model: "sonnet", action_name: "put", action_args: {} }, execution: { ok: false, output: "slipped", error: "slipped" },
  };
  it("writes the statement and its receipt over the picture", () => {
    expect(overlayText(record)).toEqual(["2. put a on b", "failed: slipped"]);
    expect(overlayText({ ...record, status: "running", reason: undefined })[1]).toBe("running");
    expect(overlayText(undefined)).toEqual(["no statement yet"]);
  });
  it("lists the timings of each step and leaves perception out when it was not measured", () => {
    render(<PlanLog steps={[{ ...record, flags: { holding: "yes", camera: "wrist:flipped_rows" }, evidence: { graspnet: "model_unavailable" }, steps_used: 3 }]} planned={["check a on b"]} />);
    const cells = screen.getAllByRole("cell").map((c) => c.textContent);
    expect(cells.slice(0, 8)).toEqual(["2", "put a on b", "failed", "slipped", "sonnet", "1.50", "3.00", "-"]);
  });
});

describe("exit words, details and the model panel", () => {
  const record = {
    step: 2, status: "failed" as const, reason: "slipped", statement: "put a on b", verb: "put", time_model: 0, time_exec: 1,
    model_response: { model: "sonnet", action_name: "put", action_args: {} }, execution: { ok: false, output: "slipped", error: "slipped" },
    flags: { holding: "yes", camera: "wrist:flipped_rows" }, evidence: { graspnet: "model_unavailable" }, steps_used: 3,
  };
  it("shows the reason as a coloured chip with its flags, evidence, steps used and holding", () => {
    render(<PlanLog steps={[record]} planned={["check a on b"]} />);
    expect(screen.getByText("slipped").className).toContain("chip-hard");
    expect(screen.getByText("camera=wrist:flipped_rows")).toBeTruthy();
    expect(screen.getByText("graspnet: model_unavailable")).toBeTruthy();
    expect(screen.getByText("steps used 3")).toBeTruthy();
    expect(screen.getByText("holding yes")).toBeTruthy();
    expect(screen.getByText("check a on b").closest("tr")?.className).toContain("status-planned");
  });
  it("puts every reason word in one of the colour classes", () => {
    for (const word of REASON_WORDS) expect(kindOf(word)).not.toBe("none");
    expect(REASON_WORDS).toHaveLength(12);
    expect(kindOf("operator_stop")).toBe("none");
  });
  it("highlights the running statement between the ones before and after it", () => {
    const running = { ...record, step: 3, status: "running" as const, reason: undefined, statement: "pick b", flags: undefined, evidence: undefined, steps_used: undefined };
    render(<PlanLog steps={[{ ...record, step: 1, status: "done" as const, reason: undefined, statement: "look head", flags: undefined, evidence: undefined, steps_used: undefined }, running]} planned={["put b on a"]} />);
    const current = document.querySelector("tr.current");
    expect(current?.textContent).toContain("pick b");
    expect(current?.previousElementSibling?.textContent).toContain("look head");
    expect(current?.nextElementSibling?.textContent).toContain("put b on a");
  });
  it("lists a model call with the chain member, seconds, tokens, parsed statements and collapsible raw text", () => {
    const call = { call: 1, purpose: "plan", model: "sonnet", seconds: 2.5, usage: { input_tokens: 10, output_tokens: 40, cache_read_input_tokens: 3000, cache_creation_input_tokens: 200 },
      output: "I see two cups.\npick a", statements: ["pick a"], rejected: [], finished: false, error: null };
    render(<ModelPanel calls={[call]} />);
    expect(screen.getByText("sonnet")).toBeTruthy();
    expect(screen.getByText(/in 10 \/ out 40 \/ cache read 3,000 \/ cache write 200/)).toBeTruthy();
    expect(screen.getByLabelText("Parsed statements").textContent).toBe("pick a");
    const raw = screen.getByText("Raw output").closest("details") as HTMLDetailsElement;
    expect(raw.open).toBe(false);
    expect(raw.textContent).toContain("I see two cups.");
  });
});
