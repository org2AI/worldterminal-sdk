import { describe, expect, it } from "vitest";
import { StepRecord } from "../protocol";
import { initial, reduce, remaining, upsert } from "../state";

const step = (n: number, status: StepRecord["status"], extra: Partial<StepRecord> = {}): StepRecord => ({
  step: n,
  status,
  statement: `pick ${n}`,
  verb: "pick",
  time_model: 0,
  time_exec: 0,
  model_response: { model: null, action_name: "pick", action_args: {} },
  execution: { ok: null, output: null, error: null },
  ...extra,
});

describe("state", () => {
  it("replaces a running step with its receipt and keeps the order", () => {
    const steps = upsert(upsert(upsert([], step(2, "running")), step(1, "done")), step(2, "failed", { reason: "slipped" }));
    expect(steps.map((s) => [s.step, s.status])).toEqual([[1, "done"], [2, "failed"]]);
  });

  it("learns which chain member answered last from the step stream", () => {
    let state = reduce(initial, {
      type: "attached",
      id: "a",
      snapshot: { calls: [], end: null, steps: [], says: [], asks: [], stopped: null, chain: { members: ["haiku", "sonnet"], answered: null } },
    });
    state = reduce(state, { type: "step", record: step(1, "running", { model_response: { model: "sonnet", action_name: "pick", action_args: {} } }) });
    expect(state.chain?.answered).toBe("sonnet");
  });

  it("shows a stop from the stream and closes an answered question", () => {
    let state = reduce(initial, { type: "ask", ask: { ask_id: "q", question: "which?" } });
    expect(state.asks).toHaveLength(1);
    state = reduce(state, { type: "answered", askId: "q" });
    expect(state.asks).toHaveLength(0);
    state = reduce(state, { type: "step", record: step(1, "stopped", { reason: "heartbeat_lost" }) });
    expect(state.stopped).toBe("heartbeat_lost");
  });

  it("forgets everything when the link closes", () => {
    const open = reduce(initial, { type: "open", setup: "s", sessions: [] });
    expect(reduce(open, { type: "closed", error: "gone" })).toMatchObject({ link: "closed", error: "gone", steps: [] });
  });

  it("keeps the statements a model call wrote as planned until each one starts", () => {
    const call = { call: 1, purpose: "plan", model: "sonnet", seconds: 1, usage: {}, output: "x", statements: ["look head", "pick a", "put a on b"], rejected: [], finished: true, error: null };
    let state = reduce(initial, { type: "model", call });
    expect(state.planned).toEqual(["look head", "pick a", "put a on b"]);
    state = reduce(state, { type: "step", record: step(1, "running", { statement: "look head" }) });
    state = reduce(state, { type: "step", record: step(1, "done", { statement: "look head" }) });
    state = reduce(state, { type: "step", record: step(2, "running", { statement: "pick a" }) });
    expect(state.planned).toEqual(["put a on b"]);
    expect(state.calls).toHaveLength(1);
    state = reduce(state, { type: "end", end: { end: "finished" } });
    expect(state.end?.end).toBe("finished");
    expect(state.planned).toEqual([]);
  });

  it("works out what is left of the plan for an operator that attaches late", () => {
    const call = { call: 1, purpose: "plan", model: "sonnet", seconds: 1, usage: {}, output: null, statements: ["a1", "b2", "c3"], rejected: [], finished: false, error: null };
    expect(remaining([call], [step(1, "done", { statement: "a1" }), step(2, "running", { statement: "b2" })])).toEqual(["c3"]);
    expect(remaining([], [])).toEqual([]);
  });
});
