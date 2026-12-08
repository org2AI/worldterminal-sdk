import { describe, expect, it } from "vitest";
import { buildEpisodes, callRow, parseJsonl, series, stepTiming } from "../episodes";
import { episodeLines } from "./fixtures";

describe("episodes.jsonl parsing", () => {
  it("reads rows, skips blank lines, and reports the lines it could not read", () => {
    const text = [episodeLines("e1", 1)[0], "", "not json", "[1,2]", '{"no_event":1}', "\r"].join("\r\n");
    const { rows, bad } = parseJsonl(text);
    expect(rows).toHaveLength(1);
    expect(bad).toEqual([3, 4, 5]);
  });

  it("folds the depth call into perception and keeps the parts adding up", () => {
    const step = stepTiming({
      event: "step_timing", step: 1, statement: "pick a", step_latency_s: 10, model_latency_s: 2, exec_latency_s: 4,
      perception_latency_s: 1, moge_latency_s: 0.5, plan_latency_s: 2, other_s: 0.5, env_steps: 12,
    });
    expect(step).toMatchObject({ perceptionS: 1.5, otherS: 0.5, envSteps: 12 });
    expect(step!.modelS + step!.execS + step!.perceptionS + step!.planS + step!.otherS).toBeCloseTo(step!.stepS);
  });

  it("derives the step latency and other when a row leaves them out, and refuses a row with no statement", () => {
    expect(stepTiming({ event: "step_timing", step: 2, statement: "x", model_latency_s: 1, exec_latency_s: 2 })).toMatchObject({ stepS: 3, otherS: 0 });
    expect(stepTiming({ event: "step_timing", step: 2 })).toBeNull();
  });
});

describe("episode summary", () => {
  const rows = parseJsonl([...episodeLines("e1", 1), ...episodeLines("e1", 2, 2), ...episodeLines("e2", 1)].join("\n")).rows;
  const episodes = buildEpisodes(rows);

  it("makes one episode per evaluation and episode number, in order", () => {
    expect(episodes.map((e) => e.key)).toEqual(["e1|1", "e1|2", "e2|1"]);
    expect(episodes[0].steps.map((s) => s.step)).toEqual([1, 2, 3]);
  });

  it("totals time, calls, tokens, cost, verdict and exit", () => {
    const [first, second] = episodes;
    expect(first).toMatchObject({
      modelCalls: 2, tokensIn: 2500, tokensOut: 300, cacheRead: 200, cacheWrite: 20, costComplete: true,
      verdict: "success", exitWord: "finished", exitCode: 0, bootS: 4,
    });
    expect(first.costUsd).toBeCloseTo(0.007);
    expect(first.totalS).toBeCloseTo(18);
    expect(second.totalS).toBeCloseTo(32);
  });

  it("marks cost incomplete when a call was unpriced and shows the exit code the record carries", () => {
    const rows2 = [
      { event: "model_call", input_tokens: 5, output_tokens: 1, cost_usd: 0.5 },
      { event: "model_call", input_tokens: 5, output_tokens: 1, cost_usd: null },
      { event: "driver_end", end: "budget_spent", code: 40 },
      { event: "verdict", result: { success: false } },
    ];
    const [only] = buildEpisodes(rows2);
    expect(only).toMatchObject({ costUsd: 0.5, costComplete: false, exitWord: "budget_spent", exitCode: 40, verdict: "fail", modelCalls: 2 });
  });

  it("falls back to the steps' sum with no episode row, and shows no code when the record has none", () => {
    const [only] = buildEpisodes([
      { event: "step_timing", step: 1, statement: "a", step_latency_s: 2 },
      { event: "step_timing", step: 2, statement: "b", step_latency_s: 3 },
      { event: "driver_end", end: "no_plan" },
    ]);
    expect(only.totalS).toBe(5);
    expect(only.exitCode).toBeNull();
    expect(only.exitWord).toBe("no_plan");
    expect(only.verdict).toBeNull();
  });

  it("keeps the later row when a step is written twice", () => {
    const [only] = buildEpisodes([
      { event: "step_timing", step: 1, statement: "a", step_latency_s: 2 },
      { event: "step_timing", step: 1, statement: "a", step_latency_s: 7 },
    ]);
    expect(only.steps).toHaveLength(1);
    expect(only.steps[0].stepS).toBe(7);
  });

  it("drops a group with nothing to show", () => {
    expect(buildEpisodes([{ event: "episode_start", evaluation_id: "x" }, { event: "refused" }])).toEqual([]);
  });
});

describe("running scalars", () => {
  const [episode] = buildEpisodes(parseJsonl(episodeLines("e1", 1).join("\n")).rows);
  const points = series(episode);

  it("gives per-statement latency, model ratio and cumulative think / exec", () => {
    expect(points.map((p) => p.stepLatency)).toEqual(episode.steps.map((s) => s.stepS));
    expect(points[0].modelRatio).toBeCloseTo(2 / 6.5);
    expect(points[1].modelRatio).toBe(0);
    expect(points[2].cumModel).toBeCloseTo(3.5);
    expect(points[2].cumExec).toBeCloseTo(7.5);
  });

  it("counts statements per minute of statement wall time so far", () => {
    expect(points[0].stepsPerMin).toBeCloseTo((1 / 6.5) * 60);
    expect(points[2].stepsPerMin).toBeCloseTo((3 / 14) * 60);
  });

  it("turns a live model call push into a model_call row", () => {
    const row = callRow({ model: "m", seconds: 1, cost_usd: 0.1, usage: { input_tokens: 3, cache_read_input_tokens: 4 } });
    expect(row).toMatchObject({ event: "model_call", input_tokens: 3, output_tokens: 0, cache_read_tokens: 4, cost_usd: 0.1 });
  });
});
