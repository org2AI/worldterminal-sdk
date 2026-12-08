// Episode timing: the rows the service writes to episodes.jsonl (`step_timing`, `episode_timing`, `model_call`, `driver_end`,
// `verdict`), read into one Episode each. The live console builds the same rows from its pushes, so a live run and a file
// opened after the fact go through one path.

/** One row of episodes.jsonl: `event` names its kind; episodes are told apart by `evaluation_id` and `episode`. */
export type LogRow = Record<string, unknown> & { event: string };

export interface StepTiming {
  step: number;
  statement: string;
  stepS: number;
  modelS: number;
  /** Perception and the depth call together: both are the scene being read. */
  perceptionS: number;
  planS: number;
  execS: number;
  /** What no timer covers. */
  otherS: number;
  envSteps: number;
}

export interface Episode {
  key: string;
  evaluationId: string;
  episode: number;
  steps: StepTiming[];
  /** Wall seconds: the episode row's total, else the steps' sum. */
  totalS: number;
  bootS: number | null;
  modelCalls: number;
  tokensIn: number;
  tokensOut: number;
  cacheRead: number;
  cacheWrite: number;
  costUsd: number;
  /** False when a call was unpriced, so `costUsd` is a lower bound. */
  costComplete: boolean;
  verdict: "success" | "fail" | null;
  exitWord: string | null;
  exitCode: number | null;
}

export interface Parsed {
  rows: LogRow[];
  /** Lines that were not a JSON object with an `event`, 1-based line numbers. */
  bad: number[];
}

/** Exit codes by word (WT_flash track/tiers.py); `finished` is a clean end, the model's other ends are code 3. */
export const EXIT_CODES: Record<string, number> = {
  held: 0, placed: 0, finished: 0, slipped: 1, unreachable_this_arm: 2, blocked_by_other_arm: 2, no_feasible_candidate: 2,
  dropped: 3, wrong_object: 3, target_moved: 3, target_out_of_view: 3, no_plan: 3, budget_spent: 4, model_unavailable: 5,
};

export function parseJsonl(text: string): Parsed {
  const rows: LogRow[] = [];
  const bad: number[] = [];
  text.split(/\r?\n/).forEach((line, i) => {
    if (!line.trim()) return;
    try {
      const value: unknown = JSON.parse(line);
      if (typeof value === "object" && value !== null && !Array.isArray(value) && typeof (value as LogRow).event === "string") {
        rows.push(value as LogRow);
        return;
      }
    } catch {
      // counted below
    }
    bad.push(i + 1);
  });
  return { rows, bad };
}

const num = (value: unknown): number => (typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : 0);
const maybe = (value: unknown): number | null => (typeof value === "number" && Number.isFinite(value) ? value : null);

export function stepTiming(row: LogRow): StepTiming | null {
  if (typeof row.step !== "number" || typeof row.statement !== "string") return null;
  const modelS = num(row.model_latency_s);
  const execS = num(row.exec_latency_s);
  const perceptionS = num(row.perception_latency_s) + num(row.moge_latency_s);
  const planS = num(row.plan_latency_s);
  const stepS = typeof row.step_latency_s === "number" ? num(row.step_latency_s) : modelS + execS + perceptionS + planS;
  const otherS = typeof row.other_s === "number" ? num(row.other_s) : Math.max(0, stepS - modelS - execS - perceptionS - planS);
  return { step: row.step, statement: row.statement, stepS, modelS, perceptionS, planS, execS, otherS, envSteps: num(row.env_steps) };
}

const keyOf = (row: LogRow) => `${String(row.evaluation_id ?? "")}|${String(row.episode ?? 0)}`;

/** One Episode per (evaluation_id, episode), in order of first appearance. A later row of the same step replaces the earlier. */
export function buildEpisodes(rows: LogRow[]): Episode[] {
  const groups = new Map<string, LogRow[]>();
  for (const row of rows) {
    const key = keyOf(row);
    const list = groups.get(key);
    if (list) list.push(row);
    else groups.set(key, [row]);
  }
  return [...groups.entries()]
    .map(([key, list]) => buildEpisode(key, list))
    .filter((episode) => episode.steps.length > 0 || episode.modelCalls > 0 || episode.exitWord !== null || episode.verdict !== null);
}

function buildEpisode(key: string, rows: LogRow[]): Episode {
  const first = rows[0];
  const byStep = new Map<number, StepTiming>();
  let total: LogRow | undefined;
  let end: LogRow | undefined;
  let verdict: LogRow | undefined;
  const calls: LogRow[] = [];
  for (const row of rows) {
    if (row.event === "step_timing") {
      const step = stepTiming(row);
      if (step) byStep.set(step.step, step);
    } else if (row.event === "episode_timing") total = row;
    else if (row.event === "model_call") calls.push(row);
    else if (row.event === "driver_end") end = row;
    else if (row.event === "verdict") verdict = row;
  }
  const steps = [...byStep.values()].sort((a, b) => a.step - b.step);
  const priced = calls.filter((call) => typeof call.cost_usd === "number");
  const result = verdict && typeof verdict.result === "object" && verdict.result !== null ? (verdict.result as Record<string, unknown>) : null;
  const exitWord = typeof end?.end === "string" ? end.end : null;
  const stated = maybe(end?.exit_code) ?? maybe(verdict?.exit_code);
  return {
    key,
    evaluationId: String(first.evaluation_id ?? ""),
    episode: typeof first.episode === "number" ? first.episode : 0,
    steps,
    totalS: total && typeof total.total_s === "number" ? num(total.total_s) : steps.reduce((sum, s) => sum + s.stepS, 0),
    bootS: total ? maybe(total.boot_s) : null,
    modelCalls: calls.length > 0 ? calls.length : num(end?.model_calls),
    tokensIn: calls.reduce((sum, c) => sum + num(c.input_tokens), 0),
    tokensOut: calls.reduce((sum, c) => sum + num(c.output_tokens), 0),
    cacheRead: calls.reduce((sum, c) => sum + num(c.cache_read_tokens), 0),
    cacheWrite: calls.reduce((sum, c) => sum + num(c.cache_write_tokens), 0),
    costUsd: priced.reduce((sum, c) => sum + (c.cost_usd as number), 0),
    costComplete: priced.length === calls.length,
    verdict: result && typeof result.success === "boolean" ? (result.success ? "success" : "fail") : null,
    exitWord,
    exitCode: stated ?? (exitWord !== null && exitWord in EXIT_CODES ? EXIT_CODES[exitWord] : null),
  };
}

export interface SeriesPoint {
  step: number;
  statement: string;
  stepLatency: number;
  modelLatency: number;
  execLatency: number;
  /** Model seconds over the statement's wall seconds. */
  modelRatio: number;
  /** Statements finished per minute of episode wall time so far. */
  stepsPerMin: number;
  cumModel: number;
  cumExec: number;
}

/** The running scalars and the cumulative think / exec lines, one point per statement. */
export function series(episode: Episode): SeriesPoint[] {
  let wall = 0;
  let cumModel = 0;
  let cumExec = 0;
  return episode.steps.map((s, i) => {
    wall += s.stepS;
    cumModel += s.modelS;
    cumExec += s.execS;
    return {
      step: s.step,
      statement: s.statement,
      stepLatency: s.stepS,
      modelLatency: s.modelS,
      execLatency: s.execS,
      modelRatio: s.stepS > 0 ? s.modelS / s.stepS : 0,
      stepsPerMin: wall > 0 ? ((i + 1) / wall) * 60 : 0,
      cumModel,
      cumExec,
    };
  });
}

/** A model_call row from the push of one model call (the console's live path). */
export function callRow(call: { model: string | null; seconds: number; cost_usd?: number | null; usage: Record<string, number | undefined> }, extra: Record<string, unknown> = {}): LogRow {
  return {
    event: "model_call",
    ...extra,
    member: call.model,
    seconds: call.seconds,
    input_tokens: call.usage.input_tokens ?? 0,
    output_tokens: call.usage.output_tokens ?? 0,
    cache_read_tokens: call.usage.cache_read_input_tokens ?? 0,
    cache_write_tokens: call.usage.cache_creation_input_tokens ?? 0,
    cost_usd: call.cost_usd ?? null,
  };
}
