// Synthetic episode-log rows for the timing tests and the README screenshot: invented numbers, no real run.
export function episodeLines(evaluationId: string, episode: number, scale = 1): string[] {
  const base = { evaluation_id: evaluationId, episode, setup: "demo" };
  const step = (n: number, statement: string, m: number, p: number, pl: number, x: number, env: number) => ({
    ...base, event: "step_timing", step: n, statement,
    step_latency_s: (m + p + pl + x + 0.1) * scale, model_latency_s: m * scale, perception_latency_s: p * scale * 0.75,
    moge_latency_s: p * scale * 0.25, plan_latency_s: pl * scale, exec_latency_s: x * scale, other_s: 0.1 * scale, env_steps: env,
  });
  const call = (n: number, tokensIn: number, tokensOut: number, cost: number | null) => ({
    ...base, event: "model_call", member: "m1", model_id: "demo-model", input_tokens: tokensIn, output_tokens: tokensOut,
    cache_read_tokens: 100, cache_write_tokens: 10, seconds: 2, cost_usd: cost, call: n,
  });
  const rows = [
    { ...base, event: "episode_start" },
    call(1, 1000, 200, 0.004),
    step(1, "pick red_block", 2.0, 0.8, 0.6, 3.0, 40),
    step(2, "put red_block on tray", 0, 0.4, 0.5, 4.0, 55),
    call(2, 1500, 100, 0.003),
    step(3, "check red_block on tray", 1.5, 0.4, 0, 0.5, 0),
    { ...base, event: "episode_timing", boot_s: 4, total_s: 14 * scale + 4, calls: { model: 2 } },
    { ...base, event: "driver_end", end: "finished", code: 0, steps_used: 95, model_calls: 2 },
    { ...base, event: "verdict", result: { success: true } },
  ];
  return rows.map((row) => JSON.stringify(row));
}
