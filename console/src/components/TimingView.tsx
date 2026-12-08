import { DragEvent, useState } from "react";
import { Episode, parseJsonl, buildEpisodes, series } from "../episodes";
import { ExitChip } from "./ExitChip";
import { LEGEND, Legend, Line, LineChart, StackedBars, niceMax } from "./charts";
import { StepTiming } from "../episodes";

const fixed = (value: number, digits = 2) => value.toFixed(digits);
const label = (e: Episode) => `${e.evaluationId || "live"} / episode ${e.episode}`;

/** The per-episode summary: total time, model calls, tokens in/out, cost, verdict, exit word and code. */
export function SummaryRow({ episode }: { episode: Episode }) {
  return (
    <tr data-testid="summary">
      <td>{label(episode)}</td>
      <td>{fixed(episode.totalS, 1)} s</td>
      <td>{episode.modelCalls}</td>
      <td title={`cache read ${episode.cacheRead}, cache write ${episode.cacheWrite}`}>{episode.tokensIn.toLocaleString("en-US")}</td>
      <td>{episode.tokensOut.toLocaleString("en-US")}</td>
      <td>{episode.modelCalls === 0 ? "-" : `$${episode.costUsd.toFixed(4)}${episode.costComplete ? "" : "+"}`}</td>
      <td>{episode.verdict ?? "-"}</td>
      <td>
        <ExitChip word={episode.exitWord} /> {episode.exitCode !== null && <span className="muted">code {episode.exitCode}</span>}
      </td>
    </tr>
  );
}

export function SummaryTable({ episodes }: { episodes: Episode[] }) {
  return (
    <table aria-label="Episode summary">
      <thead>
        <tr>
          <th>Episode</th><th>Total</th><th>Model calls</th><th>Tokens in</th><th>Tokens out</th><th>Cost</th><th>Verdict</th><th>Exit</th>
        </tr>
      </thead>
      <tbody>{episodes.map((e) => <SummaryRow key={e.key} episode={e} />)}</tbody>
    </table>
  );
}

function Bars({ episode, max }: { episode: Episode; max: number }) {
  const [hover, setHover] = useState<StepTiming | null>(null);
  return (
    <div>
      <StackedBars steps={episode.steps} max={max} onHover={setHover} />
      <p className="muted mono hover" aria-live="polite">
        {hover ? `${hover.step}. ${hover.statement} (${fixed(hover.stepS)} s)` : " "}
      </p>
    </div>
  );
}

/** The scalars and cumulative lines of one episode. */
export function Scalars({ episode }: { episode: Episode }) {
  const points = series(episode);
  const line = (name: string, color: string, pick: (p: (typeof points)[number]) => number): Line => ({ label: name, color, values: points.map(pick) });
  return (
    <div className="charts">
      <section>
        <h3>Latency per statement (s)</h3>
        <LineChart
          label="Latency per statement"
          unit="s"
          lines={[line("step", "#e6e9ee", (p) => p.stepLatency), line("model", "#5b8def", (p) => p.modelLatency), line("exec", "#ba68c8", (p) => p.execLatency)]}
        />
        <Legend items={[{ label: "step", color: "#e6e9ee" }, { label: "model", color: "#5b8def" }, { label: "exec", color: "#ba68c8" }]} />
      </section>
      <section>
        <h3>Model-time ratio</h3>
        <LineChart label="Model-time ratio" unit="" max={1} lines={[line("model / step", "#5b8def", (p) => p.modelRatio)]} />
      </section>
      <section>
        <h3>Statements per minute</h3>
        <LineChart label="Statements per minute" unit="/min" lines={[line("statements per minute", "#4db6ac", (p) => p.stepsPerMin)]} />
      </section>
      <section>
        <h3>Cumulative think vs exec (s)</h3>
        <LineChart label="Cumulative think and exec" unit="s" lines={[line("think (model)", "#5b8def", (p) => p.cumModel), line("exec", "#ba68c8", (p) => p.cumExec)]} />
        <Legend items={[{ label: "think (model)", color: "#5b8def" }, { label: "exec", color: "#ba68c8" }]} />
      </section>
    </div>
  );
}

/** Timing of the live episode and of any episodes.jsonl opened here; one episode or two side by side. */
export function TimingView({ live }: { live: Episode[] }) {
  const [loaded, setLoaded] = useState<Episode[]>([]);
  const [note, setNote] = useState<string | null>(null);
  const [pick, setPick] = useState<string | null>(null);
  const [other, setOther] = useState<string>("");
  const all = [...loaded, ...live.map((e) => ({ ...e, key: `live:${e.key}` }))];
  const current = all.find((e) => e.key === pick) ?? all[0];
  const compare = all.find((e) => e.key === other && e.key !== current?.key);

  async function read(file: File) {
    const { rows, bad } = parseJsonl(await file.text());
    const episodes = buildEpisodes(rows).map((e) => ({ ...e, key: `${file.name}:${e.key}` }));
    setLoaded(episodes);
    setPick(episodes[0]?.key ?? null);
    setOther("");
    setNote(
      `${file.name}: ${episodes.length} episode${episodes.length === 1 ? "" : "s"}` +
        (bad.length ? `, ${bad.length} line${bad.length === 1 ? "" : "s"} skipped (first: ${bad[0]})` : "") +
        (episodes.length === 0 ? ", no timing rows found" : ""),
    );
  }
  const drop = (event: DragEvent) => {
    event.preventDefault();
    const file = event.dataTransfer.files[0];
    if (file) void read(file);
  };
  const max = niceMax(Math.max(0, ...[current, compare].flatMap((e) => (e ? e.steps.map((s) => s.stepS) : []))));

  return (
    <div className="stack" onDragOver={(e) => e.preventDefault()} onDrop={drop}>
      <section className="panel" aria-label="Episodes">
        <h2>Episodes</h2>
        <div className="row">
          <label className="grow">
            Open an episodes.jsonl (or drop it here)
            <input type="file" accept=".jsonl,.json,.txt" onChange={(e) => e.target.files?.[0] && void read(e.target.files[0])} />
          </label>
        </div>
        {note && <p className="muted" role="status">{note}</p>}
        {all.length === 0 ? (
          <p className="muted">No timing yet: attach to a running episode, or open an episodes.jsonl.</p>
        ) : (
          <div className="row">
            <label>
              Episode
              <select value={current?.key} onChange={(e) => setPick(e.target.value)}>
                {all.map((e) => <option key={e.key} value={e.key}>{label(e)}</option>)}
              </select>
            </label>
            <label>
              Compare with
              <select value={other} onChange={(e) => setOther(e.target.value)}>
                <option value="">none</option>
                {all.filter((e) => e.key !== current?.key).map((e) => <option key={e.key} value={e.key}>{label(e)}</option>)}
              </select>
            </label>
          </div>
        )}
        {all.length > 0 && <SummaryTable episodes={all} />}
      </section>
      {current && (
        <section className="panel" aria-label="Timing per statement">
          <h2>Seconds per statement</h2>
          <Legend items={LEGEND} />
          <div className={compare ? "pair" : undefined}>
            {[current, compare].map((e) =>
              e ? (
                <div key={e.key}>
                  <h3>{label(e)}</h3>
                  <Bars episode={e} max={max} />
                </div>
              ) : null,
            )}
          </div>
        </section>
      )}
      {current && (
        <section className="panel" aria-label="Running scalars">
          <h2>Over the episode</h2>
          <div className={compare ? "pair" : undefined}>
            {[current, compare].map((e) =>
              e ? (
                <div key={e.key}>
                  <h3>{label(e)}</h3>
                  <Scalars episode={e} />
                </div>
              ) : null,
            )}
          </div>
        </section>
      )}
    </div>
  );
}
