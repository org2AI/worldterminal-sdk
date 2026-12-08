import { callRow, LogRow } from "./episodes";
import { Ask, Attached, Chain, EndRecord, Frame, ModelCall, SessionInfo, Say, StepRecord } from "./protocol";

export interface State {
  link: "closed" | "connecting" | "open";
  error: string | null;
  setup: string | null;
  sessions: SessionInfo[];
  attached: string | null;
  chain: Chain | null;
  stopped: string | null;
  steps: StepRecord[];
  calls: ModelCall[];
  /** Statements the newest model call wrote that have not started yet, in order. */
  planned: string[];
  end: EndRecord | null;
  says: Say[];
  asks: Ask[];
  frames: Record<string, { url: string; step: number }>;
  /** The live episode as episode-log rows (timing, model calls, end): what the Timing view reads. */
  log: LogRow[];
}

export const initial: State = {
  link: "closed",
  error: null,
  setup: null,
  sessions: [],
  attached: null,
  chain: null,
  stopped: null,
  steps: [],
  calls: [],
  planned: [],
  end: null,
  says: [],
  asks: [],
  frames: {},
  log: [],
};

export type Action =
  | { type: "connecting" }
  | { type: "open"; setup: string; sessions: SessionInfo[] }
  | { type: "closed"; error?: string }
  | { type: "sessions"; sessions: SessionInfo[] }
  | { type: "attached"; id: string; snapshot: Attached }
  | { type: "step"; record: StepRecord }
  | { type: "model"; call: ModelCall }
  | { type: "end"; end: EndRecord }
  | { type: "timing"; row: Record<string, unknown> }
  | { type: "say"; say: Say }
  | { type: "ask"; ask: Ask }
  | { type: "answered"; askId: string }
  | { type: "stopped"; reason: string }
  | { type: "frame"; camera: string; url: string; step: number };

/** One record per step index: a record that comes again (its receipt) replaces the running one. */
export function upsert(steps: StepRecord[], record: StepRecord): StepRecord[] {
  const next = steps.filter((existing) => existing.step !== record.step);
  next.push(record);
  return next.sort((a, b) => a.step - b.step);
}

/** The newest call's statements minus the ones already started since it was made (a late operator's view). */
export function remaining(calls: ModelCall[], steps: StepRecord[]): string[] {
  const last = [...calls].reverse().find((call) => call.statements.length > 0);
  if (!last) return [];
  const started = steps.map((s) => s.statement);
  let index = 0;
  for (const text of last.statements) {
    const at = started.indexOf(text, index);
    if (at < 0) break;
    index = at + 1;
  }
  return last.statements.slice(Math.min(index, last.statements.length));
}

/** Rows for the log from an attach snapshot: its timing rows, each model call, the end. */
export function snapshotLog(snapshot: Attached): LogRow[] {
  const rows: LogRow[] = (snapshot.timing ?? []).filter((row): row is LogRow => typeof row.event === "string");
  rows.push(...snapshot.calls.map((call) => callRow(call)));
  if (snapshot.end) rows.push({ event: "driver_end", ...snapshot.end });
  return rows;
}

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case "connecting":
      return { ...initial, link: "connecting" };
    case "open":
      return { ...initial, link: "open", setup: action.setup, sessions: action.sessions };
    case "closed":
      return { ...initial, error: action.error ?? state.error };
    case "sessions":
      return { ...state, sessions: action.sessions };
    case "attached":
      return {
        ...state,
        attached: action.id,
        chain: action.snapshot.chain,
        stopped: action.snapshot.stopped,
        steps: action.snapshot.steps,
        calls: action.snapshot.calls,
        end: action.snapshot.end,
        planned: remaining(action.snapshot.calls, action.snapshot.steps),
        says: action.snapshot.says,
        asks: action.snapshot.asks,
        frames: {},
        log: snapshotLog(action.snapshot),
      };
    case "step": {
      const answered = action.record.model_response.model;
      const chain = state.chain && answered ? { ...state.chain, answered } : state.chain;
      return {
        ...state,
        chain,
        stopped: action.record.status === "stopped" ? (action.record.reason ?? state.stopped) : state.stopped,
        steps: upsert(state.steps, action.record),
        planned: action.record.status === "running" && state.planned[0] === action.record.statement ? state.planned.slice(1) : state.planned,
      };
    }
    case "model":
      return {
        ...state,
        calls: [...state.calls, action.call],
        log: [...state.log, callRow(action.call)],
        planned: action.call.statements.length > 0 || action.call.finished ? action.call.statements : state.planned,
      };
    case "end":
      return { ...state, end: action.end, planned: [], log: [...state.log, { event: "driver_end", ...action.end }] };
    case "timing": {
      const event = action.row.event;
      if (event !== "step_timing" && event !== "episode_timing") return state;
      return { ...state, log: [...state.log, action.row as LogRow] };
    }
    case "say":
      return { ...state, says: [...state.says, action.say] };
    case "ask":
      return { ...state, asks: [...state.asks, action.ask] };
    case "answered":
      return { ...state, asks: state.asks.filter((ask) => ask.ask_id !== action.askId) };
    case "stopped":
      return { ...state, stopped: action.reason };
    case "frame":
      return { ...state, frames: { ...state.frames, [action.camera]: { url: action.url, step: action.step } } };
  }
}

export function pictureUrl(frame: Frame): string {
  return URL.createObjectURL(new Blob([frame.data as BlobPart], { type: frame.mime }));
}
