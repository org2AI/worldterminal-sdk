// The operator channel of WorldTerminal protocol 1. The Python SDK's worldterminal_sdk/protocol.py is the reference;
// every frame keeps the control loop's envelope and its payloads are plain maps (no numpy arrays cross this channel).
import { decode, encode } from "@msgpack/msgpack";

export type StepStatus = "running" | "done" | "failed" | "escalate" | "stopped";

/** One step of the plan log, shaped like one RUABoard agent step. */
export interface StepRecord {
  step: number;
  status: StepStatus;
  statement: string;
  verb: string;
  time_model: number;
  time_exec: number;
  time_perception?: number;
  steps_used?: number;
  reason?: string;
  flags?: Record<string, string>;
  tried?: string[];
  evidence?: Record<string, string>;
  model_response: { model: string | null; action_name: string; action_args: Record<string, unknown> };
  execution: { ok: boolean | null; output: string | null; error: string | null };
}

export interface SessionInfo {
  evaluation_id: string;
  episodes: number;
}
export interface Chain {
  members: string[];
  answered: string | null;
}
export interface Ask {
  ask_id: string;
  question: string;
}
export interface Say {
  text: string;
}
/** One model call: what it returned raw, what was parsed from it, who answered, and what it cost. */
export interface ModelCall {
  call: number | null;
  purpose: string | null;
  model: string | null;
  seconds: number;
  /** US dollars the call cost; null or absent when its model is unpriced. */
  cost_usd?: number | null;
  usage: { input_tokens?: number; cache_creation_input_tokens?: number; cache_read_input_tokens?: number; output_tokens?: number };
  output: string | null;
  statements: string[];
  rejected: { line: string; why: string }[];
  finished: boolean;
  error: string | null;
}
export interface EndRecord {
  end: string;
  /** The exit code the service sent with the word (WT_flash `Receipt.code`); absent in old rows. */
  code?: number;
  steps_used?: number;
  model_calls?: number;
  relooks?: number;
}
export interface Attached {
  calls: ModelCall[];
  end: EndRecord | null;
  steps: StepRecord[];
  says: Say[];
  asks: Ask[];
  stopped: string | null;
  chain: Chain;
  /** The episode log's `step_timing` and `episode_timing` rows so far (a service that does not send them leaves it out). */
  timing?: Record<string, unknown>[];
}
export interface Frame {
  camera: string;
  step: number;
  mime: "image/jpeg";
  data: Uint8Array;
}

export interface Envelope {
  message_type: string;
  message_id: string;
  evaluation_id: string;
  trial_id: string | null;
  step: number;
  payload: Record<string, unknown>;
}

/** The receipt's exit words (WT_flash contracts.REASON_WORDS). */
export const REASON_WORDS = [
  "held", "placed", "target_moved", "target_out_of_view", "wrong_object", "unreachable_this_arm",
  "blocked_by_other_arm", "slipped", "dropped", "no_feasible_candidate", "budget_spent", "model_unavailable",
] as const;

export const PUSHES = ["step", "model", "end", "timing", "say", "ask", "frame"] as const;
export type PushKind = (typeof PUSHES)[number];

export function newId(): string {
  return crypto.randomUUID().replace(/-/g, "");
}

export function makeFrame(type: string, evaluationId: string, payload: Record<string, unknown> = {}): Envelope {
  return { message_type: type, message_id: newId(), evaluation_id: evaluationId, trial_id: null, step: 0, payload };
}

export function pack(frame: Envelope): Uint8Array {
  return encode(frame);
}

export function unpack(data: ArrayBuffer | Uint8Array): Envelope {
  const value = decode(data) as Envelope;
  if (typeof value !== "object" || value === null || typeof value.message_type !== "string") {
    throw new Error("API frame must be a map with a message_type");
  }
  return value;
}

/** The address with the token as the one query field the server's admission reads; never shown or stored. */
export function withToken(address: string, token: string): string {
  const url = new URL(address);
  if (url.protocol !== "ws:" && url.protocol !== "wss:") throw new Error("the address must start with ws:// or wss://");
  if (url.username || url.password || url.search || url.hash) throw new Error("the address holds no credentials, query or fragment");
  if (token) url.searchParams.set("token", token);
  return url.toString();
}
