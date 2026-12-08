import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { CameraPanel } from "./components/CameraPanel";
import { ConnectionPanel } from "./components/ConnectionPanel";
import { Controls } from "./components/Controls";
import { ExitChip } from "./components/ExitChip";
import { ModelPanel } from "./components/ModelPanel";
import { PlanLog } from "./components/PlanLog";
import { OperatorConnection } from "./connection";
import { Attached, EndRecord, Frame, ModelCall, SessionInfo, StepRecord, Ask, Say } from "./protocol";
import { buildEpisodes } from "./episodes";
import { TimingView } from "./components/TimingView";
import { initial, pictureUrl, reduce } from "./state";

/** How often the console asks the server for fresh camera pictures: the operator's own choice, in milliseconds. */
const PREVIEW_CHOICES = [500, 1000, 2000, 5000];

export default function App() {
  const [state, dispatch] = useReducer(reduce, initial);
  const connection = useRef<OperatorConnection | null>(null);
  const urls = useRef<Record<string, string>>({});
  const [previewMs, setPreviewMs] = useState(PREVIEW_CHOICES[1]);
  const [view, setView] = useState<"operate" | "timing">("operate");
  const liveEpisodes = useMemo(() => buildEpisodes(state.log), [state.log]);

  const fail = useCallback((error: unknown) => dispatch({ type: "closed", error: (error as Error).message }), []);

  const connect = useCallback(async (address: string, token: string) => {
    dispatch({ type: "connecting" });
    try {
      const next = new OperatorConnection(
        address,
        token,
        (kind, payload) => {
          if (kind === "step") dispatch({ type: "step", record: payload as unknown as StepRecord });
          else if (kind === "model") dispatch({ type: "model", call: payload as unknown as ModelCall });
          else if (kind === "timing") dispatch({ type: "timing", row: payload });
          else if (kind === "end") dispatch({ type: "end", end: payload as unknown as EndRecord });
          else if (kind === "say") dispatch({ type: "say", say: payload as unknown as Say });
          else if (kind === "ask") dispatch({ type: "ask", ask: payload as unknown as Ask });
          else {
            const frame = payload as unknown as Frame;
            const old = urls.current[frame.camera];
            const url = pictureUrl(frame);
            urls.current[frame.camera] = url;
            if (old) URL.revokeObjectURL(old);
            dispatch({ type: "frame", camera: frame.camera, url, step: frame.step });
          }
        },
        () => dispatch({ type: "closed" }),
      );
      connection.current = next;
      await next.opened();
      const ack = await next.request("operator_hello");
      dispatch({ type: "open", setup: String(ack.setup), sessions: ack.sessions as SessionInfo[] });
    } catch (error) {
      connection.current?.close();
      connection.current = null;
      fail(error);
    }
  }, [fail]);

  const attach = useCallback(async (id: string) => {
    const link = connection.current;
    if (!link) return;
    try {
      link.evaluationId = id;
      const snapshot = (await link.request("attach", { evaluation_id: id })) as unknown as Attached;
      dispatch({ type: "attached", id, snapshot });
    } catch (error) {
      fail(error);
    }
  }, [fail]);

  const refresh = useCallback(async () => {
    try {
      const reply = await connection.current?.request("sessions");
      if (reply) dispatch({ type: "sessions", sessions: reply.sessions as SessionInfo[] });
    } catch (error) {
      fail(error);
    }
  }, [fail]);

  const send = useCallback(async (type: string, payload: Record<string, unknown> = {}) => {
    try {
      return await connection.current?.request(type, payload);
    } catch (error) {
      dispatch({ type: "closed", error: (error as Error).message });
      return undefined;
    }
  }, []);

  useEffect(() => {
    if (!state.attached || state.link !== "open") return;
    const ask = () => void connection.current?.request("frames", {}).catch(() => undefined);
    ask();
    const timer = setInterval(ask, previewMs);
    return () => clearInterval(timer);
  }, [state.attached, state.link, previewMs]);

  const cameras = Object.keys(state.frames);
  return (
    <main>
      <header>
        <h1>WorldTerminal console</h1>
        {state.attached && (
          <span className="exit" aria-label="Episode exit word">
            Episode: {state.stopped ? <ExitChip word={state.stopped} /> : state.end ? <ExitChip word={state.end.end} /> : "running"}
          </span>
        )}
        <label className="inline">
          Preview every
          <select value={previewMs} onChange={(e) => setPreviewMs(Number(e.target.value))}>
            {PREVIEW_CHOICES.map((ms) => (
              <option key={ms} value={ms}>
                {ms} ms
              </option>
            ))}
          </select>
        </label>
      </header>
      <nav className="tabs" aria-label="View">
        {(["operate", "timing"] as const).map((name) => (
          <button key={name} aria-pressed={view === name} onClick={() => setView(name)}>
            {name === "operate" ? "Operate" : "Timing"}
          </button>
        ))}
      </nav>
      {view === "timing" && <TimingView live={liveEpisodes} />}
      <div className="layout" hidden={view !== "operate"}>
        <ConnectionPanel
          link={state.link}
          error={state.error}
          setup={state.setup}
          sessions={state.sessions}
          attached={state.attached}
          chain={state.chain}
          onConnect={connect}
          onDisconnect={() => connection.current?.close()}
          onAttach={attach}
          onRefresh={refresh}
        />
        <div className="stack">
          <CameraPanel frames={state.frames} current={state.steps[state.steps.length - 1]} cameras={cameras} />
          <PlanLog steps={state.steps} planned={state.planned} />
          <ModelPanel calls={state.calls} />
        </div>
        <Controls
          attached={state.attached !== null}
          stopped={state.stopped}
          asks={state.asks}
          says={state.says}
          onStop={async () => {
            const reply = await send("stop");
            if (reply) dispatch({ type: "stopped", reason: String(reply.reason) });
          }}
          onSubmit={(kind, text) => void send("submit", { kind, text })}
          onAnswer={async (askId, text) => {
            if (await send("answer", { ask_id: askId, text })) dispatch({ type: "answered", askId });
          }}
        />
      </div>
    </main>
  );
}
