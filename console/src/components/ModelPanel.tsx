import { ModelCall } from "../protocol";

const n = (value: number | undefined) => (value ?? 0).toLocaleString("en-US");

/** Every model call: who answered, seconds and tokens (cache read and write), the parsed statements, the raw text. */
export function ModelPanel({ calls }: { calls: ModelCall[] }) {
  return (
    <section className="panel" aria-label="Model calls">
      <h2>Model calls</h2>
      {calls.length === 0 && <p className="muted">The model has not been called yet.</p>}
      {calls.map((call, i) => (
        <article className="call" key={i}>
          <header>
            <strong>
              {call.call ?? "-"} {call.purpose ?? ""}
            </strong>
            <span className={call.model ? "chip chip-good" : "chip chip-hard"}>{call.model ?? "no answer"}</span>
            <span className="muted">{call.seconds.toFixed(2)} s</span>
            <span className="muted">
              in {n(call.usage.input_tokens)} / out {n(call.usage.output_tokens)} / cache read {n(call.usage.cache_read_input_tokens)} / cache write{" "}
              {n(call.usage.cache_creation_input_tokens)}
            </span>
          </header>
          {call.error && <p className="error">{call.error}</p>}
          {call.statements.length > 0 && (
            <ol className="parsed" aria-label="Parsed statements">
              {call.statements.map((text, j) => (
                <li key={j} className="mono">
                  {text}
                </li>
              ))}
              {call.finished && <li className="mono muted">finish</li>}
            </ol>
          )}
          {call.rejected.map((r, j) => (
            <p key={j} className="error mono">{`rejected: ${r.line} (${r.why})`}</p>
          ))}
          {call.output !== null && (
            <details>
              <summary>Raw output</summary>
              <pre>{call.output}</pre>
            </details>
          )}
        </article>
      ))}
    </section>
  );
}
