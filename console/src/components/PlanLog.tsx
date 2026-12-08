import { useEffect, useRef } from "react";
import { StepRecord } from "../protocol";
import { ExitChip } from "./ExitChip";

const seconds = (value: number | undefined) => (value === undefined ? "-" : value.toFixed(2));

/** What a block reported with its receipt: flags as key=value, evidence as key: value, steps used, holding. */
export function Details({ step }: { step: StepRecord }) {
  const flags = Object.entries(step.flags ?? {}).filter(([key]) => key !== "holding");
  const evidence = Object.entries(step.evidence ?? {});
  const holding = step.flags?.holding;
  return (
    <div className="details">
      {step.steps_used !== undefined && <span className="tag">steps used {step.steps_used}</span>}
      {holding !== undefined && <span className="tag">holding {holding}</span>}
      {flags.map(([key, value]) => (
        <span className="tag" key={`f${key}`}>{`${key}=${value}`}</span>
      ))}
      {evidence.map(([key, value]) => (
        <span className="tag evidence" key={`e${key}`}>{`${key}: ${value}`}</span>
      ))}
      {(step.tried ?? []).map((text) => (
        <span className="tag" key={`t${text}`}>{`tried ${text}`}</span>
      ))}
    </div>
  );
}

/** The plan: the statements that ran above the running one, the ones still planned below it. */
export function PlanLog({ steps, planned }: { steps: StepRecord[]; planned: string[] }) {
  const current = useRef<HTMLTableRowElement | null>(null);
  const running = [...steps].reverse().find((s) => s.status === "running")?.step;
  useEffect(() => {
    current.current?.scrollIntoView?.({ block: "nearest" });
  }, [running, steps.length]);
  return (
    <section className="panel" aria-label="Plan">
      <h2>Plan</h2>
      {steps.length === 0 && planned.length === 0 ? (
        <p className="muted">No statement has run yet.</p>
      ) : (
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Statement</th>
              <th>Status</th>
              <th>Exit word</th>
              <th>Model</th>
              <th>t model</th>
              <th>t exec</th>
              <th>t perception</th>
            </tr>
          </thead>
          <tbody>
            {steps.flatMap((s) => [
              <tr key={s.step} ref={s.step === running ? current : undefined} className={`status-${s.status}${s.step === running ? " current" : ""}`} aria-current={s.step === running ? "step" : undefined}>
                <td>{s.step}</td>
                <td className="mono">{s.statement}</td>
                <td>{s.status}</td>
                <td>
                  <ExitChip word={s.reason} />
                </td>
                <td>{s.model_response.model ?? ""}</td>
                <td>{seconds(s.time_model)}</td>
                <td>{seconds(s.time_exec)}</td>
                <td>{seconds(s.time_perception)}</td>
              </tr>,
              s.status !== "running" && (s.flags || s.evidence || s.steps_used !== undefined) ? (
                <tr key={`${s.step}d`} className="detail-row">
                  <td />
                  <td colSpan={7}>
                    <Details step={s} />
                  </td>
                </tr>
              ) : null,
            ])}
            {planned.map((text, i) => (
              <tr key={`p${i}`} className="status-planned">
                <td />
                <td className="mono">{text}</td>
                <td>planned</td>
                <td colSpan={5} />
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
