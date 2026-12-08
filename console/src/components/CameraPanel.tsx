import { StepRecord } from "../protocol";

interface Props {
  frames: Record<string, { url: string; step: number }>;
  current: StepRecord | undefined;
  cameras: string[];
}

/** The latest picture of each camera, with the statement being run and its receipt written over it. */
export function overlayText(record: StepRecord | undefined): string[] {
  if (!record) return ["no statement yet"];
  const lines = [`${record.step}. ${record.statement}`];
  if (record.status === "running") lines.push("running");
  else lines.push(`${record.status}${record.reason ? `: ${record.reason}` : ""}`);
  return lines;
}

export function CameraPanel({ frames, current, cameras }: Props) {
  const lines = overlayText(current);
  return (
    <section className="panel" aria-label="Cameras">
      <h2>Cameras</h2>
      <div className="cameras">
        {cameras.length === 0 && <p className="muted">Attach to a session to see its cameras.</p>}
        {cameras.map((name) => (
          <figure key={name} className="camera">
            <div className="picture">
              {frames[name] ? <img alt={`${name} camera`} src={frames[name].url} /> : <div className="blank">no picture yet</div>}
              <div className="overlay" aria-label={`${name} overlay`}>
                {lines.map((line, i) => (
                  <div key={i}>{line}</div>
                ))}
              </div>
            </div>
            <figcaption>
              {name}
              {frames[name] ? ` (env step ${frames[name].step})` : ""}
            </figcaption>
          </figure>
        ))}
      </div>
    </section>
  );
}
