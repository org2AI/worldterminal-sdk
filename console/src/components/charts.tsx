import { StepTiming } from "../episodes";

export const PHASES = [
  { key: "modelS", label: "model", color: "#5b8def" },
  { key: "perceptionS", label: "perception", color: "#4db6ac" },
  { key: "planS", label: "plan", color: "#ffb74d" },
  { key: "execS", label: "exec", color: "#ba68c8" },
] as const;
const OTHER = "#5c6675";

const W = 480;
const H = 180;
const PAD = { l: 38, r: 8, t: 8, b: 22 };

/** A y axis from 0 to a rounded-up maximum with four gridlines. */
export function niceMax(value: number): number {
  if (value <= 0) return 1;
  const exp = 10 ** Math.floor(Math.log10(value));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * exp >= value) return m * exp;
  return 10 * exp;
}

function Axis({ max, unit }: { max: number; unit: string }) {
  return (
    <g className="axis">
      {[0, 1, 2, 3, 4].map((i) => {
        const y = PAD.t + ((H - PAD.t - PAD.b) * (4 - i)) / 4;
        return (
          <g key={i}>
            <line x1={PAD.l} x2={W - PAD.r} y1={y} y2={y} stroke="#2b3340" />
            <text x={PAD.l - 4} y={y + 3} textAnchor="end" fontSize="9" fill="#9aa6b8">
              {+((max * i) / 4).toPrecision(3)}
            </text>
          </g>
        );
      })}
      <text x={2} y={PAD.t + 2} fontSize="9" fill="#9aa6b8">{unit}</text>
    </g>
  );
}

/** One bar per statement, stacked model / perception / plan / exec seconds. A bar's title is its statement. */
export function StackedBars({ steps, max, onHover }: { steps: StepTiming[]; max: number; onHover?: (step: StepTiming | null) => void }) {
  const inner = { w: W - PAD.l - PAD.r, h: H - PAD.t - PAD.b };
  const slot = steps.length > 0 ? inner.w / steps.length : inner.w;
  const scale = (seconds: number) => (seconds / max) * inner.h;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Seconds per statement" className="chart">
      <Axis max={max} unit="s" />
      {steps.map((s, i) => {
        let y = PAD.t + inner.h;
        const x = PAD.l + i * slot + slot * 0.1;
        const parts = [...PHASES.map((p) => ({ label: p.label, color: p.color, value: s[p.key] })), { label: "other", color: OTHER, value: s.otherS }];
        return (
          <g key={s.step} data-step={s.step} onMouseEnter={() => onHover?.(s)} onMouseLeave={() => onHover?.(null)}>
            <title>{`${s.step}. ${s.statement}\n${s.stepS.toFixed(2)} s`}</title>
            <rect x={PAD.l + i * slot} y={PAD.t} width={slot} height={inner.h} fill="transparent" />
            {parts.map((part) => {
              const h = scale(part.value);
              y -= h;
              return h > 0 ? <rect key={part.label} x={x} y={y} width={slot * 0.8} height={h} fill={part.color} data-phase={part.label} /> : null;
            })}
            {(steps.length <= 24 || i % Math.ceil(steps.length / 24) === 0) && (
              <text x={x + slot * 0.4} y={H - 8} textAnchor="middle" fontSize="9" fill="#9aa6b8">{s.step}</text>
            )}
          </g>
        );
      })}
    </svg>
  );
}

export interface Line {
  label: string;
  color: string;
  values: number[];
}

/** Lines over statement numbers 1..n sharing one y axis from 0. */
export function LineChart({ lines, unit, label, max }: { lines: Line[]; unit: string; label: string; max?: number }) {
  const n = Math.max(0, ...lines.map((l) => l.values.length));
  const top = max ?? niceMax(Math.max(0, ...lines.flatMap((l) => l.values)));
  const inner = { w: W - PAD.l - PAD.r, h: H - PAD.t - PAD.b };
  const x = (i: number) => PAD.l + (n <= 1 ? inner.w / 2 : (inner.w * i) / (n - 1));
  const y = (v: number) => PAD.t + inner.h - (v / top) * inner.h;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label} className="chart">
      <Axis max={top} unit={unit} />
      {lines.map((line) => (
        <g key={line.label}>
          <polyline fill="none" stroke={line.color} strokeWidth="2" points={line.values.map((v, i) => `${x(i)},${y(v)}`).join(" ")} />
          {line.values.map((v, i) => (
            <circle key={i} cx={x(i)} cy={y(v)} r="2.5" fill={line.color}>
              <title>{`${line.label}, statement ${i + 1}: ${+v.toPrecision(3)} ${unit}`}</title>
            </circle>
          ))}
        </g>
      ))}
      <text x={W - PAD.r} y={H - 8} textAnchor="end" fontSize="9" fill="#9aa6b8">statement</text>
    </svg>
  );
}

export function Legend({ items }: { items: { label: string; color: string }[] }) {
  return (
    <p className="legend">
      {items.map((item) => (
        <span key={item.label}>
          <i style={{ background: item.color }} />
          {item.label}
        </span>
      ))}
    </p>
  );
}

export const LEGEND = [...PHASES.map((p) => ({ label: p.label, color: p.color })), { label: "other", color: OTHER }];
