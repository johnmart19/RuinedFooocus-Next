import React, { useMemo, useRef, useState } from "react";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";

type CurveChannelKey = "curve_master" | "curve_red" | "curve_green" | "curve_blue";
type CurvePoint = [number, number];
export type CurvesState = Record<CurveChannelKey, CurvePoint[]>;
export type CurveInterpolation = "monotone_cubic" | "linear";

interface CurvesEditorProps {
  curves: CurvesState;
  onChange: (curves: CurvesState) => void;
  interpolation: CurveInterpolation;
  onInterpolationChange: (val: CurveInterpolation) => void;
  interpolationOptions?: string[];
}

const SVG_W = 240;
const SVG_H = 160;
const PAD = 10;
const PLOT_W = SVG_W - PAD * 2;
const PLOT_H = SVG_H - PAD * 2;
const MIN_X_GAP = 0.01;
const MAX_POINTS = 32;

const clamp01 = (v: number): number => Math.min(1, Math.max(0, Number(v.toFixed(3))));

function evaluateMonotoneCubic(points: CurvePoint[], x: number): number {
  const n = points.length;
  if (n === 0) return x;
  if (x <= points[0][0]) return points[0][1];
  if (x >= points[n - 1][0]) return points[n - 1][1];
  if (n === 2) {
    const t = (x - points[0][0]) / Math.max(1e-6, points[1][0] - points[0][0]);
    return points[0][1] + t * (points[1][1] - points[0][1]);
  }

  // Fritsch-Carlson monotone cubic Hermite interpolation
  const h: number[] = [];
  const d: number[] = [];
  for (let i = 0; i < n - 1; i++) {
    const dx = Math.max(1e-6, points[i + 1][0] - points[i][0]);
    h.push(dx);
    d.push((points[i + 1][1] - points[i][1]) / dx);
  }
  const m: number[] = new Array(n).fill(0);
  m[0] = d[0];
  m[n - 1] = d[n - 2];
  for (let i = 1; i < n - 1; i++) {
    if (d[i - 1] * d[i] <= 0) {
      m[i] = 0;
    } else {
      const w1 = 2 * h[i] + h[i - 1];
      const w2 = h[i] + 2 * h[i - 1];
      m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
    }
  }
  for (let i = 0; i < n - 1; i++) {
    if (Math.abs(d[i]) < 1e-6) {
      m[i] = 0;
      m[i + 1] = 0;
    } else {
      const a = m[i] / d[i];
      const b = m[i + 1] / d[i];
      const s = a * a + b * b;
      if (s > 9) {
        const k = 3 / Math.sqrt(s);
        m[i] = k * a * d[i];
        m[i + 1] = k * b * d[i];
      }
    }
  }

  let seg = 0;
  for (let i = 0; i < n - 1; i++) {
    if (x >= points[i][0] && x <= points[i + 1][0]) {
      seg = i;
      break;
    }
  }
  const t = (x - points[seg][0]) / h[seg];
  const t2 = t * t;
  const t3 = t2 * t;
  const h00 = 2 * t3 - 3 * t2 + 1;
  const h10 = t3 - 2 * t2 + t;
  const h01 = -2 * t3 + 3 * t2;
  const h11 = t3 - t2;
  return clamp01(
    h00 * points[seg][1] +
      h10 * h[seg] * m[seg] +
      h01 * points[seg + 1][1] +
      h11 * h[seg] * m[seg + 1],
  );
}

function evaluateLinear(points: CurvePoint[], x: number): number {
  const n = points.length;
  if (x <= points[0][0]) return points[0][1];
  if (x >= points[n - 1][0]) return points[n - 1][1];
  for (let i = 0; i < n - 1; i++) {
    if (x >= points[i][0] && x <= points[i + 1][0]) {
      const t = (x - points[i][0]) / Math.max(1e-6, points[i + 1][0] - points[i][0]);
      return points[i][1] + t * (points[i + 1][1] - points[i][1]);
    }
  }
  return x;
}

const isIdentityCurve = (pts: CurvePoint[]): boolean =>
  pts.length === 2 && pts[0][0] === 0 && pts[0][1] === 0 && pts[1][0] === 1 && pts[1][1] === 1;

const INTERPOLATIONS = ["monotone_cubic", "linear"];

export const CurvesEditor: React.FC<CurvesEditorProps> = ({
  curves,
  onChange,
  interpolation,
  onInterpolationChange,
  interpolationOptions = INTERPOLATIONS,
}) => {
  const { t } = useI18n();
  const [channel, setChannel] = useState<CurveChannelKey>("curve_master");
  const [dragIndex, setDragIndex] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const channels: Array<{ key: CurveChannelKey; label: string; stroke: string }> = [
    { key: "curve_master", label: t("Master"), stroke: "#f8fafc" },
    { key: "curve_red", label: t("Red"), stroke: "#ef4444" },
    { key: "curve_green", label: t("Green"), stroke: "#22c55e" },
    { key: "curve_blue", label: t("Blue"), stroke: "#3b82f6" },
  ];

  const activeMeta = channels.find((c) => c.key === channel) || channels[0];
  const activePoints = curves[channel];

  const polyline = useMemo(() => {
    const samples = 64;
    const coords: string[] = [];
    for (let i = 0; i <= samples; i++) {
      const x = i / samples;
      const y =
        interpolation === "linear"
          ? evaluateLinear(activePoints, x)
          : evaluateMonotoneCubic(activePoints, x);
      const px = PAD + x * PLOT_W;
      const py = PAD + (1 - y) * PLOT_H;
      coords.push(`${px.toFixed(1)},${py.toFixed(1)}`);
    }
    return coords.join(" ");
  }, [activePoints, interpolation]);

  const setChannelPoints = (next: CurvePoint[]) => {
    onChange({
      ...curves,
      [channel]: next,
    });
  };

  const clientToNormalized = (clientX: number, clientY: number): CurvePoint => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return [0.5, 0.5];
    const svgX = ((clientX - rect.left) / rect.width) * SVG_W;
    const svgY = ((clientY - rect.top) / rect.height) * SVG_H;
    const nx = clamp01((svgX - PAD) / PLOT_W);
    const ny = clamp01(1 - (svgY - PAD) / PLOT_H);
    return [nx, ny];
  };

  const updatePointAt = (index: number, nextX: number, nextY: number) => {
    const updated = activePoints.map((pt, i) => {
      if (i !== index) return pt;
      if (i === 0) return [0, clamp01(nextY)] as CurvePoint;
      if (i === activePoints.length - 1) return [1, clamp01(nextY)] as CurvePoint;
      const minX = activePoints[i - 1][0] + MIN_X_GAP;
      const maxX = activePoints[i + 1][0] - MIN_X_GAP;
      const clampedX = Math.min(maxX, Math.max(minX, Number(nextX.toFixed(3))));
      return [clampedX, clamp01(nextY)] as CurvePoint;
    });
    setChannelPoints(updated);
  };

  const removePointAt = (index: number) => {
    if (index <= 0 || index >= activePoints.length - 1) return;
    setChannelPoints(activePoints.filter((_, i) => i !== index));
  };

  const addPoint = (x: number, y: number) => {
    if (activePoints.length >= MAX_POINTS) return;
    const clampedX = Math.min(1 - MIN_X_GAP, Math.max(MIN_X_GAP, Number(x.toFixed(3))));
    const clampedY = clamp01(y);
    // Avoid colliding with an existing x coordinate within MIN_X_GAP
    const tooClose = activePoints.some((pt) => Math.abs(pt[0] - clampedX) < MIN_X_GAP);
    if (tooClose) return;
    const next = [...activePoints, [clampedX, clampedY] as CurvePoint].sort((a, b) => a[0] - b[0]);
    setChannelPoints(next);
  };

  const handleAddMidpoint = () => {
    if (activePoints.length >= MAX_POINTS) return;
    let bestIdx = 0;
    let bestGap = 0;
    for (let i = 0; i < activePoints.length - 1; i++) {
      const gap = activePoints[i + 1][0] - activePoints[i][0];
      if (gap > bestGap) {
        bestGap = gap;
        bestIdx = i;
      }
    }
    if (bestGap < MIN_X_GAP * 2) return;
    const midX = Number(((activePoints[bestIdx][0] + activePoints[bestIdx + 1][0]) / 2).toFixed(3));
    const midY =
      interpolation === "linear"
        ? evaluateLinear(activePoints, midX)
        : evaluateMonotoneCubic(activePoints, midX);
    addPoint(midX, midY);
  };

  return (
    <div className="space-y-2.5 text-xs">
      <div className="flex gap-1">
        {channels.map((ch) => {
          const modified = !isIdentityCurve(curves[ch.key]);
          const active = channel === ch.key;
          return (
            <button
              key={ch.key}
              type="button"
              onClick={() => setChannel(ch.key)}
              className={`flex-1 py-1 px-1.5 rounded flex items-center justify-center gap-1 cursor-pointer ${
                active
                  ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] font-semibold"
                  : "rf-btn-secondary"
              }`}
            >
              <span
                className="w-2 h-2 rounded-full shrink-0"
                style={{ backgroundColor: ch.stroke }}
              />
              <span>{ch.label}</span>
              {modified && <span className="text-[0.625rem]">*</span>}
            </button>
          );
        })}
      </div>

      <svg
        ref={svgRef}
        viewBox={`0 0 ${SVG_W} ${SVG_H}`}
        className="w-full h-36 rounded-lg bg-slate-950/90 border border-[var(--rf-border)] select-none touch-none cursor-crosshair"
        onPointerDown={(e) => {
          if (dragIndex !== null) return;
          const [nx, ny] = clientToNormalized(e.clientX, e.clientY);
          addPoint(nx, ny);
        }}
        onPointerMove={(e) => {
          if (dragIndex === null) return;
          const [nx, ny] = clientToNormalized(e.clientX, e.clientY);
          updatePointAt(dragIndex, nx, ny);
        }}
        onPointerUp={() => setDragIndex(null)}
        onPointerCancel={() => setDragIndex(null)}
      >
        {[0.25, 0.5, 0.75].map((frac) => (
          <g key={frac}>
            <line
              x1={PAD + frac * PLOT_W}
              y1={PAD}
              x2={PAD + frac * PLOT_W}
              y2={PAD + PLOT_H}
              stroke="rgba(148,163,184,0.2)"
              strokeWidth="1"
            />
            <line
              x1={PAD}
              y1={PAD + frac * PLOT_H}
              x2={PAD + PLOT_W}
              y2={PAD + frac * PLOT_H}
              stroke="rgba(148,163,184,0.2)"
              strokeWidth="1"
            />
          </g>
        ))}
        <rect
          x={PAD}
          y={PAD}
          width={PLOT_W}
          height={PLOT_H}
          fill="none"
          stroke="rgba(148,163,184,0.35)"
          strokeWidth="1"
        />
        <line
          x1={PAD}
          y1={PAD + PLOT_H}
          x2={PAD + PLOT_W}
          y2={PAD}
          stroke="rgba(148,163,184,0.35)"
          strokeDasharray="3 3"
          strokeWidth="1"
        />
        <polyline fill="none" stroke={activeMeta.stroke} strokeWidth="2" points={polyline} />
        {activePoints.map(([x, y], idx) => {
          const cx = PAD + x * PLOT_W;
          const cy = PAD + (1 - y) * PLOT_H;
          return (
            <circle
              key={`${idx}-${activePoints.length}`}
              cx={cx}
              cy={cy}
              r={5}
              fill={activeMeta.stroke}
              stroke="#0f172a"
              strokeWidth="1.5"
              className="cursor-grab active:cursor-grabbing"
              onPointerDown={(e) => {
                e.stopPropagation();
                (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
                setDragIndex(idx);
              }}
              onDoubleClick={(e) => {
                e.stopPropagation();
                removePointAt(idx);
              }}
            />
          );
        })}
      </svg>

      <div className="text-[0.6875rem] text-[var(--rf-text-dim)]">
        {t(
          "Click the graph to add a point, drag points to shape the curve, or double-click an interior point to remove it.",
        )}
      </div>

      <div className="space-y-1 max-h-36 overflow-y-auto pr-0.5">
        {activePoints.map(([x, y], idx) => {
          const isEndpoint = idx === 0 || idx === activePoints.length - 1;
          const minX = isEndpoint ? x : activePoints[idx - 1][0] + MIN_X_GAP;
          const maxX = isEndpoint ? x : activePoints[idx + 1][0] - MIN_X_GAP;
          return (
            <div key={idx} className="flex items-center gap-1.5">
              <span className="w-10 text-[0.6875rem] text-[var(--rf-text-dim)] font-mono">
                #{idx + 1}
              </span>
              <input
                type="number"
                aria-label={`${activeMeta.label} ${t("In")} ${idx + 1}`}
                disabled={isEndpoint}
                min={minX}
                max={maxX}
                step={0.01}
                value={Number(x.toFixed(2))}
                onChange={(e) => updatePointAt(idx, Number(e.target.value), y)}
                className="rf-input flex-1 px-1.5 py-0.5 text-[0.6875rem] disabled:opacity-60"
              />
              <span className="text-[var(--rf-text-dim)]">-&gt;</span>
              <input
                type="number"
                aria-label={`${activeMeta.label} ${t("Out")} ${idx + 1}`}
                min={0}
                max={1}
                step={0.01}
                value={Number(y.toFixed(2))}
                onChange={(e) => updatePointAt(idx, x, Number(e.target.value))}
                className="rf-input flex-1 px-1.5 py-0.5 text-[0.6875rem]"
              />
              <button
                type="button"
                disabled={isEndpoint}
                onClick={() => removePointAt(idx)}
                title={t("Remove point")}
                className="rf-btn-secondary px-1.5 py-0.5 text-[0.6875rem] disabled:opacity-30 cursor-pointer"
              >
                ×
              </button>
            </div>
          );
        })}
      </div>

      <div className="flex flex-wrap gap-1.5">
        <button
          type="button"
          disabled={activePoints.length >= MAX_POINTS}
          onClick={handleAddMidpoint}
          className="rf-btn-secondary px-2 py-1 text-[0.6875rem] cursor-pointer disabled:opacity-40"
        >
          {t("Add midpoint")}
        </button>
        <button
          type="button"
          onClick={() =>
            setChannelPoints([
              [0, 0],
              [1, 1],
            ])
          }
          className="rf-btn-secondary px-2 py-1 text-[0.6875rem] cursor-pointer"
        >
          {t("Reset channel")}
        </button>
        <button
          type="button"
          onClick={() =>
            onChange({
              curve_master: [
                [0, 0],
                [1, 1],
              ],
              curve_red: [
                [0, 0],
                [1, 1],
              ],
              curve_green: [
                [0, 0],
                [1, 1],
              ],
              curve_blue: [
                [0, 0],
                [1, 1],
              ],
            })
          }
          className="rf-btn-secondary px-2 py-1 text-[0.6875rem] cursor-pointer"
        >
          {t("Reset all")}
        </button>
      </div>

      <div className="space-y-1">
        <label className="text-[0.6875rem] text-[var(--rf-text-dim)]">{t("Interpolation")}</label>
        <RfSelect
          size="sm"
          value={interpolation}
          onChange={(val) => onInterpolationChange(val as CurveInterpolation)}
          searchable={false}
          options={interpolationOptions.map((mode) => ({
            value: mode,
            label: mode === "linear" ? t("Linear") : t("Monotone cubic"),
          }))}
          className="w-full"
        />
      </div>
    </div>
  );
};
