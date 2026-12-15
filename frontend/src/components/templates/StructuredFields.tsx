import {
  useEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { ArrowDown, ArrowUp, Plus, RotateCcw, Trash2 } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";
import {
  addCurvePoint,
  boxFromCorners,
  clampBox,
  curveSamples,
  isPalette,
  MAX_COLORS,
  REGION_COLORS,
  moveBox,
  moveColor,
  moveCurvePoint,
  removeCurvePoint,
  resizeBox,
  type Box,
  type Curve,
  type Extent,
} from "@/lib/structuredValues";

const ACCENT = "var(--rf-accent)";

/** A 24 × 24 px (at least) icon button with a name, focus ring and disabled state. */
export function IconButton({
  label,
  onClick,
  disabled,
  danger,
  children,
}: {
  label: string;
  onClick: () => void;
  disabled?: boolean;
  danger?: boolean;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      disabled={disabled}
      onClick={onClick}
      className={`min-w-7 min-h-7 inline-flex items-center justify-center rounded-md border border-[var(--rf-border)] text-[var(--rf-text-muted)] cursor-pointer focus-visible:outline-2 focus-visible:outline-[var(--rf-accent)] disabled:opacity-35 disabled:cursor-not-allowed ${
        danger
          ? "hover:text-[var(--rf-danger)] hover:border-[var(--rf-danger)]"
          : "hover:text-[var(--rf-text)] hover:border-[var(--rf-border-strong)]"
      }`}
    >
      {children}
    </button>
  );
}

/**
 * A number typed freely: a blank or half-typed value stays while editing and is
 * committed on Enter or leaving the field (if it is a number); Escape restores
 * the value. The limits show below while the typed value is outside them.
 */
export function NumberField({
  label,
  value,
  min,
  max,
  step = 1,
  onCommit,
}: {
  label: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  onCommit: (value: number) => void;
}) {
  const { t } = useI18n();
  const [draft, setDraft] = useState<string | null>(null);
  const commit = () => {
    if (draft === null) return;
    const next = Number(draft);
    if (draft.trim() !== "" && Number.isFinite(next)) onCommit(next);
    setDraft(null);
  };
  const typed = draft === null ? null : Number(draft);
  const outside =
    typed !== null &&
    draft!.trim() !== "" &&
    ((min !== undefined && typed < min) || (max !== undefined && typed > max));
  return (
    <label className="block text-[0.6875rem] text-[var(--rf-text-dim)]">
      {label}
      <input
        type="text"
        inputMode="decimal"
        value={draft ?? String(value)}
        aria-invalid={outside || undefined}
        onFocus={(e) => e.target.select()}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            commit();
          } else if (e.key === "Escape" && draft !== null) {
            // Restores the value; the dialog stays open.
            e.preventDefault();
            e.stopPropagation();
            setDraft(null);
          } else if ((e.key === "ArrowUp" || e.key === "ArrowDown") && draft === null) {
            e.preventDefault();
            onCommit(value + (e.key === "ArrowUp" ? step : -step) * (e.shiftKey ? 10 : 1));
          }
        }}
        className="rf-input w-full px-2 py-1.5 text-xs tabular-nums"
      />
      {outside && (
        <span className="block text-[0.625rem] text-[var(--rf-warning)]">
          {t("From {min} to {max}; kept inside on Enter.", { min: min ?? "", max: max ?? "" })}
        </span>
      )}
    </label>
  );
}

/** Image-pixel position of a pointer event inside an SVG drawn in pixels. */
function svgPoint(svg: SVGSVGElement, event: { clientX: number; clientY: number }) {
  const matrix = svg.getScreenCTM();
  if (!matrix) return { x: 0, y: 0 };
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
  return { x: point.x, y: point.y };
}

type Drag =
  | { mode: "move" | "resize"; index: number; start: { x: number; y: number }; box: Box }
  | { mode: "draw"; start: { x: number; y: number } };

/**
 * Boxes in image pixels on a canvas of ``extent`` (with the source beneath when
 * given). Larger boxes are drawn first, so a box inside another stays
 * clickable; Alt+click picks the next box under the pointer. Drag a box to move
 * it, its corner handle to resize, empty space to draw (when ``onDraw``). With
 * the canvas focused, arrow keys move the selected box and Alt+arrows resize it
 * (Shift: 10 steps). Coordinates stay whole source pixels at any zoom.
 */
export function BoxCanvas({
  extent,
  boxes,
  names,
  selected,
  onSelect,
  onChange,
  onDraw,
  label,
  backdrop,
  interactive = true,
  className = "",
}: {
  extent: Extent;
  boxes: Box[];
  names?: string[];
  selected: number;
  onSelect?: (index: number) => void;
  onChange?: (index: number, box: Box) => void;
  onDraw?: (box: Box) => void;
  label: string;
  backdrop?: string | null;
  interactive?: boolean;
  className?: string;
}) {
  const svgRef = useRef<SVGSVGElement>(null);
  const [drag, setDrag] = useState<Drag | null>(null);
  const [drawn, setDrawn] = useState<Box | null>(null);
  // Image pixels per screen pixel, so labels and handles keep a readable,
  // grabbable size whatever the canvas is scaled to.
  const [perPixel, setPerPixel] = useState(1);
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const measure = () => {
      const { width, height } = svg.getBoundingClientRect();
      if (width > 0 && height > 0) {
        setPerPixel(Math.max(extent.width / width, extent.height / height));
      }
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(svg);
    return () => observer.disconnect();
  }, [extent.width, extent.height]);
  const unit = (interactive ? 12 : 8) * perPixel;
  const order = boxes
    .map((box, index) => ({ box, index }))
    .sort((a, b) => b.box.width * b.box.height - a.box.width * a.box.height);

  const begin = (event: ReactPointerEvent, next: Drag) => {
    event.stopPropagation();
    (event.target as Element).setPointerCapture?.(event.pointerId);
    setDrag(next);
  };
  const onMove = (event: ReactPointerEvent) => {
    if (!drag || !svgRef.current) return;
    const at = svgPoint(svgRef.current, event);
    if (drag.mode === "draw") {
      setDrawn(boxFromCorners(drag.start, at, extent));
      return;
    }
    const dx = at.x - drag.start.x;
    const dy = at.y - drag.start.y;
    onChange?.(
      drag.index,
      drag.mode === "move"
        ? moveBox(drag.box, dx, dy, extent)
        : resizeBox(drag.box, dx, dy, extent),
    );
  };
  const end = () => {
    if (drag?.mode === "draw" && drawn && drawn.width > unit && drawn.height > unit)
      onDraw?.(drawn);
    setDrag(null);
    setDrawn(null);
  };
  const onKey = (event: KeyboardEvent<SVGSVGElement>) => {
    const box = boxes[selected];
    if (!box || !onChange) return;
    const step = Math.max(1, Math.round(extent.width / 200)) * (event.shiftKey ? 10 : 1);
    const moves: Record<string, [number, number]> = {
      ArrowLeft: [-step, 0],
      ArrowRight: [step, 0],
      ArrowUp: [0, -step],
      ArrowDown: [0, step],
    };
    if (!(event.key in moves)) return;
    event.preventDefault();
    const [dx, dy] = moves[event.key];
    onChange(
      selected,
      event.altKey ? resizeBox(box, dx, dy, extent) : moveBox(box, dx, dy, extent),
    );
  };

  return (
    <svg
      ref={svgRef}
      role={interactive ? "application" : "img"}
      aria-label={label}
      tabIndex={interactive ? 0 : -1}
      viewBox={`0 0 ${extent.width} ${extent.height}`}
      preserveAspectRatio="xMidYMid meet"
      className={`rounded-md bg-[var(--rf-bg-input)] touch-none select-none focus-visible:outline-2 focus-visible:outline-[var(--rf-accent)] ${className}`}
      onKeyDown={interactive ? onKey : undefined}
      onPointerDown={(event) => {
        if (!interactive || !onDraw || !svgRef.current) return;
        const start = svgPoint(svgRef.current, event);
        (event.target as Element).setPointerCapture?.(event.pointerId);
        setDrag({ mode: "draw", start });
      }}
      onPointerMove={interactive ? onMove : undefined}
      onPointerUp={interactive ? end : undefined}
      onPointerCancel={interactive ? end : undefined}
    >
      {backdrop && (
        <image
          href={backdrop}
          x={0}
          y={0}
          width={extent.width}
          height={extent.height}
          preserveAspectRatio="none"
          opacity={0.85}
        />
      )}
      <rect
        x={0}
        y={0}
        width={extent.width}
        height={extent.height}
        fill="none"
        stroke="rgba(255,255,255,0.25)"
        strokeDasharray="6 4"
        vectorEffect="non-scaling-stroke"
      />
      {order.map(({ box, index }) => {
        const color = REGION_COLORS[index % REGION_COLORS.length];
        const active = index === selected;
        const name = names?.[index] ?? String(index + 1);
        const tag = interactive ? unit * 1.1 : Math.min(unit, box.height / 2, box.width / 2);
        return (
          <g key={index}>
            <rect
              x={box.x}
              y={box.y}
              width={box.width}
              height={box.height}
              fill={active ? `${color}33` : `${color}14`}
              stroke={color}
              strokeWidth={active ? 3 : 1.5}
              vectorEffect="non-scaling-stroke"
              className={interactive ? "cursor-move" : undefined}
              onPointerDown={(event) => {
                if (!interactive || !svgRef.current) return;
                const at = svgPoint(svgRef.current, event);
                if (event.altKey) {
                  // The next box under the pointer, for boxes that overlap.
                  const under = boxes
                    .map((b, i) => ({ b, i }))
                    .filter(
                      ({ b }) =>
                        at.x >= b.x &&
                        at.x <= b.x + b.width &&
                        at.y >= b.y &&
                        at.y <= b.y + b.height,
                    )
                    .map(({ i }) => i);
                  const next = under[(under.indexOf(selected) + 1) % under.length];
                  event.stopPropagation();
                  onSelect?.(next ?? index);
                  return;
                }
                onSelect?.(index);
                begin(event, { mode: "move", index, start: at, box });
              }}
            />
            <g pointerEvents="none">
              <rect
                x={box.x}
                y={box.y}
                width={tag * Math.max(1.4, name.length * 0.62)}
                height={tag * 1.3}
                fill={color}
              />
              <text
                x={box.x + tag * 0.3}
                y={box.y + tag}
                fontSize={tag}
                fontWeight={600}
                fill="#141414"
              >
                {name}
              </text>
            </g>
            {interactive && active && (
              <rect
                x={box.x + box.width - unit}
                y={box.y + box.height - unit}
                width={unit}
                height={unit}
                fill={color}
                stroke="#141414"
                vectorEffect="non-scaling-stroke"
                className="cursor-nwse-resize"
                onPointerDown={(event) =>
                  begin(event, {
                    mode: "resize",
                    index,
                    start: svgPoint(svgRef.current!, event),
                    box,
                  })
                }
              />
            )}
          </g>
        );
      })}
      {drawn && (
        <rect
          x={drawn.x}
          y={drawn.y}
          width={drawn.width}
          height={drawn.height}
          fill="none"
          stroke={ACCENT}
          strokeDasharray="6 4"
          strokeWidth={2}
          vectorEffect="non-scaling-stroke"
        />
      )}
    </svg>
  );
}

/** X, Y, width and height in pixels, each typed freely and kept inside ``extent``. */
export function BoxNumbers({
  box,
  extent,
  onChange,
}: {
  box: Box;
  extent?: Extent | null;
  onChange: (box: Box) => void;
}) {
  const { t } = useI18n();
  const fields: Array<[keyof Box, string, number]> = [
    ["x", "X", 0],
    ["y", "Y", 0],
    ["width", "Width", 1],
    ["height", "Height", 1],
  ];
  const maxOf = (key: keyof Box) =>
    !extent ? undefined : key === "x" || key === "width" ? extent.width : extent.height;
  return (
    <div className="grid grid-cols-2 gap-2">
      {fields.map(([key, name, min]) => (
        <NumberField
          key={key}
          label={t(name)}
          value={box[key]}
          min={min}
          max={maxOf(key)}
          onCommit={(next) => onChange(clampBox({ ...box, [key]: next }, extent))}
        />
      ))}
    </div>
  );
}

const CURVE_SIZE = 100;

/** A tone curve graph: drag points, click to add, double-click or Delete to
 * remove, arrow keys to nudge a focused point. Drawn as the node applies it. */
export function CurveGraph({
  curve,
  label,
  onChange,
  className = "w-36 h-36",
  interactive = true,
}: {
  curve: Curve;
  label: string;
  onChange?: (curve: Curve) => void;
  className?: string;
  interactive?: boolean;
}) {
  const { t } = useI18n();
  const points = [...curve.points].sort((p, q) => p[0] - q[0]);
  const hint = t("Click to add a point, drag to move it, double-click to remove it.");
  const svgRef = useRef<SVGSVGElement>(null);
  const [dragging, setDragging] = useState<number | null>(null);
  // Graph units per screen pixel: points keep a grabbable 12 px size.
  const [perPixel, setPerPixel] = useState(1);
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const measure = () => {
      const { width } = svg.getBoundingClientRect();
      if (width > 0) setPerPixel((CURVE_SIZE + 8) / width);
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(svg);
    return () => observer.disconnect();
  }, []);
  const at = (event: { clientX: number; clientY: number }) => {
    const p = svgPoint(svgRef.current!, event);
    return { x: p.x / CURVE_SIZE, y: 1 - p.y / CURVE_SIZE };
  };
  const toSvg = ([x, y]: [number, number]) => `${x * CURVE_SIZE},${(1 - y) * CURVE_SIZE}`;
  return (
    <svg
      ref={svgRef}
      role={interactive ? "application" : "img"}
      aria-label={label}
      aria-description={interactive ? hint : undefined}
      viewBox={`-4 -4 ${CURVE_SIZE + 8} ${CURVE_SIZE + 8}`}
      className={`rounded-md bg-[var(--rf-bg-input)] touch-none select-none ${className}`}
      onPointerDown={(event) => {
        if (!interactive || event.target !== svgRef.current) return;
        const p = at(event);
        onChange?.(addCurvePoint(curve, p.x, p.y));
      }}
      onPointerMove={(event) => {
        if (dragging === null) return;
        const p = at(event);
        onChange?.(moveCurvePoint(curve, dragging, p.x, p.y));
      }}
      onPointerUp={() => setDragging(null)}
      onPointerCancel={() => setDragging(null)}
    >
      {interactive && <title>{hint}</title>}
      {[0.25, 0.5, 0.75].map((g) => (
        <g key={g} stroke="rgba(255,255,255,0.08)" pointerEvents="none">
          <line x1={g * CURVE_SIZE} y1={0} x2={g * CURVE_SIZE} y2={CURVE_SIZE} />
          <line x1={0} y1={g * CURVE_SIZE} x2={CURVE_SIZE} y2={g * CURVE_SIZE} />
        </g>
      ))}
      <line
        x1={0}
        y1={CURVE_SIZE}
        x2={CURVE_SIZE}
        y2={0}
        stroke="rgba(255,255,255,0.15)"
        pointerEvents="none"
      />
      <polyline
        points={curveSamples(curve).map(toSvg).join(" ")}
        fill="none"
        stroke={ACCENT}
        strokeWidth={2}
        vectorEffect="non-scaling-stroke"
        pointerEvents="none"
      />
      {interactive &&
        points.map((point, index) => (
          <circle
            key={index}
            cx={point[0] * CURVE_SIZE}
            cy={(1 - point[1]) * CURVE_SIZE}
            r={6 * perPixel}
            fill={dragging === index ? ACCENT : "#fff"}
            stroke={ACCENT}
            className="cursor-grab focus-visible:outline-2 focus-visible:outline-[var(--rf-accent)]"
            tabIndex={0}
            aria-label={`${t("Point")} ${index + 1}: ${point[0].toFixed(2)}, ${point[1].toFixed(2)}`}
            onPointerDown={(event) => {
              event.stopPropagation();
              (event.target as Element).setPointerCapture?.(event.pointerId);
              setDragging(index);
            }}
            onDoubleClick={() => onChange?.(removeCurvePoint(curve, index))}
            onKeyDown={(event) => {
              const step = event.shiftKey ? 0.05 : 0.01;
              const moves: Record<string, [number, number]> = {
                ArrowLeft: [-step, 0],
                ArrowRight: [step, 0],
                ArrowUp: [0, step],
                ArrowDown: [0, -step],
              };
              if (event.key in moves) {
                event.preventDefault();
                const [dx, dy] = moves[event.key];
                onChange?.(moveCurvePoint(curve, index, point[0] + dx, point[1] + dy));
              } else if (event.key === "Delete" || event.key === "Backspace") {
                onChange?.(removeCurvePoint(curve, index));
              }
            }}
          />
        ))}
    </svg>
  );
}

const HEX = /^#[0-9a-f]{6}$/i;

/** A colour palette: pick or type each colour, reorder, add and remove (up to 16). */
export function ColorsField({
  value,
  fallback,
  label,
  onChange,
}: {
  value: unknown;
  fallback: unknown;
  label: string;
  onChange: (value: unknown) => void;
}) {
  const { t } = useI18n();
  const colors = isPalette(value) ? value : isPalette(fallback) ? fallback : [];
  const set = (index: number, color: string) =>
    onChange(colors.map((c, i) => (i === index ? color : c)));
  return (
    <div className="space-y-1.5">
      <ul className="space-y-1" aria-label={label}>
        {colors.map((color, index) => (
          <li key={index} className="flex items-center gap-1.5">
            <input
              type="color"
              value={color}
              aria-label={`${label} ${index + 1}`}
              onChange={(e) => set(index, e.target.value)}
              className="h-7 w-9 rounded border border-[var(--rf-border)] bg-transparent cursor-pointer"
            />
            <HexInput
              value={color}
              label={`${label} ${index + 1}`}
              onCommit={(c) => set(index, c)}
            />
            <IconButton
              label={`${t("Move earlier")}: ${index + 1}`}
              disabled={index === 0}
              onClick={() => onChange(moveColor(colors, index, -1))}
            >
              <ArrowUp className="w-3.5 h-3.5" />
            </IconButton>
            <IconButton
              label={`${t("Move later")}: ${index + 1}`}
              disabled={index === colors.length - 1}
              onClick={() => onChange(moveColor(colors, index, 1))}
            >
              <ArrowDown className="w-3.5 h-3.5" />
            </IconButton>
            <IconButton
              danger
              label={`${t("Remove")}: ${color}`}
              onClick={() => onChange(colors.filter((_, i) => i !== index))}
            >
              <Trash2 className="w-3.5 h-3.5" />
            </IconButton>
          </li>
        ))}
      </ul>
      <div className="flex items-center gap-1.5">
        {colors.length < MAX_COLORS && (
          <button
            type="button"
            onClick={() => onChange([...colors, "#808080"])}
            className="min-h-7 px-2.5 rounded-md border border-dashed border-[var(--rf-border)] text-[0.6875rem] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] flex items-center gap-1 cursor-pointer focus-visible:outline-2 focus-visible:outline-[var(--rf-accent)]"
          >
            <Plus className="w-3.5 h-3.5" />
            {t("Add colour")}
          </button>
        )}
        <IconButton label={`${t("Reset")}: ${label}`} onClick={() => onChange(undefined)}>
          <RotateCcw className="w-3.5 h-3.5" />
        </IconButton>
      </div>
    </div>
  );
}

/** A hex colour typed exactly (#rrggbb); anything else is restored on leaving. */
function HexInput({
  value,
  label,
  onCommit,
}: {
  value: string;
  label: string;
  onCommit: (value: string) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const commit = () => {
    if (draft !== null) {
      const next = draft.startsWith("#") ? draft : `#${draft}`;
      if (HEX.test(next)) onCommit(next.toUpperCase());
    }
    setDraft(null);
  };
  return (
    <input
      type="text"
      value={draft ?? value}
      aria-label={`${label} (hex)`}
      spellCheck={false}
      maxLength={7}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") commit();
        else if (e.key === "Escape" && draft !== null) {
          e.preventDefault();
          e.stopPropagation();
          setDraft(null);
        }
      }}
      className="rf-input w-[5.5rem] px-2 py-1 text-xs font-mono"
    />
  );
}
