import { useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { ArrowDown, ArrowUp, Plus, RotateCcw, Trash2 } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";
import {
  addCurvePoint,
  boxFromCorners,
  curveSamples,
  clampBox,
  extentFor,
  isBox,
  isCurve,
  isPalette,
  MAX_COLORS,
  moveBox,
  moveColor,
  moveCurvePoint,
  removeCurvePoint,
  resizeBox,
  type Box,
  type Curve,
  type Extent,
  type LayoutBox,
} from "@/lib/structuredValues";

const ACCENT = "var(--rf-accent)";

function ResetButton({ onClick, label }: { onClick: () => void; label: string }) {
  const { t } = useI18n();
  return (
    <button
      type="button"
      onClick={onClick}
      title={t("Reset")}
      aria-label={`${t("Reset")}: ${label}`}
      className="p-1 text-[var(--rf-text-dim)] hover:text-[var(--rf-accent)] cursor-pointer"
    >
      <RotateCcw className="w-3 h-3" />
    </button>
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

/** A canvas of boxes in image pixels: drag a box to move it, its corner to resize,
 * and (when ``onDraw`` is given) drag on empty space to draw a new one. */
function BoxCanvas({
  extent,
  boxes,
  selected,
  onSelect,
  onChange,
  onDraw,
  label,
}: {
  extent: Extent;
  boxes: Box[];
  selected: number;
  onSelect: (index: number) => void;
  onChange: (index: number, box: Box) => void;
  onDraw?: (box: Box) => void;
  label: string;
}) {
  const svgRef = useRef<SVGSVGElement>(null);
  const [drag, setDrag] = useState<Drag | null>(null);
  const [drawn, setDrawn] = useState<Box | null>(null);
  const handle = Math.max(extent.width, extent.height) / 40;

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
    onChange(
      drag.index,
      drag.mode === "move"
        ? moveBox(drag.box, dx, dy, extent)
        : resizeBox(drag.box, dx, dy, extent),
    );
  };
  const end = () => {
    if (drag?.mode === "draw" && drawn && drawn.width > 2 && drawn.height > 2) onDraw?.(drawn);
    setDrag(null);
    setDrawn(null);
  };

  return (
    <svg
      ref={svgRef}
      role="img"
      aria-label={label}
      viewBox={`0 0 ${extent.width} ${extent.height}`}
      className="w-full max-h-64 rounded border border-[var(--rf-border)] bg-[var(--rf-surface-2,#1d1d1d)] touch-none select-none"
      onPointerDown={(event) => {
        if (!onDraw || !svgRef.current) return;
        const start = svgPoint(svgRef.current, event);
        (event.target as Element).setPointerCapture?.(event.pointerId);
        setDrag({ mode: "draw", start });
      }}
      onPointerMove={onMove}
      onPointerUp={end}
      onPointerCancel={end}
    >
      {boxes.map((box, index) => (
        <g key={index}>
          <rect
            x={box.x}
            y={box.y}
            width={box.width}
            height={box.height}
            fill={index === selected ? "rgba(255,140,40,0.18)" : "rgba(255,255,255,0.06)"}
            stroke={index === selected ? ACCENT : "rgba(255,255,255,0.55)"}
            strokeWidth={handle / 4}
            className="cursor-move"
            onPointerDown={(event) => {
              onSelect(index);
              begin(event, { mode: "move", index, start: svgPoint(svgRef.current!, event), box });
            }}
          />
          <text
            x={box.x + handle / 2}
            y={box.y + handle * 1.2}
            fontSize={handle}
            fill="rgba(255,255,255,0.8)"
            pointerEvents="none"
          >
            {index + 1}
          </text>
          {index === selected && (
            <rect
              x={box.x + box.width - handle}
              y={box.y + box.height - handle}
              width={handle}
              height={handle}
              fill={ACCENT}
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
      ))}
      {drawn && (
        <rect
          x={drawn.x}
          y={drawn.y}
          width={drawn.width}
          height={drawn.height}
          fill="none"
          stroke={ACCENT}
          strokeDasharray={`${handle / 2}`}
          strokeWidth={handle / 4}
        />
      )}
    </svg>
  );
}

/** X, Y, width and height in pixels. */
function BoxNumbers({
  box,
  extent,
  onChange,
}: {
  box: Box;
  extent?: Extent | null;
  onChange: (box: Box) => void;
}) {
  const { t } = useI18n();
  const fields: Array<[keyof Box, string]> = [
    ["x", "X"],
    ["y", "Y"],
    ["width", "Width"],
    ["height", "Height"],
  ];
  return (
    <div className="grid grid-cols-4 gap-1.5">
      {fields.map(([key, name]) => (
        <label key={key} className="text-[0.625rem] text-[var(--rf-text-dim)]">
          {t(name)}
          <input
            type="number"
            min={key === "width" || key === "height" ? 1 : 0}
            step={1}
            value={box[key]}
            onChange={(e) => {
              const next = Number(e.target.value);
              if (Number.isFinite(next)) onChange(clampBox({ ...box, [key]: next }, extent));
            }}
            className="rf-input w-full px-1.5 py-1 text-xs"
          />
        </label>
      ))}
    </div>
  );
}

/** One crop region: drag it on the canvas or type its pixels. */
export function BoxField({
  value,
  fallback,
  canvas,
  extent: shown,
  label,
  onChange,
}: {
  value: unknown;
  fallback: unknown;
  canvas?: Extent | null;
  extent?: Extent | null;
  label: string;
  onChange: (value: unknown) => void;
}) {
  const box = isBox(value)
    ? value
    : isBox(fallback)
      ? fallback
      : { x: 0, y: 0, width: 64, height: 64 };
  // Drawn in the area the template's crops span together, grown to fit this one.
  const extent = extentFor(canvas, [
    box,
    ...(isBox(fallback) ? [fallback] : []),
    ...(shown ? [{ x: 0, y: 0, ...shown }] : []),
  ]);
  return (
    <div className="space-y-1.5">
      <BoxCanvas
        extent={extent}
        boxes={[box]}
        selected={0}
        onSelect={() => {}}
        onChange={(_, next) => onChange(next)}
        label={label}
      />
      <div className="flex items-end gap-1">
        <div className="flex-1">
          <BoxNumbers box={box} extent={canvas} onChange={onChange} />
        </div>
        <ResetButton label={label} onClick={() => onChange(undefined)} />
      </div>
    </div>
  );
}

const BOX_TYPES = ["obj", "text"];

/** A layout of boxes with what each holds: draw, move, resize, select, remove. */
export function BoxesField({
  value,
  fallback,
  canvas,
  label,
  onChange,
}: {
  value: unknown;
  fallback: unknown;
  canvas?: Extent | null;
  label: string;
  onChange: (value: unknown) => void;
}) {
  const { t } = useI18n();
  const boxes: LayoutBox[] = Array.isArray(value)
    ? (value as LayoutBox[])
    : Array.isArray(fallback)
      ? (fallback as LayoutBox[])
      : [];
  const extent = extentFor(canvas, boxes);
  const [selected, setSelected] = useState(0);
  const current = boxes[selected];
  const update = (index: number, patch: Partial<LayoutBox>) =>
    onChange(boxes.map((box, i) => (i === index ? { ...box, ...patch } : box)));
  const meta = (patch: Record<string, unknown>) =>
    current && update(selected, { metadata: { ...(current.metadata || {}), ...patch } });

  return (
    <div className="space-y-2">
      <BoxCanvas
        extent={extent}
        boxes={boxes}
        selected={selected}
        onSelect={setSelected}
        onChange={(index, box) => update(index, box)}
        onDraw={(box) => {
          onChange([
            ...boxes,
            { ...box, metadata: { type: "obj", text: "", desc: "", palette: [] } },
          ]);
          setSelected(boxes.length);
        }}
        label={label}
      />
      <div className="flex items-center justify-between text-[0.625rem] text-[var(--rf-text-dim)]">
        <span>
          {t("Drag on the canvas to draw a box.")} {extent.width} × {extent.height}
        </span>
        <ResetButton label={label} onClick={() => onChange(undefined)} />
      </div>
      <div className="flex flex-wrap gap-1">
        <button
          type="button"
          onClick={() => {
            // A box in the middle, a quarter of the canvas: works even when a
            // background box leaves no empty space to draw on.
            const width = Math.round(extent.width / 2);
            const height = Math.round(extent.height / 2);
            onChange([
              ...boxes,
              {
                x: Math.round((extent.width - width) / 2),
                y: Math.round((extent.height - height) / 2),
                width,
                height,
                metadata: { type: "obj", text: "", desc: "", palette: [] },
              },
            ]);
            setSelected(boxes.length);
          }}
          className="px-2 py-0.5 rounded text-[0.6875rem] border border-dashed border-[var(--rf-border)] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] flex items-center gap-1 cursor-pointer"
        >
          <Plus className="w-3 h-3" />
          {t("Add box")}
        </button>
        {boxes.map((box, index) => (
          <button
            key={index}
            type="button"
            onClick={() => setSelected(index)}
            aria-pressed={index === selected}
            className={`px-2 py-0.5 rounded text-[0.6875rem] border cursor-pointer ${
              index === selected
                ? "border-[var(--rf-accent)] text-[var(--rf-text)]"
                : "border-[var(--rf-border)] text-[var(--rf-text-muted)]"
            }`}
          >
            {index + 1}.{" "}
            {box.metadata?.text ||
              box.metadata?.desc?.slice(0, 18) ||
              (box.metadata?.type === "text" ? t("Text") : t("Object"))}
          </button>
        ))}
      </div>
      {current && (
        <div className="space-y-1.5 pl-2 border-l-2 border-[var(--rf-border)]">
          <BoxNumbers box={current} extent={canvas} onChange={(box) => update(selected, box)} />
          <div className="flex items-center gap-1.5">
            <label className="text-[0.625rem] text-[var(--rf-text-dim)]" htmlFor={`${label}-type`}>
              {t("Holds")}
            </label>
            <select
              id={`${label}-type`}
              value={current.metadata?.type || "obj"}
              onChange={(e) => meta({ type: e.target.value })}
              className="rf-input px-1.5 py-1 text-xs"
            >
              {BOX_TYPES.map((kind) => (
                <option key={kind} value={kind}>
                  {kind === "text" ? t("Text") : t("Object")}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={() => {
                onChange(boxes.filter((_, i) => i !== selected));
                setSelected(Math.max(0, selected - 1));
              }}
              className="ml-auto text-[0.6875rem] text-[var(--rf-danger)] hover:underline flex items-center gap-1 cursor-pointer"
            >
              <Trash2 className="w-3 h-3" />
              {t("Remove box")}
            </button>
          </div>
          {current.metadata?.type === "text" && (
            <input
              type="text"
              value={current.metadata?.text || ""}
              placeholder={t("Text to write")}
              aria-label={t("Text to write")}
              onChange={(e) => meta({ text: e.target.value })}
              className="rf-input w-full px-2 py-1 text-xs"
            />
          )}
          <textarea
            value={current.metadata?.desc || ""}
            placeholder={t("What this box shows")}
            aria-label={t("What this box shows")}
            rows={2}
            onChange={(e) => meta({ desc: e.target.value })}
            className="rf-input w-full px-2 py-1 text-xs resize-y"
          />
          {Array.isArray(current.metadata?.palette) && (
            <ColorsField
              value={current.metadata?.palette}
              fallback={[]}
              label={t("Box colours")}
              onChange={(palette) => meta({ palette: Array.isArray(palette) ? palette : [] })}
            />
          )}
        </div>
      )}
    </div>
  );
}

const CURVE_SIZE = 100;

/** A tone curve: drag points, click to add one, double-click one to remove it. */
export function CurveField({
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
  const curve: Curve = isCurve(value)
    ? value
    : isCurve(fallback)
      ? fallback
      : {
          points: [
            [0, 0],
            [1, 1],
          ],
          interpolation: "monotone_cubic",
        };
  const points = [...curve.points].sort((p, q) => p[0] - q[0]);
  // How to edit it, on hover and for screen readers (not repeated under each curve).
  const hint = t("Click to add a point, drag to move it, double-click to remove it.");
  const svgRef = useRef<SVGSVGElement>(null);
  const [dragging, setDragging] = useState<number | null>(null);
  const at = (event: { clientX: number; clientY: number }) => {
    const p = svgPoint(svgRef.current!, event);
    return { x: p.x / CURVE_SIZE, y: 1 - p.y / CURVE_SIZE };
  };
  const toSvg = ([x, y]: [number, number]) => `${x * CURVE_SIZE},${(1 - y) * CURVE_SIZE}`;

  return (
    <div className="space-y-1">
      <div className="flex items-start gap-2">
        <svg
          ref={svgRef}
          role="img"
          aria-label={label}
          aria-description={hint}
          viewBox={`-3 -3 ${CURVE_SIZE + 6} ${CURVE_SIZE + 6}`}
          className="w-36 h-36 rounded border border-[var(--rf-border)] bg-[var(--rf-surface-2,#1d1d1d)] touch-none select-none"
          onPointerDown={(event) => {
            if (event.target !== svgRef.current) return;
            const p = at(event);
            onChange(addCurvePoint(curve, p.x, p.y));
          }}
          onPointerMove={(event) => {
            if (dragging === null) return;
            const p = at(event);
            onChange(moveCurvePoint(curve, dragging, p.x, p.y));
          }}
          onPointerUp={() => setDragging(null)}
          onPointerCancel={() => setDragging(null)}
        >
          <title>{hint}</title>
          {[0.25, 0.5, 0.75].map((g) => (
            <g key={g} stroke="rgba(255,255,255,0.08)">
              <line x1={g * CURVE_SIZE} y1={0} x2={g * CURVE_SIZE} y2={CURVE_SIZE} />
              <line x1={0} y1={g * CURVE_SIZE} x2={CURVE_SIZE} y2={g * CURVE_SIZE} />
            </g>
          ))}
          <line x1={0} y1={CURVE_SIZE} x2={CURVE_SIZE} y2={0} stroke="rgba(255,255,255,0.15)" />
          <polyline
            points={curveSamples(curve).map(toSvg).join(" ")}
            fill="none"
            stroke={ACCENT}
            strokeWidth={1.5}
            pointerEvents="none"
          />
          {points.map((point, index) => (
            <circle
              key={index}
              cx={point[0] * CURVE_SIZE}
              cy={(1 - point[1]) * CURVE_SIZE}
              r={3.5}
              fill={dragging === index ? ACCENT : "#fff"}
              stroke={ACCENT}
              className="cursor-grab"
              tabIndex={0}
              aria-label={`${t("Point")} ${index + 1}: ${point[0].toFixed(2)}, ${point[1].toFixed(2)}`}
              onPointerDown={(event) => {
                event.stopPropagation();
                (event.target as Element).setPointerCapture?.(event.pointerId);
                setDragging(index);
              }}
              onDoubleClick={() => onChange(removeCurvePoint(curve, index))}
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
                  onChange(moveCurvePoint(curve, index, point[0] + dx, point[1] + dy));
                } else if (event.key === "Delete" || event.key === "Backspace") {
                  onChange(removeCurvePoint(curve, index));
                }
              }}
            />
          ))}
        </svg>
        <div className="flex-1 space-y-1 text-[0.625rem] text-[var(--rf-text-dim)]">
          {curve.interpolation && (
            <p>
              {t("Interpolation")}: {curve.interpolation.replace(/_/g, " ")}
            </p>
          )}
          <ResetButton label={label} onClick={() => onChange(undefined)} />
        </div>
      </div>
    </div>
  );
}

/** A colour palette: pick, order, add and remove swatches. */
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
  return (
    <div className="space-y-1">
      <div className="flex flex-wrap items-center gap-1.5" role="list" aria-label={label}>
        {colors.map((color, index) => (
          <div key={index} role="listitem" className="flex items-center gap-0.5">
            <input
              type="color"
              value={color}
              aria-label={`${label} ${index + 1}`}
              onChange={(e) => onChange(colors.map((c, i) => (i === index ? e.target.value : c)))}
              className="h-7 w-8 rounded border border-[var(--rf-border)] bg-transparent cursor-pointer"
            />
            <div className="flex flex-col">
              <button
                type="button"
                aria-label={`${t("Move earlier")}: ${index + 1}`}
                disabled={index === 0}
                onClick={() => onChange(moveColor(colors, index, -1))}
                className="text-[var(--rf-text-dim)] hover:text-[var(--rf-text)] disabled:opacity-30 cursor-pointer"
              >
                <ArrowUp className="w-2.5 h-2.5" />
              </button>
              <button
                type="button"
                aria-label={`${t("Move later")}: ${index + 1}`}
                disabled={index === colors.length - 1}
                onClick={() => onChange(moveColor(colors, index, 1))}
                className="text-[var(--rf-text-dim)] hover:text-[var(--rf-text)] disabled:opacity-30 cursor-pointer"
              >
                <ArrowDown className="w-2.5 h-2.5" />
              </button>
            </div>
            <button
              type="button"
              aria-label={`${t("Remove")}: ${color}`}
              onClick={() => onChange(colors.filter((_, i) => i !== index))}
              className="text-[var(--rf-text-dim)] hover:text-[var(--rf-danger)] cursor-pointer"
            >
              <Trash2 className="w-3 h-3" />
            </button>
          </div>
        ))}
        {colors.length < MAX_COLORS && (
          <button
            type="button"
            onClick={() => onChange([...colors, "#808080"])}
            className="h-7 px-2 rounded border border-dashed border-[var(--rf-border)] text-[0.6875rem] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] flex items-center gap-1 cursor-pointer"
          >
            <Plus className="w-3 h-3" />
            {t("Add colour")}
          </button>
        )}
        <ResetButton label={label} onClick={() => onChange(undefined)} />
      </div>
    </div>
  );
}
