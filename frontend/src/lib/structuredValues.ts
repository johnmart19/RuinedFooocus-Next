/** Pure helpers for ComfyUI's structured widget values: a box (crop region),
 * boxes with metadata (a layout), a tone curve and a colour palette. Boxes are
 * whole image pixels; curve points are 0..1 and kept sorted by x. */

export interface Box {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface LayoutBox extends Box {
  metadata?: { type?: string; text?: string; desc?: string; palette?: string[] } & Record<
    string,
    unknown
  >;
}

export interface Curve {
  points: Array<[number, number]>;
  interpolation?: string;
}

export interface Extent {
  width: number;
  height: number;
}

export const MAX_COLORS = 16;
/** Distinct, readable colours for numbered regions (crops, boxes). */
export const REGION_COLORS = ["#f08a24", "#4ea1ff", "#7bd389", "#e46cd0", "#f2d14b", "#9b8cff"];
const HEX = /^#[0-9a-f]{6}$/i;

export function isBox(value: unknown): value is Box {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const box = value as Record<string, unknown>;
  return ["x", "y", "width", "height"].every((key) => typeof box[key] === "number");
}

export function isCurve(value: unknown): value is Curve {
  return (
    !!value &&
    typeof value === "object" &&
    Array.isArray((value as Curve).points) &&
    (value as Curve).points.length >= 2
  );
}

export function isPalette(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((c) => typeof c === "string" && HEX.test(c));
}

/** The area boxes are drawn in: the node's canvas, else large enough for every
 * box given (a crop region's source image is not known before a run). */
export function extentFor(canvas: Extent | null | undefined, boxes: Box[]): Extent {
  if (canvas && canvas.width > 0 && canvas.height > 0) return canvas;
  const width = Math.max(64, ...boxes.map((b) => b.x + b.width));
  const height = Math.max(64, ...boxes.map((b) => b.y + b.height));
  return { width, height };
}

/** A box rounded to whole pixels, at least 1 px, inside ``extent`` when known. */
export function clampBox<T extends Box>(box: T, extent?: Extent | null): T {
  let width = Math.max(1, Math.round(box.width));
  let height = Math.max(1, Math.round(box.height));
  let x = Math.max(0, Math.round(box.x));
  let y = Math.max(0, Math.round(box.y));
  if (extent) {
    width = Math.min(width, extent.width);
    height = Math.min(height, extent.height);
    x = Math.min(x, extent.width - width);
    y = Math.min(y, extent.height - height);
  }
  return { ...box, x, y, width, height };
}

/** A box moved by (dx, dy), kept inside ``extent``. */
export function moveBox<T extends Box>(box: T, dx: number, dy: number, extent?: Extent | null): T {
  return clampBox({ ...box, x: box.x + dx, y: box.y + dy }, extent);
}

/** A box whose bottom-right corner moved by (dx, dy), kept inside ``extent``. */
export function resizeBox<T extends Box>(
  box: T,
  dx: number,
  dy: number,
  extent?: Extent | null,
): T {
  const width = Math.max(1, box.width + dx);
  const height = Math.max(1, box.height + dy);
  const limited = extent
    ? {
        width: Math.min(width, extent.width - box.x),
        height: Math.min(height, extent.height - box.y),
      }
    : { width, height };
  return clampBox({ ...box, ...limited }, extent);
}

/** The box two corners span, whole pixels, inside ``extent``. */
export function boxFromCorners(
  a: { x: number; y: number },
  b: { x: number; y: number },
  extent?: Extent | null,
): Box {
  return clampBox(
    {
      x: Math.min(a.x, b.x),
      y: Math.min(a.y, b.y),
      width: Math.abs(b.x - a.x),
      height: Math.abs(b.y - a.y),
    },
    extent,
  );
}

const unit = (n: number) => Math.min(1, Math.max(0, n));
const sorted = (points: Array<[number, number]>) =>
  [...points].sort((p, q) => p[0] - q[0]) as Array<[number, number]>;

/** A curve with a point added at (x, y). */
export function addCurvePoint(curve: Curve, x: number, y: number): Curve {
  return { ...curve, points: sorted([...curve.points, [unit(x), unit(y)]]) };
}

/** A curve without point ``index``; the two end points stay. */
export function removeCurvePoint(curve: Curve, index: number): Curve {
  const points = sorted(curve.points);
  if (index <= 0 || index >= points.length - 1) return { ...curve, points };
  return { ...curve, points: points.filter((_, i) => i !== index) };
}

/** A curve with point ``index`` moved to (x, y): it stays between its
 * neighbours, and the end points keep their x. */
export function moveCurvePoint(curve: Curve, index: number, x: number, y: number): Curve {
  const points = sorted(curve.points);
  const last = points.length - 1;
  const low = index === 0 ? points[0][0] : points[index - 1][0];
  const high = index === last ? points[last][0] : points[index + 1][0];
  const nx = index === 0 || index === last ? points[index][0] : Math.min(high, Math.max(low, x));
  points[index] = [unit(nx), unit(y)];
  return { ...curve, points };
}

/** A palette with colour ``index`` moved by ``step`` places. */
export function moveColor(colors: string[], index: number, step: number): string[] {
  const target = index + step;
  if (target < 0 || target >= colors.length) return colors;
  const next = [...colors];
  [next[index], next[target]] = [next[target], next[index]];
  return next;
}

/** Points along a monotone cubic through ``points`` (Fritsch–Carlson), as the
 * curve node applies it, for drawing; ``linear`` draws straight segments. */
export function curveSamples(curve: Curve, steps = 64): Array<[number, number]> {
  const pts = [...curve.points].sort((p, q) => p[0] - q[0]);
  if ((curve.interpolation || "").toLowerCase() === "linear" || pts.length < 3) return pts;
  const n = pts.length;
  const dx = pts.slice(1).map((p, i) => p[0] - pts[i][0]);
  const slope = pts.slice(1).map((p, i) => (dx[i] ? (p[1] - pts[i][1]) / dx[i] : 0));
  const m = pts.map((_, i) =>
    i === 0 ? slope[0] : i === n - 1 ? slope[n - 2] : (slope[i - 1] + slope[i]) / 2,
  );
  for (let i = 0; i < n - 1; i++) {
    if (slope[i] === 0) {
      m[i] = 0;
      m[i + 1] = 0;
      continue;
    }
    const a = m[i] / slope[i];
    const b = m[i + 1] / slope[i];
    const h = a * a + b * b;
    if (h > 9) {
      const t = 3 / Math.sqrt(h);
      m[i] = t * a * slope[i];
      m[i + 1] = t * b * slope[i];
    }
  }
  const out: Array<[number, number]> = [];
  for (let s = 0; s <= steps; s++) {
    const x = pts[0][0] + ((pts[n - 1][0] - pts[0][0]) * s) / steps;
    let i = 0;
    while (i < n - 2 && x > pts[i + 1][0]) i++;
    const h = dx[i] || 1;
    const t = (x - pts[i][0]) / h;
    const t2 = t * t;
    const t3 = t2 * t;
    const y =
      (2 * t3 - 3 * t2 + 1) * pts[i][1] +
      (t3 - 2 * t2 + t) * h * m[i] +
      (-2 * t3 + 3 * t2) * pts[i + 1][1] +
      (t3 - t2) * h * m[i + 1];
    out.push([x, Math.min(1, Math.max(0, y))]);
  }
  return out;
}

/** Whether two areas have the same shape (within ``tolerance``, relative). */
export function sameAspect(a: Extent, b: Extent, tolerance = 0.02): boolean {
  const ra = a.width / a.height;
  const rb = b.width / b.height;
  return Math.abs(ra - rb) / rb <= tolerance;
}

/** Boxes drawn on ``from`` scaled onto ``to`` (each axis by its own ratio), so
 * they keep their places relative to each other; whole pixels, inside ``to``. */
export function fitBoxes<T extends Box>(boxes: T[], from: Extent, to: Extent): T[] {
  const sx = to.width / from.width;
  const sy = to.height / from.height;
  return boxes.map((box) =>
    clampBox(
      {
        ...box,
        x: Math.round(box.x * sx),
        y: Math.round(box.y * sy),
        width: Math.max(1, Math.round(box.width * sx)),
        height: Math.max(1, Math.round(box.height * sy)),
      },
      to,
    ),
  );
}

/** What is wrong with a box on a source of ``extent`` (it must lie inside), or
 * null. Each part says which edge passes which limit. */
export function boxProblems(box: Box, extent: Extent): string[] {
  const problems: string[] = [];
  if (box.x < 0 || box.y < 0) problems.push("starts before the edge");
  if (box.x + box.width > extent.width) problems.push("x");
  if (box.y + box.height > extent.height) problems.push("y");
  return problems;
}
