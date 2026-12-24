import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Maximize2, Plus, RotateCcw, Trash2, X, ZoomIn, ZoomOut } from "lucide-react";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { onSegmentedKeyDown } from "@/lib/segmented";
import {
  addCurvePoint,
  boxProblems,
  extentFor,
  fitBoxes,
  sameAspect,
  isBox,
  isCurve,
  removeCurvePoint,
  moveCurvePoint,
  type Box,
  type Curve,
  type Extent,
  type LayoutBox,
  REGION_COLORS,
} from "@/lib/structuredValues";
import { ensureSelection, type StructuredGroup } from "@/lib/structuredGroups";
import {
  BoxCanvas,
  BoxNumbers,
  ColorsField,
  CurveGraph,
  IconButton,
  NumberField,
} from "@/components/templates/StructuredFields";
import type { TemplateOptionLike } from "@/components/templates/TemplateOptionField";

type Values = Record<string, unknown>;

type SourceState =
  | { status: "none" }
  | { status: "loading" }
  | { status: "failed" }
  | { status: "ok"; extent: Extent };

/** The source image beneath crops: none, loading, failed, or loaded with its
 * real size. A late load or a replaced source updates it; an old one is ignored. */
function useSourceImage(url: string | null | undefined): SourceState {
  const [state, setState] = useState<{ url: string; source: SourceState } | null>(null);
  useEffect(() => {
    if (!url) return;
    let alive = true;
    const image = new Image();
    image.onload = () =>
      alive &&
      setState({
        url,
        source: {
          status: "ok",
          extent: { width: image.naturalWidth, height: image.naturalHeight },
        },
      });
    image.onerror = () => alive && setState({ url, source: { status: "failed" } });
    image.src = url;
    return () => {
      alive = false;
    };
  }, [url]);
  if (!url) return { status: "none" };
  if (state?.url !== url) return { status: "loading" };
  return state.source;
}

const FALLBACK_CURVE: Curve = {
  points: [
    [0, 0],
    [1, 1],
  ],
  interpolation: "monotone_cubic",
};

function valueOf(option: TemplateOptionLike, values: Values) {
  return values[option.name] !== undefined ? values[option.name] : option.default;
}

const TITLES: Record<StructuredGroup["kind"], string> = {
  crops: "Edit crops",
  layout: "Edit layout",
  curves: "Edit curves",
};

/**
 * A focused editor in a large dialog over the workspace, for crops, a box
 * layout or tone curves. It edits a copy: Done keeps the changes, Cancel (or
 * Escape, when no field is mid-edit) drops them, Reset returns the selected item
 * or everything to the workflow's own values. Focus returns to the button that
 * opened it.
 */
function VisualEditorDialog({
  group,
  values,
  source,
  onDone,
  onClose,
}: {
  group: StructuredGroup<TemplateOptionLike>;
  values: Values;
  source?: string | null;
  onDone: (next: Values) => void;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const [draft, setDraft] = useState<Values>(() =>
    Object.fromEntries(group.options.map((o) => [o.name, values[o.name]])),
  );
  const [selected, setSelected] = useState(0);
  // Why Done cannot apply yet (a crop outside the source), shown beside it.
  const [blocked, setBlocked] = useState<string | null>(null);
  const panelRef = useRef<HTMLDivElement>(null);

  const closeRef = useRef(onClose);
  useEffect(() => {
    closeRef.current = onClose;
  });
  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    panelRef.current?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Tab" && panelRef.current) {
        // Tab stays inside the dialog.
        const focusable = [
          ...panelRef.current.querySelectorAll<HTMLElement>(
            'button:not([disabled]), input, select, textarea, [tabindex]:not([tabindex="-1"])',
          ),
        ];
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last?.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first?.focus();
        } else if (!panelRef.current.contains(document.activeElement)) {
          event.preventDefault();
          first?.focus();
        }
        return;
      }
      if (event.key !== "Escape" || event.defaultPrevented) return;
      // The topmost surface answers Escape first, and only it.
      event.preventDefault();
      event.stopPropagation();
      closeRef.current();
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      opener?.focus?.();
    };
  }, []);

  const set = (name: string, value: unknown) => setDraft((d) => ({ ...d, [name]: value }));
  const title = t(TITLES[group.kind]);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={title}
      className="fixed inset-0 z-50 bg-black/70 flex items-stretch justify-center p-3 sm:p-6"
    >
      <div
        ref={panelRef}
        tabIndex={-1}
        className="rf-elevated border border-[var(--rf-border)] rounded-xl w-full max-w-[1400px] h-full max-h-full flex flex-col min-h-0 overflow-hidden outline-none"
      >
        <header className="flex items-center gap-3 px-4 py-2.5 border-b border-[var(--rf-border)]">
          <h2 className="text-sm font-semibold flex-1 min-w-0 truncate">
            {title}
            <span className="ml-2 font-normal text-[var(--rf-text-muted)]">{t(group.label)}</span>
          </h2>
          <IconButton label={t("Close (Esc)")} onClick={onClose}>
            <X className="w-4 h-4" />
          </IconButton>
        </header>
        <div className="flex-1 min-h-0 overflow-hidden">
          {group.kind === "crops" && (
            <CropsBody
              group={group}
              draft={draft}
              set={set}
              selected={selected}
              setSelected={setSelected}
              source={source}
              onBlocked={setBlocked}
              onCancel={onClose}
            />
          )}
          {group.kind === "layout" && (
            <LayoutBody
              option={group.options[0]}
              draft={draft}
              set={set}
              selected={selected}
              setSelected={setSelected}
            />
          )}
          {group.kind === "curves" && (
            <CurvesBody
              group={group}
              draft={draft}
              set={set}
              selected={selected}
              setSelected={setSelected}
            />
          )}
        </div>
        <footer className="flex flex-wrap items-center gap-2 px-4 py-2.5 border-t border-[var(--rf-border)]">
          {group.kind !== "layout" && (
            <button
              type="button"
              onClick={() => set(group.options[selected]?.name, undefined)}
              className="rf-btn-secondary px-3 min-h-8 py-1 text-[0.8125rem] flex items-center gap-1.5"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              {t("Reset selected")}
            </button>
          )}
          <button
            type="button"
            onClick={() => {
              setDraft(Object.fromEntries(group.options.map((o) => [o.name, undefined])));
              setSelected(0);
            }}
            className="rf-btn-secondary px-3 min-h-8 py-1 text-[0.8125rem] flex items-center gap-1.5"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            {t("Reset all")}
          </button>
          {/* The reason Done is off gets a line of its own above the buttons, so a
              long translation never squeezes into a column between them. */}
          <span
            className={
              blocked ? "order-first basis-full text-xs text-[var(--rf-danger)]" : "hidden"
            }
            id="rf-editor-blocked"
          >
            {blocked}
          </span>
          <span className="flex-1" aria-hidden="true" />
          <button
            type="button"
            onClick={onClose}
            className="rf-btn-secondary px-4 min-h-8 py-1 text-[0.8125rem]"
          >
            {t("Cancel")}
          </button>
          <button
            type="button"
            disabled={Boolean(blocked)}
            aria-describedby={blocked ? "rf-editor-blocked" : undefined}
            title={blocked ?? undefined}
            onClick={() => {
              if (blocked) return;
              onDone(draft);
              onClose();
            }}
            className="rf-btn-primary min-h-8 px-5 text-[0.8125rem] disabled:cursor-not-allowed disabled:opacity-50"
          >
            {t("Done")}
          </button>
        </footer>
      </div>
    </div>
  );
}

interface BodyProps {
  draft: Values;
  set: (name: string, value: unknown) => void;
  selected: number;
  setSelected: (index: number) => void;
}

/** Canvas on the left (as large as the window allows), controls on the right. */
/**
 * The editor's body, sized from the space left between header and footer:
 * canvas and controls side by side when the dialog is wide; stacked, each half
 * scrolling on its own, when it is narrow; and one at a time with a
 * Canvas / Properties switch when it is short. Nothing runs under the footer.
 */
/** Canvas and properties side by side, stacked, or one at a time; a banner (a
 * problem that needs a decision) stays above both whatever the layout. */
function Split({
  canvas,
  side,
  banner,
}: {
  canvas: React.ReactNode;
  side: React.ReactNode;
  banner?: React.ReactNode;
}) {
  const { t } = useI18n();
  const ref = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 1200, height: 800 });
  const [pane, setPane] = useState<"canvas" | "properties">("canvas");
  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    const measure = () => {
      const { width, height } = node.getBoundingClientRect();
      setSize({ width, height });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  const wide = size.width >= 760;
  const short = !wide && size.height < 520;
  const canvasPane = <div className="min-h-0 min-w-0 p-4 flex flex-col h-full">{canvas}</div>;
  const sidePane = <aside className="min-h-0 overflow-y-auto p-4 space-y-3 h-full">{side}</aside>;
  return (
    <div className="h-full min-h-0 flex flex-col">
      {banner && <div className="px-4 pt-3 shrink-0">{banner}</div>}
      <div ref={ref} className="flex-1 min-h-0 overflow-hidden">
        {wide ? (
          <div className="h-full grid grid-cols-[minmax(0,1fr)_20rem]">
            {canvasPane}
            <div className="min-h-0 border-l border-[var(--rf-border)]">{sidePane}</div>
          </div>
        ) : short ? (
          <div className="h-full flex flex-col">
            <div
              role="tablist"
              aria-label={t("View")}
              onKeyDown={onSegmentedKeyDown}
              className="flex gap-1 px-4 pt-3"
            >
              {(["canvas", "properties"] as const).map((name) => (
                <button
                  key={name}
                  type="button"
                  role="tab"
                  aria-selected={pane === name}
                  tabIndex={pane === name ? 0 : -1}
                  onClick={() => setPane(name)}
                  className={`min-h-8 px-3 rounded-md border text-xs cursor-pointer focus-visible:outline-2 focus-visible:outline-[var(--rf-accent)] ${
                    pane === name
                      ? "border-[var(--rf-accent)] bg-[var(--rf-bg-selected)]"
                      : "border-[var(--rf-border)]"
                  }`}
                >
                  {name === "canvas" ? t("Canvas") : t("Properties")}
                </button>
              ))}
            </div>
            <div className="flex-1 min-h-0">{pane === "canvas" ? canvasPane : sidePane}</div>
          </div>
        ) : (
          <div className="h-full grid grid-rows-[minmax(0,1fr)_minmax(0,1fr)]">
            {canvasPane}
            <div className="min-h-0 border-t border-[var(--rf-border)]">{sidePane}</div>
          </div>
        )}
      </div>
    </div>
  );
}

const ZOOM_STEPS = [1, 1.5, 2, 3, 4, 6];

/** A canvas that can be enlarged for precise placement: Fit, zoom out, zoom in,
 * and Ctrl + wheel. The canvas maps the pointer through its own transform, so a
 * larger drawing inside a scroll area needs nothing else. */
function ZoomFrame({ children }: { children: React.ReactNode }) {
  const { t } = useI18n();
  const [zoom, setZoom] = useState(1);
  const scroller = useRef<HTMLDivElement>(null);
  // The point that stays put while zooming: the view's centre, or the cursor.
  const anchor = useRef<{ fx: number; fy: number; ox: number; oy: number } | null>(null);
  const remember = (ox?: number, oy?: number) => {
    const node = scroller.current;
    if (!node) return;
    const x = ox ?? node.clientWidth / 2;
    const y = oy ?? node.clientHeight / 2;
    anchor.current = {
      fx: (node.scrollLeft + x) / node.scrollWidth,
      fy: (node.scrollTop + y) / node.scrollHeight,
      ox: x,
      oy: y,
    };
  };
  const zoomTo = (next: number, ox?: number, oy?: number) => {
    remember(ox, oy);
    setZoom(next);
  };
  const step = (direction: 1 | -1, ox?: number, oy?: number) => {
    const index = ZOOM_STEPS.indexOf(zoom);
    zoomTo(ZOOM_STEPS[Math.min(ZOOM_STEPS.length - 1, Math.max(0, index + direction))], ox, oy);
  };
  const stepRef = useRef(step);
  useLayoutEffect(() => {
    stepRef.current = step;
  });
  useLayoutEffect(() => {
    const node = scroller.current;
    const at = anchor.current;
    if (!node || !at) return;
    node.scrollLeft = at.fx * node.scrollWidth - at.ox;
    node.scrollTop = at.fy * node.scrollHeight - at.oy;
    anchor.current = null;
  }, [zoom]);
  useEffect(() => {
    const node = scroller.current;
    if (!node) return;
    // A passive listener cannot stop the page zooming, so this one is registered by hand.
    const onWheel = (event: WheelEvent) => {
      if (!event.ctrlKey) return;
      event.preventDefault();
      const box = node.getBoundingClientRect();
      stepRef.current(event.deltaY < 0 ? 1 : -1, event.clientX - box.left, event.clientY - box.top);
    };
    node.addEventListener("wheel", onWheel, { passive: false });
    return () => node.removeEventListener("wheel", onWheel);
  }, []);
  const button =
    "min-w-7 min-h-7 inline-flex items-center justify-center rounded-md border border-[var(--rf-border)] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] cursor-pointer focus-visible:outline-2 focus-visible:outline-[var(--rf-accent)] disabled:opacity-35 disabled:cursor-not-allowed";
  return (
    <div className="flex-1 min-h-0 flex flex-col gap-1.5">
      <div
        role="group"
        aria-label={t("Zoom")}
        className="flex items-center justify-end gap-1 text-xs text-[var(--rf-text-muted)]"
      >
        <span className="tabular-nums mr-1" aria-live="polite">
          {Math.round(zoom * 100)}%
        </span>
        <button
          type="button"
          className={button}
          onClick={() => step(-1)}
          disabled={zoom <= ZOOM_STEPS[0]}
          aria-label={t("Zoom out")}
          title={t("Zoom out")}
        >
          <ZoomOut className="w-3.5 h-3.5" />
        </button>
        <button
          type="button"
          className={button}
          onClick={() => step(1)}
          disabled={zoom >= ZOOM_STEPS[ZOOM_STEPS.length - 1]}
          aria-label={t("Zoom in")}
          title={t("Zoom in")}
        >
          <ZoomIn className="w-3.5 h-3.5" />
        </button>
        <button
          type="button"
          className={`${button} px-2`}
          onClick={() => zoomTo(1)}
          disabled={zoom === 1}
          title={t("Fit the whole canvas")}
        >
          {t("Fit")}
        </button>
      </div>
      <div ref={scroller} className="flex-1 min-h-0 overflow-auto rounded-md">
        <div style={{ width: `${zoom * 100}%`, height: `${zoom * 100}%` }}>{children}</div>
      </div>
    </div>
  );
}

function Note({ children }: { children: React.ReactNode }) {
  return <p className="text-xs leading-snug text-[var(--rf-text-muted)] mt-2">{children}</p>;
}

function ratio(extent: Extent) {
  const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a);
  const g = gcd(extent.width, extent.height) || 1;
  const w = extent.width / g;
  const h = extent.height / g;
  return w <= 32 && h <= 32 ? `${w}:${h}` : (extent.width / extent.height).toFixed(2);
}

function CropsBody({
  group,
  draft,
  set,
  selected,
  setSelected,
  source,
  onBlocked,
  onCancel,
}: BodyProps & {
  group: StructuredGroup<TemplateOptionLike>;
  source?: string | null;
  onBlocked: (reason: string | null) => void;
  onCancel: () => void;
}) {
  const { t } = useI18n();
  const boxes = group.options.map((o) => {
    const v = valueOf(o, draft);
    return isBox(v) ? v : { x: 0, y: 0, width: 64, height: 64 };
  });
  const loaded = useSourceImage(source);
  const real = loaded.status === "ok" ? loaded.extent : null;
  // The template's reference sheet: the area its own crops were set on.
  const defaults = group.options.map((o) => o.default).filter(isBox);
  const shared = group.options[0]?.extent ?? null;
  const reference = shared ?? extentFor(null, defaults);
  // Drawn, hit-tested, typed and checked in the real source's pixels when it is
  // known; otherwise on the reference sheet.
  const extent = real ?? extentFor(null, [...boxes, { x: 0, y: 0, ...reference }]);
  const problems = boxes.map((box) => (real ? boxProblems(box, real) : []));
  const firstBad = problems.findIndex((p) => p.length > 0);
  const blocked =
    firstBad >= 0
      ? t("Crop {n} reaches past the {w} × {h} source. Fit regions, or fix its numbers.", {
          n: firstBad + 1,
          w: real!.width,
          h: real!.height,
        })
      : null;
  useEffect(() => {
    onBlocked(blocked);
  }, [blocked, onBlocked]);
  const fit = () => {
    const fitted = fitBoxes(boxes, reference, real!);
    group.options.forEach((o, i) => set(o.name, fitted[i]));
  };
  const names = group.options.map((_, i) => String(i + 1));
  const box = boxes[selected];
  const note = real
    ? t("Pixels of the source image ({w} × {h}).", { w: real.width, h: real.height })
    : loaded.status === "loading"
      ? t("Loading the source image…")
      : loaded.status === "failed"
        ? t("The source image could not be loaded, so crops can't be checked against it.")
        : t(
            "Pixels of the source image, added when the workflow runs. Shown: the {w} × {h} area ({r}) these crops cover.",
            { w: extent.width, h: extent.height, r: ratio(extent) },
          );
  return (
    <Split
      banner={
        firstBad >= 0 &&
        real && (
          <div
            role="alert"
            className="rounded-md border border-[var(--rf-warning)]/60 px-3 py-2 text-xs space-y-1.5"
          >
            <p>
              {t("These crops are set for a {rw} × {rh} sheet; your source is {w} × {h}.", {
                rw: reference.width,
                rh: reference.height,
                w: real.width,
                h: real.height,
              })}{" "}
              {!sameAspect(reference, real) &&
                t("Its shape differs ({a} vs {b}), so fitted regions are stretched to match.", {
                  a: ratio(reference),
                  b: ratio(real),
                })}
            </p>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={fit}
                className="rf-btn-primary min-h-8 px-3 text-[0.8125rem]"
              >
                {t("Fit regions to the source")}
              </button>
              <button
                type="button"
                onClick={onCancel}
                className="rf-btn-secondary px-3 min-h-8 py-1 text-[0.8125rem]"
              >
                {t("Cancel")}
              </button>
            </div>
          </div>
        )
      }
      canvas={
        <>
          <ZoomFrame>
            <BoxCanvas
              extent={extent}
              boxes={boxes}
              names={names}
              selected={selected}
              onSelect={setSelected}
              onChange={(index, next) => set(group.options[index].name, next)}
              backdrop={real ? source : null}
              label={t(group.label)}
              className="w-full h-full block"
            />
          </ZoomFrame>
          <Note>{note}</Note>
        </>
      }
      side={
        <>
          <RegionList
            items={group.options.map((o, i) => ({
              name: names[i],
              label: t("Crop {n}", { n: i + 1 }),
              changed: draft[o.name] !== undefined,
              problem: problems[i].length > 0,
            }))}
            selected={selected}
            onSelect={setSelected}
          />
          {box && (
            <div className="space-y-1">
              <BoxNumbers
                box={box}
                extent={real}
                onChange={(next) => set(group.options[selected].name, next)}
              />
              {problems[selected]?.length > 0 && real && (
                <p role="alert" className="text-xs text-[var(--rf-danger)]">
                  {problems[selected].includes("x") &&
                    t("X + width is {v}; the source is {w} wide.", {
                      v: box.x + box.width,
                      w: real.width,
                    })}{" "}
                  {problems[selected].includes("y") &&
                    t("Y + height is {v}; the source is {h} high.", {
                      v: box.y + box.height,
                      h: real.height,
                    })}
                </p>
              )}
            </div>
          )}
          <Note>{t("Arrow keys move the selected crop on the canvas; Alt+arrows resize it.")}</Note>
        </>
      }
    />
  );
}

function RegionList({
  items,
  selected,
  onSelect,
}: {
  items: Array<{ name: string; label: string; changed?: boolean; problem?: boolean }>;
  selected: number;
  onSelect: (index: number) => void;
}) {
  const { t } = useI18n();
  return (
    <ul className="space-y-1" role="listbox" aria-label={t("Regions")}>
      {items.map((item, index) => (
        <li key={index}>
          <button
            type="button"
            role="option"
            aria-selected={index === selected}
            onClick={() => onSelect(index)}
            className={`w-full min-h-8 px-2 rounded-md border text-left text-xs flex items-center gap-2 cursor-pointer focus-visible:outline-2 focus-visible:outline-[var(--rf-accent)] ${
              index === selected
                ? "border-[var(--rf-accent)] bg-[var(--rf-bg-selected)]"
                : "border-[var(--rf-border)] hover:bg-[var(--rf-bg-hover)]"
            }`}
          >
            <span
              className="w-5 h-5 rounded text-xs font-semibold text-[#141414] flex items-center justify-center shrink-0"
              style={{ background: REGION_COLORS[index % REGION_COLORS.length] }}
            >
              {item.name}
            </span>
            <span className="flex-1 min-w-0 truncate">{t(item.label)}</span>
            {item.problem ? (
              <span className="text-xs text-[var(--rf-danger)]">{t("Outside")}</span>
            ) : (
              item.changed && (
                <span className="text-xs text-[var(--rf-accent-text)]">{t("Changed")}</span>
              )
            )}
          </button>
        </li>
      ))}
    </ul>
  );
}

const NEW_META = { type: "obj", text: "", desc: "", palette: [] as string[] };

function LayoutBody({
  option,
  draft,
  set,
  selected,
  setSelected,
}: BodyProps & { option: TemplateOptionLike }) {
  const { t } = useI18n();
  const raw = valueOf(option, draft);
  const boxes: LayoutBox[] = Array.isArray(raw) ? (raw as LayoutBox[]) : [];
  const extent = extentFor(option.canvas, boxes);
  const current = ensureSelection(selected, boxes.length);
  useEffect(() => {
    if (current !== selected) setSelected(current);
  }, [current, selected, setSelected]);
  const update = (next: LayoutBox[]) => set(option.name, next);
  const box = current >= 0 ? boxes[current] : undefined;
  const meta = (patch: Record<string, unknown>) =>
    box &&
    update(
      boxes.map((b, i) =>
        i === current ? { ...b, metadata: { ...(b.metadata || {}), ...patch } } : b,
      ),
    );
  const add = (next: Box) => {
    update([...boxes, { ...next, metadata: { ...NEW_META } }]);
    setSelected(boxes.length);
  };
  const names = boxes.map((_, i) => String(i + 1));
  return (
    <Split
      canvas={
        <>
          <ZoomFrame>
            <BoxCanvas
              extent={extent}
              boxes={boxes}
              names={names}
              selected={current}
              onSelect={setSelected}
              onChange={(index, next) =>
                update(boxes.map((b, i) => (i === index ? { ...b, ...next } : b)))
              }
              onDraw={add}
              label={t(option.label)}
              className="w-full h-full block"
            />
          </ZoomFrame>
          <Note>
            {t(
              "Boxes are pixels of the {w} × {h} layout canvas ({r}). Drag on empty space to draw a box; Alt+click picks a box under another.",
              { w: extent.width, h: extent.height, r: ratio(extent) },
            )}
          </Note>
        </>
      }
      side={
        <>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                const width = Math.round(extent.width / 2);
                const height = Math.round(extent.height / 2);
                add({
                  x: Math.round(extent.width / 4),
                  y: Math.round(extent.height / 4),
                  width,
                  height,
                });
              }}
              className="rf-btn-secondary min-h-8 px-3 text-xs flex items-center gap-1.5"
            >
              <Plus className="w-3.5 h-3.5" />
              {t("Add box")}
            </button>
            <span className="text-xs text-[var(--rf-text-muted)]">
              {t("{count} boxes", { count: boxes.length })}
            </span>
          </div>
          {box ? (
            <div className="space-y-2.5">
              <BoxNumbers
                box={box}
                extent={extent}
                onChange={(next) =>
                  update(boxes.map((b, i) => (i === current ? { ...b, ...next } : b)))
                }
              />
              <div className="flex items-center gap-2">
                <span className="text-xs text-[var(--rf-text-dim)]">{t("Holds")}</span>
                <RfSelect
                  size="sm"
                  ariaLabel={t("Holds")}
                  value={box.metadata?.type || "obj"}
                  onChange={(type) => meta({ type })}
                  options={[
                    { value: "obj", label: "Object" },
                    { value: "text", label: "Text" },
                  ]}
                  className="min-w-28"
                />
                <span className="flex-1" />
                <IconButton
                  danger
                  label={t("Remove box")}
                  onClick={() => update(boxes.filter((_, i) => i !== current))}
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </IconButton>
              </div>
              {box.metadata?.type === "text" && (
                <input
                  type="text"
                  value={box.metadata?.text || ""}
                  placeholder={t("Text to write")}
                  aria-label={t("Text to write")}
                  onChange={(e) => meta({ text: e.target.value })}
                  className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem]"
                />
              )}
              <textarea
                value={box.metadata?.desc || ""}
                placeholder={t("What this box shows")}
                aria-label={t("What this box shows")}
                rows={3}
                onChange={(e) => meta({ desc: e.target.value })}
                className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem] resize-y"
              />
              <div className="rf-label">{t("Box colours")}</div>
              <ColorsField
                value={box.metadata?.palette}
                fallback={[]}
                label={t("Box colours")}
                onChange={(palette) => meta({ palette: Array.isArray(palette) ? palette : [] })}
              />
            </div>
          ) : (
            <p className="rf-hint">{t("No boxes. Add one, or draw on the canvas.")}</p>
          )}
          {boxes.length > 1 && (
            <div className="text-xs text-[var(--rf-text-muted)] pt-2 border-t border-[var(--rf-border)]">
              {t("All boxes")}
            </div>
          )}
          <RegionList
            items={boxes.map((b, i) => ({
              name: names[i],
              label:
                b.metadata?.text ||
                b.metadata?.desc ||
                (b.metadata?.type === "text" ? t("Text") : t("Object")),
            }))}
            selected={current}
            onSelect={setSelected}
          />
        </>
      }
    />
  );
}

function CurvesBody({
  group,
  draft,
  set,
  selected,
  setSelected,
}: BodyProps & { group: StructuredGroup<TemplateOptionLike> }) {
  const { t } = useI18n();
  const option = group.options[ensureSelection(selected, group.options.length)];
  const raw = option ? valueOf(option, draft) : null;
  const curve = isCurve(raw) ? raw : FALLBACK_CURVE;
  const points = [...curve.points].sort((p, q) => p[0] - q[0]);
  const change = (next: Curve) => option && set(option.name, next);
  return (
    <Split
      canvas={
        <div className="flex-1 min-h-0 flex items-center justify-center">
          <CurveGraph
            curve={curve}
            label={option?.label || ""}
            onChange={change}
            className="h-full max-h-[34rem] aspect-square w-auto"
          />
        </div>
      }
      side={
        <>
          <div
            role="tablist"
            aria-label={t("Channel")}
            onKeyDown={onSegmentedKeyDown}
            className="flex flex-wrap gap-1"
          >
            {group.options.map((o, i) => (
              <button
                key={o.name}
                type="button"
                role="tab"
                aria-selected={o === option}
                tabIndex={o === option ? 0 : -1}
                onClick={() => setSelected(i)}
                className={`min-h-8 px-3 rounded-md border text-xs cursor-pointer focus-visible:outline-2 focus-visible:outline-[var(--rf-accent)] ${
                  o === option
                    ? "border-[var(--rf-accent)] bg-[var(--rf-bg-selected)]"
                    : "border-[var(--rf-border)]"
                }`}
              >
                {t(o.label)}
                {draft[o.name] !== undefined && (
                  <span className="text-[var(--rf-accent-text)]"> •</span>
                )}
              </button>
            ))}
          </div>
          <div className="space-y-1.5">
            {points.map((point, index) => (
              <div key={index} className="flex items-end gap-1.5">
                <span className="w-5 pb-2 text-xs text-[var(--rf-text-dim)]">{index + 1}</span>
                <NumberField
                  label={t("Input")}
                  value={Number(point[0].toFixed(3))}
                  min={0}
                  max={1}
                  step={0.01}
                  onCommit={(x) => change(moveCurvePoint(curve, index, x, point[1]))}
                />
                <NumberField
                  label={t("Output")}
                  value={Number(point[1].toFixed(3))}
                  min={0}
                  max={1}
                  step={0.01}
                  onCommit={(y) => change(moveCurvePoint(curve, index, point[0], y))}
                />
                <IconButton
                  danger
                  label={`${t("Remove")}: ${t("Point")} ${index + 1}`}
                  disabled={index === 0 || index === points.length - 1}
                  onClick={() => change(removeCurvePoint(curve, index))}
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </IconButton>
              </div>
            ))}
          </div>
          <button
            type="button"
            onClick={() => {
              // In the middle of the widest gap.
              let at = 0;
              for (let i = 1; i < points.length - 1; i++) {
                if (points[i + 1][0] - points[i][0] > points[at + 1][0] - points[at][0]) at = i;
              }
              const x = (points[at][0] + points[at + 1][0]) / 2;
              const y = (points[at][1] + points[at + 1][1]) / 2;
              change(addCurvePoint(curve, x, y));
            }}
            className="rf-btn-secondary min-h-8 px-3 text-xs flex items-center gap-1.5"
          >
            <Plus className="w-3.5 h-3.5" />
            {t("Add point")}
          </button>
          {curve.interpolation && (
            <Note>
              {t("Interpolation")}: {curve.interpolation.replace(/_/g, " ")}
            </Note>
          )}
        </>
      }
    />
  );
}

/**
 * A crop group, a layout or curves in the settings panel: a small picture and
 * what it holds, with Edit opening the large editor. Changed values show, with
 * a reset back to the workflow's own.
 */
export function StructuredSummary({
  group,
  values,
  source,
  onChange,
}: {
  group: StructuredGroup<TemplateOptionLike>;
  values: Values;
  source?: string | null;
  onChange: (next: Values) => void;
}) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const changed = group.options.some((o) => values[o.name] !== undefined);
  const preview = useMemo(() => {
    if (group.kind === "curves") {
      return (
        <div className="flex gap-1.5">
          {group.options.map((o) => {
            const v = valueOf(o, values);
            return (
              <div key={o.name} className="text-center">
                <CurveGraph
                  curve={isCurve(v) ? v : FALLBACK_CURVE}
                  label={t(o.label)}
                  interactive={false}
                  className="w-14 h-14"
                />
                <div className="text-xs text-[var(--rf-text-dim)] truncate w-14">{t(o.label)}</div>
              </div>
            );
          })}
        </div>
      );
    }
    const boxes: Box[] =
      group.kind === "crops"
        ? group.options.map((o) => valueOf(o, values)).filter(isBox)
        : (((valueOf(group.options[0], values) as LayoutBox[]) || []).filter(isBox) as Box[]);
    const shared = group.options[0]?.extent;
    const extent =
      group.kind === "layout"
        ? extentFor(group.options[0].canvas, boxes)
        : extentFor(null, [...boxes, ...(shared ? [{ x: 0, y: 0, ...shared }] : [])]);
    return (
      <BoxCanvas
        extent={extent}
        boxes={boxes}
        selected={-1}
        label={t(group.label)}
        interactive={false}
        className="w-28 h-20"
      />
    );
  }, [group, values, t]);

  const count =
    group.kind === "curves"
      ? t("{count} curves", { count: group.options.length })
      : group.kind === "crops"
        ? t("{count} crop regions", { count: group.options.length })
        : t("{count} boxes", {
            count: Array.isArray(valueOf(group.options[0], values))
              ? (valueOf(group.options[0], values) as unknown[]).length
              : 0,
          });

  return (
    <div className="space-y-1.5 text-xs">
      <div className="flex items-center gap-2">
        <span className="rf-label min-w-0 flex-1 truncate">{t(group.label)}</span>
        {changed && <span className="text-xs text-[var(--rf-accent-text)]">{t("Changed")}</span>}
      </div>
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={() => setOpen(true)}
          aria-label={`${t(TITLES[group.kind])}: ${group.label}`}
          className="rounded-md border border-[var(--rf-border)] p-1 hover:border-[var(--rf-accent)] cursor-pointer focus-visible:outline-2 focus-visible:outline-[var(--rf-accent)]"
        >
          {preview}
        </button>
        <div className="flex-1 min-w-0 space-y-1.5">
          <div className="text-[var(--rf-text-muted)]">{count}</div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setOpen(true)}
              className="rf-btn-secondary min-h-8 px-3 text-xs flex items-center gap-1.5"
            >
              <Maximize2 className="w-3.5 h-3.5" />
              {t(TITLES[group.kind])}
            </button>
            {changed && (
              <IconButton
                label={`${t("Reset")}: ${group.label}`}
                onClick={() =>
                  onChange(Object.fromEntries(group.options.map((o) => [o.name, undefined])))
                }
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </IconButton>
            )}
          </div>
        </div>
      </div>
      {open && (
        <VisualEditorDialog
          group={group}
          values={values}
          source={source}
          onDone={onChange}
          onClose={() => setOpen(false)}
        />
      )}
    </div>
  );
}
