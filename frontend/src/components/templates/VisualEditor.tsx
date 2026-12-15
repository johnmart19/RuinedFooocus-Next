import { useEffect, useMemo, useRef, useState } from "react";
import { Maximize2, Plus, RotateCcw, Trash2, X } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";
import {
  addCurvePoint,
  extentFor,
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

/** The source image beneath crops: its URL, and its size once loaded. */
function useImageSize(url: string | null | undefined): Extent | null {
  const [size, setSize] = useState<{ url: string; extent: Extent } | null>(null);
  useEffect(() => {
    if (!url) return;
    const image = new Image();
    image.onload = () =>
      setSize({ url, extent: { width: image.naturalWidth, height: image.naturalHeight } });
    image.src = url;
  }, [url]);
  return url && size?.url === url ? size.extent : null;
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
export function VisualEditorDialog({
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
        className="rf-elevated border border-[var(--rf-border)] rounded-xl w-full max-w-[1400px] flex flex-col min-h-0 outline-none"
      >
        <header className="flex items-center gap-3 px-4 py-2.5 border-b border-[var(--rf-border)]">
          <h2 className="text-sm font-semibold flex-1 min-w-0 truncate">
            {title}
            <span className="ml-2 font-normal text-[var(--rf-text-muted)]">{group.label}</span>
          </h2>
          <IconButton label={t("Close (Esc)")} onClick={onClose}>
            <X className="w-4 h-4" />
          </IconButton>
        </header>
        <div className="flex-1 min-h-0">
          {group.kind === "crops" && (
            <CropsBody
              group={group}
              draft={draft}
              set={set}
              selected={selected}
              setSelected={setSelected}
              source={source}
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
              className="rf-btn-secondary px-3 py-1.5 text-xs flex items-center gap-1.5"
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
            className="rf-btn-secondary px-3 py-1.5 text-xs flex items-center gap-1.5"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            {t("Reset all")}
          </button>
          <span className="flex-1" />
          <button type="button" onClick={onClose} className="rf-btn-secondary px-4 py-1.5 text-xs">
            {t("Cancel")}
          </button>
          <button
            type="button"
            onClick={() => {
              onDone(draft);
              onClose();
            }}
            className="rf-btn-primary px-5 py-1.5 text-xs"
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
function Split({ canvas, side }: { canvas: React.ReactNode; side: React.ReactNode }) {
  return (
    <div className="h-full min-h-0 flex flex-col lg:flex-row">
      <div className="flex-1 min-h-[16rem] min-w-0 p-4 flex flex-col">{canvas}</div>
      <aside className="lg:w-80 shrink-0 border-t lg:border-t-0 lg:border-l border-[var(--rf-border)] p-4 space-y-3 overflow-y-auto max-h-[45vh] lg:max-h-none">
        {side}
      </aside>
    </div>
  );
}

function Note({ children }: { children: React.ReactNode }) {
  return (
    <p className="text-[0.6875rem] leading-snug text-[var(--rf-text-muted)] mt-2">{children}</p>
  );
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
}: BodyProps & { group: StructuredGroup<TemplateOptionLike>; source?: string | null }) {
  const { t } = useI18n();
  const boxes = group.options.map((o) => {
    const v = valueOf(o, draft);
    return isBox(v) ? v : { x: 0, y: 0, width: 64, height: 64 };
  });
  const sourceSize = useImageSize(source);
  const shared = group.options[0]?.extent ?? null;
  // The source's own pixels when it is known; otherwise the area the
  // template's crops span (its example sheet), grown to fit every crop.
  const extent =
    sourceSize ?? extentFor(null, [...boxes, ...(shared ? [{ x: 0, y: 0, ...shared }] : [])]);
  const names = group.options.map((_, i) => String(i + 1));
  const box = boxes[selected];
  return (
    <Split
      canvas={
        <>
          <BoxCanvas
            extent={extent}
            boxes={boxes}
            names={names}
            selected={selected}
            onSelect={setSelected}
            onChange={(index, next) => set(group.options[index].name, next)}
            backdrop={sourceSize ? source : null}
            label={group.label}
            className="flex-1 min-h-0 w-full"
          />
          <Note>
            {sourceSize
              ? t("Pixels of the source image ({w} × {h}).", { w: extent.width, h: extent.height })
              : t(
                  "Pixels of the source image, added when the workflow runs. Shown: the {w} × {h} area ({r}) these crops cover.",
                  { w: extent.width, h: extent.height, r: ratio(extent) },
                )}
          </Note>
        </>
      }
      side={
        <>
          <RegionList
            items={group.options.map((o, i) => ({
              name: names[i],
              label: o.label,
              changed: draft[o.name] !== undefined,
            }))}
            selected={selected}
            onSelect={setSelected}
          />
          {box && (
            <BoxNumbers
              box={box}
              extent={sourceSize}
              onChange={(next) => set(group.options[selected].name, next)}
            />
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
  items: Array<{ name: string; label: string; changed?: boolean }>;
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
              className="w-5 h-5 rounded text-[0.625rem] font-semibold text-[#141414] flex items-center justify-center shrink-0"
              style={{ background: REGION_COLORS[index % REGION_COLORS.length] }}
            >
              {item.name}
            </span>
            <span className="flex-1 min-w-0 truncate">{item.label}</span>
            {item.changed && (
              <span className="text-[0.625rem] text-[var(--rf-accent)]">{t("Changed")}</span>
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
            label={option.label}
            className="flex-1 min-h-0 w-full"
          />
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
            <span className="text-[0.6875rem] text-[var(--rf-text-muted)]">
              {t("{count} boxes", { count: boxes.length })}
            </span>
          </div>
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
          {box ? (
            <div className="space-y-2.5 border-t border-[var(--rf-border)] pt-3">
              <BoxNumbers
                box={box}
                extent={extent}
                onChange={(next) =>
                  update(boxes.map((b, i) => (i === current ? { ...b, ...next } : b)))
                }
              />
              <div className="flex items-center gap-2">
                <label
                  className="text-[0.6875rem] text-[var(--rf-text-dim)]"
                  htmlFor="rf-box-holds"
                >
                  {t("Holds")}
                </label>
                <select
                  id="rf-box-holds"
                  value={box.metadata?.type || "obj"}
                  onChange={(e) => meta({ type: e.target.value })}
                  className="rf-input px-2 py-1 text-xs"
                >
                  <option value="obj">{t("Object")}</option>
                  <option value="text">{t("Text")}</option>
                </select>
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
                  className="rf-input w-full px-2 py-1.5 text-xs"
                />
              )}
              <textarea
                value={box.metadata?.desc || ""}
                placeholder={t("What this box shows")}
                aria-label={t("What this box shows")}
                rows={3}
                onChange={(e) => meta({ desc: e.target.value })}
                className="rf-input w-full px-2 py-1.5 text-xs resize-y"
              />
              <div className="text-[0.6875rem] text-[var(--rf-text-muted)]">{t("Box colours")}</div>
              <ColorsField
                value={box.metadata?.palette}
                fallback={[]}
                label={t("Box colours")}
                onChange={(palette) => meta({ palette: Array.isArray(palette) ? palette : [] })}
              />
            </div>
          ) : (
            <p className="text-xs text-[var(--rf-text-muted)]">
              {t("No boxes. Add one, or draw on the canvas.")}
            </p>
          )}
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
          <div role="tablist" aria-label={t("Channel")} className="flex flex-wrap gap-1">
            {group.options.map((o, i) => (
              <button
                key={o.name}
                type="button"
                role="tab"
                aria-selected={o === option}
                onClick={() => setSelected(i)}
                className={`min-h-8 px-3 rounded-md border text-xs cursor-pointer focus-visible:outline-2 focus-visible:outline-[var(--rf-accent)] ${
                  o === option
                    ? "border-[var(--rf-accent)] bg-[var(--rf-bg-selected)]"
                    : "border-[var(--rf-border)]"
                }`}
              >
                {o.label}
                {draft[o.name] !== undefined && <span className="text-[var(--rf-accent)]"> •</span>}
              </button>
            ))}
          </div>
          <div className="space-y-1.5">
            {points.map((point, index) => (
              <div key={index} className="flex items-end gap-1.5">
                <span className="w-5 pb-2 text-[0.6875rem] text-[var(--rf-text-dim)]">
                  {index + 1}
                </span>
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
                  label={o.label}
                  interactive={false}
                  className="w-14 h-14"
                />
                <div className="text-[0.625rem] text-[var(--rf-text-dim)] truncate w-14">
                  {o.label}
                </div>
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
        label={group.label}
        interactive={false}
        className="w-28 h-20"
      />
    );
  }, [group, values]);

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
        <span className="text-[0.6875rem] text-[var(--rf-text-muted)] flex-1 min-w-0 truncate">
          {group.label}
        </span>
        {changed && <span className="text-[0.625rem] text-[var(--rf-accent)]">{t("Changed")}</span>}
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
