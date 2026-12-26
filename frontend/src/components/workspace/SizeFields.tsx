import type { ReactNode } from "react";
import { ArrowLeftRight } from "lucide-react";
import { RfSelect } from "@/components/RfSelect";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";
import { sizeShape } from "@/lib/purposes";
import type { WorkspaceDraft } from "@/lib/workspaceCapabilities";

const CUSTOM = "Custom...";

/** The shapes in the order shown: sizeShape's word, a short name (its own text, for "Portrait"
 * is also a kind of picture and translates otherwise), and the icon's size in px. */
const SHAPES = [
  ["Square", "Square", 14, 14],
  ["Portrait", "Portrait format", 11, 15],
  ["Tall, for phones", "Tall", 9, 16],
  ["Landscape", "Landscape format", 15, 11],
  ["Wide, for banners", "Wide", 18, 10],
] as const;

const sizeOf = (label: string) => {
  const match = /^(\d+)\s*[×x]\s*(\d+)/i.exec(label);
  return match ? { width: Number(match[1]), height: Number(match[2]) } : null;
};

type SizePatch = Partial<Pick<WorkspaceDraft, "aspectRatio" | "width" | "height" | "followSize">>;

/** The size: a shape with one click, every size the model offers, or exact numbers. */
export function SizeFields({
  aspectRatio,
  width,
  height,
  resolutions,
  recommended,
  onChange,
  children,
}: {
  aspectRatio: string;
  width: number;
  height: number;
  resolutions: string[];
  /** The size the model is made for: a shape picks a size about as large. */
  recommended?: string | null;
  onChange: (patch: SizePatch) => void;
  children?: ReactNode;
}) {
  const { t } = useI18n();
  const own = sizeOf(recommended || "") ?? { width, height };
  const area = own.width * own.height;
  const shapes = SHAPES.flatMap(([word, name, w, h]) => {
    const fitting = resolutions.filter((label) => sizeShape(label) === word);
    const near = fitting.find((label) => {
      const size = sizeOf(label);
      return size && Math.abs(size.width * size.height - area) < area * 0.35;
    });
    const label = near ?? fitting[0];
    return label ? [{ word, name, w, h, label }] : [];
  });
  const current = sizeShape(`${width}x${height}`);
  const pick = (label: string) =>
    onChange({ aspectRatio: label, followSize: false, ...(sizeOf(label) ?? {}) });
  const typed = (size: { width?: number; height?: number }) =>
    onChange({
      ...(resolutions.includes(CUSTOM) ? { aspectRatio: CUSTOM } : {}),
      followSize: false,
      ...size,
    });

  return (
    <div className="space-y-2.5" data-rf-field="size">
      <h3 className="rf-heading">{t("Size")}</h3>
      {shapes.length > 1 && (
        <div className="flex gap-1" role="group" aria-label={t("Size")}>
          {shapes.map((shape) => (
            <button
              key={shape.word}
              type="button"
              aria-pressed={current === shape.word}
              title={`${t(shape.name)} · ${sizeOf(shape.label)?.width}×${sizeOf(shape.label)?.height}`}
              onClick={() => pick(shape.label)}
              className={`flex min-w-0 flex-1 cursor-pointer flex-col items-center gap-1.5 rounded-lg border pb-1.5 pt-2 text-xs ${
                current === shape.word
                  ? "border-[var(--rf-accent)] bg-[var(--rf-accent-soft)] text-[var(--rf-text)]"
                  : "border-[var(--rf-border-strong)] bg-[var(--rf-bg-input)] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)]"
              }`}
            >
              <span aria-hidden className="grid h-[18px] place-items-center">
                <span
                  className="block rounded-[2px] border-[1.5px] border-current"
                  style={{ width: shape.w, height: shape.h }}
                />
              </span>
              <span className="max-w-full truncate tracking-tight">{t(shape.name)}</span>
            </button>
          ))}
        </div>
      )}
      <RfSelect
        size="sm"
        ariaLabel={t("Size")}
        value={aspectRatio}
        onChange={pick}
        options={resolutions.map((label) => {
          const shape = SHAPES.find(([word]) => word === sizeShape(label))?.[1];
          const plain = label.replace(" · ComfyUI preset", "").replace(" (ComfyUI preset)", "");
          return { value: label, label: shape ? `${plain} · ${t(shape)}` : t(plain) };
        })}
        className="w-full"
      />
      <div className="flex items-end gap-2">
        {(["width", "height"] as const).map((side, index) => (
          <label key={side} className={`min-w-0 flex-1 ${index ? "order-3" : "order-1"}`}>
            <span className="rf-hint mb-1 block">{t(index ? "Height" : "Width")}</span>
            <input
              type="number"
              min={64}
              max={8192}
              step={8}
              // Emptied to type another number: no 0 in front of it.
              value={(index ? height : width) || ""}
              onChange={(e) => typed({ [side]: Number(e.target.value) })}
              className="rf-input h-8 w-full px-2.5 text-[0.8125rem] tabular-nums"
            />
          </label>
        ))}
        <IconButton
          icon={ArrowLeftRight}
          label={t("Swap width and height")}
          className="order-2"
          onClick={() => typed({ width: height, height: width })}
        />
      </div>
      {children}
    </div>
  );
}
