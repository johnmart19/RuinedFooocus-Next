import { useEffect, useRef } from "react";
import { X } from "lucide-react";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";
import { CHANNEL_COLORS } from "@/lib/editorTools";

export interface HistogramData {
  bins?: {
    rgb?: number[];
    luminance?: number[];
    red?: number[];
    green?: number[];
    blue?: number[];
  };
  source?: {
    width?: number;
    height?: number;
    working_mode?: string;
  };
}

const binsToPolyline = (bins: number[], width = 280, height = 84): string => {
  const maxVal = Math.max(1, ...bins);
  return bins
    .map((val, idx) => {
      const x = (idx / Math.max(1, bins.length - 1)) * width;
      const y = height - (val / maxVal) * (height - 6) - 2;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
};

/** How often each brightness and color occurs in the picture, dark on the left. */
export function Histogram({ data, onClose }: { data: HistogramData; onClose: () => void }) {
  const { t } = useI18n();
  // Opened from the menu above the picture, it is drawn below all settings: brought into view.
  const root = useRef<HTMLElement>(null);
  useEffect(() => {
    root.current?.scrollIntoView({ block: "nearest" });
  }, [data]);
  const { bins, source } = data;
  const curves = [
    { name: t("Brightness"), bins: bins?.luminance, stroke: "var(--rf-text-dim)" },
    { name: t("Red"), bins: bins?.red, stroke: CHANNEL_COLORS.red },
    { name: t("Green"), bins: bins?.green, stroke: CHANNEL_COLORS.green },
    { name: t("Blue"), bins: bins?.blue, stroke: CHANNEL_COLORS.blue },
  ].filter((curve) => curve.bins?.length);
  return (
    <section ref={root} className="space-y-2 border-t border-[var(--rf-border)] pt-4">
      <div className="flex items-center justify-between gap-2">
        <h3 className="rf-heading">{t("Histogram")}</h3>
        <IconButton icon={X} label={t("Close")} onClick={onClose} />
      </div>
      {curves.length > 0 && (
        <svg
          viewBox="0 0 280 84"
          role="img"
          aria-label={t("Histogram")}
          className="w-full rounded-lg border border-[var(--rf-border)] bg-[var(--rf-bg-input)]"
        >
          {curves.map((curve) => (
            <polyline
              key={curve.name}
              fill="none"
              stroke={curve.stroke}
              strokeWidth="1.3"
              points={binsToPolyline(curve.bins!)}
            />
          ))}
        </svg>
      )}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-[var(--rf-text-muted)]">
        {curves.map((curve) => (
          <span key={curve.name} className="flex items-center gap-1.5">
            <span className="h-0.5 w-3" style={{ backgroundColor: curve.stroke }} />
            {curve.name}
          </span>
        ))}
        <span className="ml-auto text-[var(--rf-text-dim)]">
          {source?.width}×{source?.height} · {source?.working_mode}
        </span>
      </div>
    </section>
  );
}
