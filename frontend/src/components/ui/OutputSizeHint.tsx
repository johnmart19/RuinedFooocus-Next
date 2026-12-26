import { useI18n } from "@/i18n/useI18n";
import { outputSize } from "@/lib/outputSize";

/** The size a picture is saved at after enlarging, told before Generate or Run. */
export function OutputSizeHint({
  width,
  height,
  factor,
}: {
  width: number;
  height: number;
  factor: number | null;
}) {
  const { t } = useI18n();
  if (!factor || !(width > 0) || !(height > 0)) return null;
  const size = outputSize(width, height, factor);
  return (
    <p className="rf-hint tabular-nums" role="status">
      {size.limited
        ? t(
            "Saved at {width} × {height}: the largest size RF saves (64 MP), in the same proportions.",
            { width: size.width, height: size.height },
          )
        : t("Saved at {width} × {height} ({megapixels} MP)", {
            width: size.width,
            height: size.height,
            megapixels: size.megapixels,
          })}
    </p>
  );
}
