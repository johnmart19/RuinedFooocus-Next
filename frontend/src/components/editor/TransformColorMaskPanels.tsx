import type { ReactNode } from "react";
import type { EditorCapabilities } from "@/api/types";
import {
  ToolCheck,
  ToolColor,
  ToolField,
  ToolNumber,
  ToolSelect,
  ToolSlider,
} from "@/components/editor/ToolField";
import { MediaDropZone } from "@/components/ui/MediaDropZone";
import { useI18n } from "@/i18n/useI18n";
import {
  maskIsPainted,
  type ColorSettings,
  type MaskSettings,
  type TransformSettings,
} from "@/lib/editorSettings";
import { TOOL_CHOICES, namedChoices } from "@/lib/editorTools";

export function TransformPanel({
  capabilities,
  size,
  marginFields,
  s,
  set,
}: {
  capabilities: EditorCapabilities | null;
  /** The size it gives: the chosen one, else the picture's own. */
  size: { width: number; height: number };
  marginFields: ReactNode;
  s: TransformSettings;
  set: (patch: Partial<TransformSettings>) => void;
}) {
  const { t } = useI18n();

  return (
    <>
      <ToolSelect
        label={t("What do you want to do?")}
        hint={
          s.operation === "crop-to-mask"
            ? t("Paint over the part to keep. The picture is cropped to it.")
            : undefined
        }
        value={s.operation}
        onChange={(operation) => set({ operation })}
        options={namedChoices(capabilities?.transform_operations, TOOL_CHOICES.TRANSFORMS, t)}
      />
      {(s.operation === "resize" || s.operation === "crop") && (
        <div className="grid grid-cols-2 gap-2">
          <ToolNumber
            label={t("Width")}
            stacked
            min={0}
            max={16384}
            value={size.width}
            onChange={(width) => set({ width })}
          />
          <ToolNumber
            label={t("Height")}
            stacked
            min={0}
            max={16384}
            value={size.height}
            onChange={(height) => set({ height })}
          />
          {s.operation === "crop" && (
            <>
              <ToolNumber
                label={t("From the left (px)")}
                stacked
                min={0}
                max={16384}
                value={s.x}
                onChange={(x) => set({ x })}
              />
              <ToolNumber
                label={t("From the top (px)")}
                stacked
                min={0}
                max={16384}
                value={s.y}
                onChange={(y) => set({ y })}
              />
            </>
          )}
        </div>
      )}
      {s.operation === "resize" && (
        <>
          <ToolSelect
            label={t("Fit")}
            value={s.fit}
            onChange={(fit) => set({ fit })}
            options={namedChoices(capabilities?.transform_fits, TOOL_CHOICES.FITS, t)}
          />
          <ToolSelect
            label={t("Method")}
            value={s.interpolation}
            onChange={(interpolation) => set({ interpolation })}
            options={namedChoices(capabilities?.transform_interpolations, TOOL_CHOICES.SCALING, t)}
          />
        </>
      )}
      {s.operation === "rotate" && (
        <ToolSelect
          label={t("Rotation")}
          value={s.rotation}
          onChange={(rotation) => set({ rotation })}
          options={namedChoices(
            capabilities?.transform_rotations?.filter((id) => id !== "none"),
            TOOL_CHOICES.TURNS,
            t,
          )}
        />
      )}
      {s.operation === "flip" && (
        <ToolSelect
          label={t("Direction")}
          value={s.flip}
          onChange={(flip) => set({ flip })}
          options={namedChoices(capabilities?.transform_flips, TOOL_CHOICES.FLIPS, t)}
        />
      )}
      {s.operation === "straighten" && (
        <ToolSlider
          label={t("Angle")}
          min={-45}
          max={45}
          step={0.5}
          value={s.angle}
          shown={`${s.angle}°`}
          onChange={(angle) => set({ angle })}
        />
      )}
      {s.operation === "pad" && (
        <>
          {marginFields}
          <ToolSelect
            label={t("Padding style")}
            value={s.paddingStyle}
            onChange={(paddingStyle) => set({ paddingStyle })}
            options={namedChoices(capabilities?.transform_padding_styles, TOOL_CHOICES.BORDERS, t)}
          />
          {s.paddingStyle === "color" && (
            <ToolColor
              label={t("Color")}
              value={s.paddingColor}
              onChange={(paddingColor) => set({ paddingColor })}
            />
          )}
        </>
      )}
    </>
  );
}

export function ColorPanel({
  capabilities,
  s,
  set,
}: {
  capabilities: EditorCapabilities | null;
  s: ColorSettings;
  set: (patch: Partial<ColorSettings>) => void;
}) {
  const { t } = useI18n();

  return (
    <>
      <ToolSelect
        label={t("What do you want to do?")}
        value={s.operation}
        onChange={(operation) => set({ operation })}
        options={namedChoices(
          capabilities?.color_operations?.filter((id) => id !== "sdr-to-hdr"),
          TOOL_CHOICES.COLORS,
          t,
        )}
      />
      {(s.operation === "blend" || s.operation === "transfer") && (
        <>
          <MediaDropZone
            kind="image"
            label={t("Second picture")}
            accept="image/*"
            pickFromGallery
            required
            value={s.reference}
            onChange={(reference) => set({ reference })}
          />
          {s.operation === "blend" ? (
            <>
              <ToolSelect
                label={t("Blend mode")}
                value={s.blendMode}
                onChange={(blendMode) => set({ blendMode })}
                options={namedChoices(capabilities?.color_blend_modes, TOOL_CHOICES.BLENDS, t)}
              />
              <ToolSlider
                label={t("Strength")}
                min={0}
                max={1}
                step={0.05}
                value={s.blendFactor}
                onChange={(blendFactor) => set({ blendFactor })}
              />
            </>
          ) : (
            <>
              <ToolSelect
                label={t("Method")}
                value={s.transferMethod}
                onChange={(transferMethod) => set({ transferMethod })}
                options={namedChoices(
                  capabilities?.color_transfer_methods,
                  TOOL_CHOICES.TRANSFERS,
                  t,
                )}
              />
              <ToolSlider
                label={t("Strength")}
                min={0}
                max={1}
                step={0.05}
                value={s.transferStrength}
                onChange={(transferStrength) => set({ transferStrength })}
              />
            </>
          )}
        </>
      )}
      {s.operation === "quantize" && (
        <>
          <ToolNumber
            label={t("Number of colors")}
            min={2}
            max={256}
            value={s.colors}
            onChange={(colors) => set({ colors })}
          />
          <ToolSelect
            label={t("Transitions")}
            value={s.dither}
            onChange={(dither) => set({ dither })}
            options={namedChoices(capabilities?.color_dithers, TOOL_CHOICES.DITHERS, t)}
          />
        </>
      )}
      {s.operation === "text-overlay" && (
        <>
          <ToolField label={t("Text")} stacked>
            <input
              type="text"
              value={s.text}
              onChange={(e) => set({ text: e.target.value })}
              placeholder={t("Overlay caption text")}
              className="rf-input h-8 w-full px-2 text-xs"
            />
          </ToolField>
          <ToolNumber
            label={t("Text size (% of the height)")}
            min={0.5}
            max={50}
            step={0.5}
            value={s.textSize}
            onChange={(textSize) => set({ textSize })}
          />
          <div className="grid grid-cols-2 gap-2">
            <ToolSelect
              label={t("Position")}
              value={s.textPosition}
              onChange={(textPosition) => set({ textPosition })}
              options={namedChoices(["top", "bottom"], TOOL_CHOICES.PLACES, t)}
            />
            <ToolSelect
              label={t("Alignment")}
              value={s.textAlign}
              onChange={(textAlign) => set({ textAlign })}
              options={namedChoices(["left", "center", "right"], TOOL_CHOICES.PLACES, t)}
            />
          </div>
          <ToolColor
            label={t("Color")}
            value={s.textColor}
            onChange={(textColor) => set({ textColor })}
          />
        </>
      )}
      {s.operation === "morphology" && (
        <>
          <ToolSelect
            label={t("Effect")}
            value={s.morphology}
            onChange={(morphology) => set({ morphology })}
            options={namedChoices(
              capabilities?.color_morphology_operations,
              TOOL_CHOICES.SHAPES,
              t,
            )}
          />
          <ToolNumber
            label={t("Size (px)")}
            min={1}
            max={31}
            step={2}
            value={s.kernel}
            onChange={(kernel) => set({ kernel })}
          />
        </>
      )}
    </>
  );
}

export function MaskPanel({
  capabilities,
  s,
  set,
}: {
  capabilities: EditorCapabilities | null;
  s: MaskSettings;
  set: (patch: Partial<MaskSettings>) => void;
}) {
  const { t } = useI18n();

  return (
    <>
      <ToolSelect
        label={t("What do you want to do?")}
        hint={maskIsPainted(s.operation) ? t("Works on what you paint in the picture.") : undefined}
        value={s.operation}
        onChange={(operation) => set({ operation })}
        options={namedChoices(
          capabilities?.mask_operations?.filter((m) => m !== "composite"),
          TOOL_CHOICES.MASKS,
          t,
        )}
      />
      {s.operation === "grow" && (
        <>
          <ToolNumber
            label={t("Expand (px)")}
            hint={t("A minus value makes it smaller.")}
            min={-256}
            max={256}
            value={s.expand}
            onChange={(expand) => set({ expand })}
          />
          <ToolCheck
            label={t("Round the corners")}
            checked={s.tapered}
            onChange={(tapered) => set({ tapered })}
          />
        </>
      )}
      {s.operation === "feather" && (
        <div className="grid grid-cols-4 gap-2">
          {(
            [
              ["left", "Left"],
              ["top", "Top"],
              ["right", "Right"],
              ["bottom", "Bottom"],
            ] as const
          ).map(([edge, label]) => (
            <ToolNumber
              key={edge}
              label={t(label)}
              stacked
              min={0}
              max={16384}
              value={s.margins[edge]}
              onChange={(value) => set({ margins: { ...s.margins, [edge]: value } })}
            />
          ))}
        </div>
      )}
      {s.operation === "channel" && (
        <ToolSelect
          label={t("Color channel")}
          value={s.channel}
          onChange={(channel) => set({ channel })}
          options={namedChoices(capabilities?.mask_channels, TOOL_CHOICES.CHANNELS, t)}
        />
      )}
      {s.operation === "color" && (
        <>
          <ToolColor label={t("Color")} value={s.color} onChange={(color) => set({ color })} />
          <ToolNumber
            label={t("Similar colors (0 = only this one)")}
            min={0}
            max={255}
            value={s.tolerance}
            onChange={(tolerance) => set({ tolerance })}
          />
        </>
      )}
      {s.operation === "threshold" && (
        <ToolSlider
          label={t("Threshold")}
          min={0}
          max={1}
          step={0.05}
          value={s.threshold}
          onChange={(threshold) => set({ threshold })}
        />
      )}
      {s.operation !== "invert" && (
        <ToolCheck
          label={t("Invert mask")}
          checked={s.invert}
          onChange={(invert) => set({ invert })}
        />
      )}
    </>
  );
}
