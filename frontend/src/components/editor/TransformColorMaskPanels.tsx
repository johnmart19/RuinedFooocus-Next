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
import { TOOL_CHOICES, namedChoices } from "@/lib/editorTools";

export function TransformPanel({
  capabilities,
  cropsToMask,
  marginFields,
  transformOp,
  setTransformOp,
  transformWidth,
  setTransformWidth,
  transformHeight,
  setTransformHeight,
  transformX,
  setTransformX,
  transformY,
  setTransformY,
  transformFit,
  setTransformFit,
  transformInterp,
  setTransformInterp,
  transformFsrVer,
  setTransformFsrVer,
  transformRotation,
  setTransformRotation,
  transformFlip,
  setTransformFlip,
  transformAngle,
  setTransformAngle,
  transformPaddingStyle,
  setTransformPaddingStyle,
  transformPaddingColor,
  setTransformPaddingColor,
}: {
  capabilities: EditorCapabilities | null;
  cropsToMask: boolean;
  marginFields: ReactNode;
  transformOp: string;
  setTransformOp: (v: string) => void;
  transformWidth: number;
  setTransformWidth: (v: number) => void;
  transformHeight: number;
  setTransformHeight: (v: number) => void;
  transformX: number;
  setTransformX: (v: number) => void;
  transformY: number;
  setTransformY: (v: number) => void;
  transformFit: string;
  setTransformFit: (v: string) => void;
  transformInterp: string;
  setTransformInterp: (v: string) => void;
  transformFsrVer: string;
  setTransformFsrVer: (v: string) => void;
  transformRotation: string;
  setTransformRotation: (v: string) => void;
  transformFlip: string;
  setTransformFlip: (v: string) => void;
  transformAngle: number;
  setTransformAngle: (v: number) => void;
  transformPaddingStyle: string;
  setTransformPaddingStyle: (v: string) => void;
  transformPaddingColor: string;
  setTransformPaddingColor: (v: string) => void;
}) {
  const { t } = useI18n();

  return (
    <>
      <ToolSelect
        label={t("Transform operation")}
        hint={
          cropsToMask
            ? t("Paint over the part to keep. The picture is cropped to it.")
            : undefined
        }
        value={transformOp}
        onChange={setTransformOp}
        options={namedChoices(capabilities?.transform_operations, TOOL_CHOICES.TRANSFORMS, t)}
      />
      {(transformOp === "resize" || transformOp === "crop") && (
        <div className="grid grid-cols-2 gap-2">
          <ToolNumber
            label={t("Width")}
            stacked
            min={0}
            max={16384}
            value={transformWidth}
            onChange={setTransformWidth}
          />
          <ToolNumber
            label={t("Height")}
            stacked
            min={0}
            max={16384}
            value={transformHeight}
            onChange={setTransformHeight}
          />
          {transformOp === "crop" && (
            <>
              <ToolNumber
                label={t("From the left (px)")}
                stacked
                min={0}
                max={16384}
                value={transformX}
                onChange={setTransformX}
              />
              <ToolNumber
                label={t("From the top (px)")}
                stacked
                min={0}
                max={16384}
                value={transformY}
                onChange={setTransformY}
              />
            </>
          )}
        </div>
      )}
      {transformOp === "resize" && (
        <>
          <ToolSelect
            label={t("Fit")}
            value={transformFit}
            onChange={setTransformFit}
            options={namedChoices(capabilities?.transform_fits, TOOL_CHOICES.FITS, t)}
          />
          <ToolSelect
            label={t("Method")}
            value={transformInterp}
            onChange={setTransformInterp}
            options={namedChoices(
              capabilities?.transform_interpolations,
              TOOL_CHOICES.SCALING,
              t,
            )}
          />
          {transformInterp === "amd-fsr" && (
            <ToolSelect
              label={t("AMD FSR version")}
              value={transformFsrVer}
              onChange={setTransformFsrVer}
              options={(
                capabilities?.transform_fsr_versions || ["fsr4", "fsr3", "fsr2", "fsr1"]
              ).map((id) => ({ value: id, label: id.replace(/^fsr/, "FSR ") }))}
            />
          )}
        </>
      )}
      {transformOp === "rotate" && (
        <ToolSelect
          label={t("Rotation")}
          value={transformRotation}
          onChange={setTransformRotation}
          options={namedChoices(
            capabilities?.transform_rotations?.filter((id) => id !== "none"),
            TOOL_CHOICES.TURNS,
            t,
          )}
        />
      )}
      {transformOp === "flip" && (
        <ToolSelect
          label={t("Direction")}
          value={transformFlip}
          onChange={setTransformFlip}
          options={namedChoices(capabilities?.transform_flips, TOOL_CHOICES.FLIPS, t)}
        />
      )}
      {transformOp === "straighten" && (
        <ToolSlider
          label={t("Angle")}
          min={-45}
          max={45}
          step={0.5}
          value={transformAngle}
          shown={`${transformAngle}°`}
          onChange={setTransformAngle}
        />
      )}
      {transformOp === "pad" && (
        <>
          {marginFields}
          <ToolSelect
            label={t("Padding style")}
            value={transformPaddingStyle}
            onChange={setTransformPaddingStyle}
            options={namedChoices(
              capabilities?.transform_padding_styles,
              TOOL_CHOICES.BORDERS,
              t,
            )}
          />
          {transformPaddingStyle === "color" && (
            <ToolColor
              label={t("Color")}
              value={transformPaddingColor}
              onChange={setTransformPaddingColor}
            />
          )}
        </>
      )}
    </>
  );
}

export function ColorPanel({
  capabilities,
  colorOp,
  setColorOp,
  colorRef,
  setColorRef,
  colorBlendMode,
  setColorBlendMode,
  colorBlendFactor,
  setColorBlendFactor,
  colorTransferMethod,
  setColorTransferMethod,
  colorTransferStrength,
  setColorTransferStrength,
  colorQuantizeColors,
  setColorQuantizeColors,
  colorQuantizeDither,
  setColorQuantizeDither,
  colorText,
  setColorText,
  colorTextSize,
  setColorTextSize,
  colorTextPos,
  setColorTextPos,
  colorTextAlign,
  setColorTextAlign,
  colorTextHex,
  setColorTextHex,
  colorMorphOp,
  setColorMorphOp,
  colorMorphKernel,
  setColorMorphKernel,
}: {
  capabilities: EditorCapabilities | null;
  colorOp: string;
  setColorOp: (v: string) => void;
  colorRef: { path: string; url: string } | null;
  setColorRef: (v: { path: string; url: string } | null) => void;
  colorBlendMode: string;
  setColorBlendMode: (v: string) => void;
  colorBlendFactor: number;
  setColorBlendFactor: (v: number) => void;
  colorTransferMethod: string;
  setColorTransferMethod: (v: string) => void;
  colorTransferStrength: number;
  setColorTransferStrength: (v: number) => void;
  colorQuantizeColors: number;
  setColorQuantizeColors: (v: number) => void;
  colorQuantizeDither: string;
  setColorQuantizeDither: (v: string) => void;
  colorText: string;
  setColorText: (v: string) => void;
  colorTextSize: number;
  setColorTextSize: (v: number) => void;
  colorTextPos: string;
  setColorTextPos: (v: string) => void;
  colorTextAlign: string;
  setColorTextAlign: (v: string) => void;
  colorTextHex: string;
  setColorTextHex: (v: string) => void;
  colorMorphOp: string;
  setColorMorphOp: (v: string) => void;
  colorMorphKernel: number;
  setColorMorphKernel: (v: number) => void;
}) {
  const { t } = useI18n();

  return (
    <>
      <ToolSelect
        label={t("Color operation")}
        value={colorOp}
        onChange={setColorOp}
        options={namedChoices(
          capabilities?.color_operations?.filter((id) => id !== "sdr-to-hdr"),
          TOOL_CHOICES.COLORS,
          t,
        )}
      />
      {(colorOp === "blend" || colorOp === "transfer") && (
        <>
          <MediaDropZone
            kind="image"
            label={t("Second picture")}
            accept="image/*"
            pickFromGallery
            required
            value={colorRef}
            onChange={setColorRef}
          />
          {colorOp === "blend" ? (
            <>
              <ToolSelect
                label={t("Blend mode")}
                value={colorBlendMode}
                onChange={setColorBlendMode}
                options={namedChoices(capabilities?.color_blend_modes, TOOL_CHOICES.BLENDS, t)}
              />
              <ToolSlider
                label={t("Strength")}
                min={0}
                max={1}
                step={0.05}
                value={colorBlendFactor}
                onChange={setColorBlendFactor}
              />
            </>
          ) : (
            <>
              <ToolSelect
                label={t("Method")}
                value={colorTransferMethod}
                onChange={setColorTransferMethod}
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
                value={colorTransferStrength}
                onChange={setColorTransferStrength}
              />
            </>
          )}
        </>
      )}
      {colorOp === "quantize" && (
        <>
          <ToolNumber
            label={t("Number of colors")}
            min={2}
            max={256}
            value={colorQuantizeColors}
            onChange={setColorQuantizeColors}
          />
          <ToolSelect
            label={t("Transitions")}
            value={colorQuantizeDither}
            onChange={setColorQuantizeDither}
            options={namedChoices(capabilities?.color_dithers, TOOL_CHOICES.DITHERS, t)}
          />
        </>
      )}
      {colorOp === "text-overlay" && (
        <>
          <ToolField label={t("Text")} stacked>
            <input
              type="text"
              value={colorText}
              onChange={(e) => setColorText(e.target.value)}
              placeholder={t("Overlay caption text")}
              className="rf-input h-8 w-full px-2 text-xs"
            />
          </ToolField>
          <ToolNumber
            label={t("Text size (% of the height)")}
            min={0.5}
            max={50}
            step={0.5}
            value={colorTextSize}
            onChange={setColorTextSize}
          />
          <div className="grid grid-cols-2 gap-2">
            <ToolSelect
              label={t("Position")}
              value={colorTextPos}
              onChange={setColorTextPos}
              options={namedChoices(["top", "bottom"], TOOL_CHOICES.PLACES, t)}
            />
            <ToolSelect
              label={t("Alignment")}
              value={colorTextAlign}
              onChange={setColorTextAlign}
              options={namedChoices(["left", "center", "right"], TOOL_CHOICES.PLACES, t)}
            />
          </div>
          <ToolColor label={t("Color")} value={colorTextHex} onChange={setColorTextHex} />
        </>
      )}
      {colorOp === "morphology" && (
        <>
          <ToolSelect
            label={t("Effect")}
            value={colorMorphOp}
            onChange={setColorMorphOp}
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
            value={colorMorphKernel}
            onChange={setColorMorphKernel}
          />
        </>
      )}
    </>
  );
}

export function MaskPanel({
  capabilities,
  paintsMask,
  maskOp,
  setMaskOp,
  maskExpand,
  setMaskExpand,
  maskTapered,
  setMaskTapered,
  maskMargins,
  setMaskMargins,
  maskChannel,
  setMaskChannel,
  maskColorHex,
  setMaskColorHex,
  maskColorTol,
  setMaskColorTol,
  maskThreshold,
  setMaskThreshold,
  maskInvert,
  setMaskInvert,
}: {
  capabilities: EditorCapabilities | null;
  paintsMask: boolean;
  maskOp: string;
  setMaskOp: (v: string) => void;
  maskExpand: number;
  setMaskExpand: (v: number) => void;
  maskTapered: boolean;
  setMaskTapered: (v: boolean) => void;
  maskMargins: { left: number; top: number; right: number; bottom: number };
  setMaskMargins: React.Dispatch<
    React.SetStateAction<{ left: number; top: number; right: number; bottom: number }>
  >;
  maskChannel: string;
  setMaskChannel: (v: string) => void;
  maskColorHex: string;
  setMaskColorHex: (v: string) => void;
  maskColorTol: number;
  setMaskColorTol: (v: number) => void;
  maskThreshold: number;
  setMaskThreshold: (v: number) => void;
  maskInvert: boolean;
  setMaskInvert: (v: boolean) => void;
}) {
  const { t } = useI18n();

  return (
    <>
      <ToolSelect
        label={t("Mask operation")}
        hint={paintsMask ? t("Works on what you paint in the picture.") : undefined}
        value={maskOp}
        onChange={setMaskOp}
        options={namedChoices(
          capabilities?.mask_operations?.filter((m) => m !== "composite"),
          TOOL_CHOICES.MASKS,
          t,
        )}
      />
      {maskOp === "grow" && (
        <>
          <ToolNumber
            label={t("Expand (px)")}
            min={-256}
            max={256}
            value={maskExpand}
            onChange={setMaskExpand}
          />
          <ToolCheck
            label={t("Tapered corners")}
            checked={maskTapered}
            onChange={setMaskTapered}
          />
        </>
      )}
      {maskOp === "feather" && (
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
              value={maskMargins[edge]}
              onChange={(value) => setMaskMargins((prev) => ({ ...prev, [edge]: value }))}
            />
          ))}
        </div>
      )}
      {maskOp === "channel" && (
        <ToolSelect
          label={t("Color channel")}
          value={maskChannel}
          onChange={setMaskChannel}
          options={namedChoices(capabilities?.mask_channels, TOOL_CHOICES.CHANNELS, t)}
        />
      )}
      {maskOp === "color" && (
        <>
          <ToolColor label={t("Color")} value={maskColorHex} onChange={setMaskColorHex} />
          <ToolNumber
            label={t("Similar colors (0 = only this one)")}
            min={0}
            max={255}
            value={maskColorTol}
            onChange={setMaskColorTol}
          />
        </>
      )}
      {maskOp === "threshold" && (
        <ToolSlider
          label={t("Threshold")}
          min={0}
          max={1}
          step={0.05}
          value={maskThreshold}
          onChange={setMaskThreshold}
        />
      )}
      {maskOp !== "invert" && (
        <ToolCheck label={t("Invert mask")} checked={maskInvert} onChange={setMaskInvert} />
      )}
    </>
  );
}
