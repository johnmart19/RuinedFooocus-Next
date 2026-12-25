import type { EditorCapabilities } from "@/api/types";
import {
  CurvesEditor,
  type CurveInterpolation,
  type CurvesState,
} from "@/components/editor/CurvesEditor";
import { ToolCheck, ToolNumber, ToolSelect, ToolSlider } from "@/components/editor/ToolField";
import { useI18n } from "@/i18n/useI18n";

export interface AdjustImagePanelProps {
  capabilities: EditorCapabilities | null;
  utilityType: string;
  setUtilityType: (value: string) => void;
  shaderEffect: string;
  setShaderEffect: (value: string) => void;
  shaderAmount: number;
  setShaderAmount: (value: number) => void;
  shaderLevels: number;
  setShaderLevels: (value: number) => void;
  shaderGamma: number;
  setShaderGamma: (value: number) => void;
  shaderBlack: number;
  setShaderBlack: (value: number) => void;
  shaderWhite: number;
  setShaderWhite: (value: number) => void;
  filterRadius: number;
  setFilterRadius: (value: number) => void;
  filterSigma: number;
  setFilterSigma: (value: number) => void;
  filterStrength: number;
  setFilterStrength: (value: number) => void;
  filterFactor: number;
  setFilterFactor: (value: number) => void;
  adjustMasked: boolean;
  setAdjustMasked: (value: boolean) => void;
  curves: CurvesState;
  setCurves: (value: CurvesState) => void;
  curveInterpolation: CurveInterpolation;
  setCurveInterpolation: (value: CurveInterpolation) => void;
  effectLow: (effect: string) => number;
}

export function AdjustImagePanel({
  capabilities,
  utilityType,
  setUtilityType,
  shaderEffect,
  setShaderEffect,
  shaderAmount,
  setShaderAmount,
  shaderLevels,
  setShaderLevels,
  shaderGamma,
  setShaderGamma,
  shaderBlack,
  setShaderBlack,
  shaderWhite,
  setShaderWhite,
  filterRadius,
  setFilterRadius,
  filterSigma,
  setFilterSigma,
  filterStrength,
  setFilterStrength,
  filterFactor,
  setFilterFactor,
  adjustMasked,
  setAdjustMasked,
  curves,
  setCurves,
  curveInterpolation,
  setCurveInterpolation,
  effectLow,
}: AdjustImagePanelProps) {
  const { t } = useI18n();

  return (
    <>
      <ToolSelect
        label={t("Adjustment mode")}
        value={utilityType}
        onChange={setUtilityType}
        options={[
          { value: "glsl-effect", label: t("Picture effects") },
          { value: "image-curves", label: t("RGB curves") },
          ...(capabilities?.filter_modes || []).map((m) => ({
            value: m.id,
            label: m.label,
          })),
        ]}
      />

      {utilityType === "image-curves" ? (
        <CurvesEditor
          curves={curves}
          onChange={setCurves}
          interpolation={curveInterpolation}
          onInterpolationChange={setCurveInterpolation}
          interpolationOptions={
            capabilities?.curve_interpolations || ["monotone_cubic", "linear"]
          }
        />
      ) : utilityType === "glsl-effect" ? (
        <>
          <ToolSelect
            label={t("Effect")}
            value={shaderEffect}
            onChange={(val) => {
              // Effects without a minus side are on or off to a degree: in full at first.
              const low = effectLow(val);
              if (low !== effectLow(shaderEffect)) setShaderAmount(low < 0 ? 0.35 : 1);
              setShaderEffect(val);
            }}
            options={capabilities?.shader_effects || []}
          />
          <ToolSlider
            label={t("Amount")}
            min={effectLow(shaderEffect)}
            max={1}
            step={0.05}
            value={shaderAmount}
            onChange={setShaderAmount}
          />
          {shaderEffect === "levels" && (
            <>
              <ToolSlider
                label={t("Gamma")}
                min={0.2}
                max={3}
                step={0.05}
                value={shaderGamma}
                onChange={setShaderGamma}
              />
              <div className="grid grid-cols-2 gap-2">
                <ToolNumber
                  label={t("Black")}
                  stacked
                  min={0}
                  max={1}
                  step={0.05}
                  value={shaderBlack}
                  onChange={setShaderBlack}
                />
                <ToolNumber
                  label={t("White")}
                  stacked
                  min={0}
                  max={1}
                  step={0.05}
                  value={shaderWhite}
                  onChange={setShaderWhite}
                />
              </div>
            </>
          )}
          {shaderEffect === "posterize" && (
            <ToolNumber
              label={t("Levels")}
              min={2}
              max={32}
              value={shaderLevels}
              onChange={setShaderLevels}
            />
          )}
        </>
      ) : utilityType === "adjust-brightness" || utilityType === "adjust-contrast" ? (
        <ToolSlider
          label={t("Amount")}
          hint={t("1 leaves the picture as it is, lower is less, higher is more.")}
          min={0}
          max={2}
          step={0.05}
          value={filterFactor}
          onChange={setFilterFactor}
        />
      ) : (
        <>
          <ToolSlider
            label={t("Radius")}
            min={1}
            max={31}
            step={1}
            value={filterRadius}
            onChange={setFilterRadius}
          />
          <ToolSlider
            label={t("Sigma")}
            min={0.1}
            max={10}
            step={0.1}
            value={filterSigma}
            onChange={setFilterSigma}
          />
          {utilityType === "image-sharpen" && (
            <ToolSlider
              label={t("Strength")}
              min={0}
              max={2}
              step={0.05}
              value={filterStrength}
              onChange={setFilterStrength}
            />
          )}
        </>
      )}

      {utilityType !== "image-curves" && (
        <ToolCheck
          label={t("Only where I paint")}
          checked={adjustMasked}
          onChange={setAdjustMasked}
        />
      )}
    </>
  );
}
