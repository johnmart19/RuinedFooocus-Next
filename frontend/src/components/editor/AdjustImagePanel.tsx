import type { EditorCapabilities } from "@/api/types";
import {
  CurvesEditor,
  type CurveInterpolation,
  type CurvesState,
} from "@/components/editor/CurvesEditor";
import { ToolCheck, ToolNumber, ToolSelect, ToolSlider } from "@/components/editor/ToolField";
import { useI18n } from "@/i18n/useI18n";
import type { AdjustSettings } from "@/lib/editorSettings";

export function AdjustImagePanel({
  capabilities,
  curves,
  setCurves,
  curveInterpolation,
  setCurveInterpolation,
  s,
  set,
}: {
  capabilities: EditorCapabilities | null;
  curves: CurvesState;
  setCurves: (value: CurvesState) => void;
  curveInterpolation: CurveInterpolation;
  setCurveInterpolation: (value: CurveInterpolation) => void;
  s: AdjustSettings;
  set: (patch: Partial<AdjustSettings>) => void;
}) {
  const { t } = useI18n();

  const effectLow = (effect: string) =>
    capabilities?.shader_effects.find((e) => e.value === effect)?.min ?? -1;

  const sigma = (label: string) => (
    <ToolSlider
      label={label}
      min={0.1}
      max={10}
      step={0.1}
      value={s.sigma}
      onChange={(value) => set({ sigma: value })}
    />
  );

  return (
    <>
      <ToolSelect
        label={t("What to change")}
        value={s.type}
        onChange={(type) => set({ type })}
        options={[
          { value: "glsl-effect", label: t("Picture effects") },
          { value: "image-curves", label: t("RGB curves") },
          ...(capabilities?.filter_modes || []).map((m) => ({
            value: m.id,
            label: m.label,
          })),
        ]}
      />

      {s.type === "image-curves" ? (
        <CurvesEditor
          curves={curves}
          onChange={setCurves}
          interpolation={curveInterpolation}
          onInterpolationChange={setCurveInterpolation}
          interpolationOptions={capabilities?.curve_interpolations || ["monotone_cubic", "linear"]}
        />
      ) : s.type === "glsl-effect" ? (
        <>
          <ToolSelect
            label={t("Effect")}
            value={s.effect}
            onChange={(val) => {
              // Effects without a minus side are on or off to a degree: in full at first.
              const low = effectLow(val);
              const start = low < 0 ? 0.35 : 1;
              set({ effect: val, ...(low !== effectLow(s.effect) ? { amount: start } : {}) });
            }}
            options={capabilities?.shader_effects || []}
          />
          <ToolSlider
            label={t("Amount")}
            min={effectLow(s.effect)}
            max={1}
            step={0.05}
            value={s.amount}
            onChange={(amount) => set({ amount })}
          />
          {s.effect === "levels" && (
            <>
              <ToolSlider
                label={t("Gamma")}
                min={0.2}
                max={3}
                step={0.05}
                value={s.gamma}
                onChange={(gamma) => set({ gamma })}
              />
              <div className="grid grid-cols-2 gap-2">
                <ToolNumber
                  label={t("Black")}
                  stacked
                  min={0}
                  max={1}
                  step={0.05}
                  value={s.black}
                  onChange={(black) => set({ black })}
                />
                <ToolNumber
                  label={t("White")}
                  stacked
                  min={0}
                  max={1}
                  step={0.05}
                  value={s.white}
                  onChange={(white) => set({ white })}
                />
              </div>
            </>
          )}
          {s.effect === "posterize" && (
            <ToolNumber
              label={t("Levels")}
              min={2}
              max={32}
              value={s.levels}
              onChange={(levels) => set({ levels })}
            />
          )}
        </>
      ) : s.type === "adjust-brightness" || s.type === "adjust-contrast" ? (
        <ToolSlider
          label={t("Amount")}
          hint={t("1 leaves the picture as it is, lower is less, higher is more.")}
          min={0}
          max={2}
          step={0.05}
          value={s.factor}
          onChange={(factor) => set({ factor })}
        />
      ) : (
        <>
          {/* The common choice first; a blur is as strong as its sigma. */}
          {s.type === "image-sharpen" ? (
            <ToolSlider
              label={t("Strength")}
              min={0}
              max={2}
              step={0.05}
              value={s.strength}
              onChange={(strength) => set({ strength })}
            />
          ) : (
            sigma(t("Strength"))
          )}
          <ToolSlider
            label={t("Radius")}
            min={1}
            max={31}
            step={1}
            value={s.radius}
            onChange={(radius) => set({ radius })}
          />
          {s.type === "image-sharpen" && sigma(t("Sigma"))}
        </>
      )}

      {s.type !== "image-curves" && (
        <ToolCheck
          label={t("Only where I paint")}
          checked={s.masked}
          onChange={(masked) => set({ masked })}
        />
      )}
    </>
  );
}
