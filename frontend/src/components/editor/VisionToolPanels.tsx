import type { EditorCapabilities } from "@/api/types";
import type { SegmentPoint } from "@/components/editor/EditorCanvas";
import {
  ToolCheck,
  ToolField,
  ToolNumber,
  ToolSelect,
  ToolSlider,
  ToolToggle,
} from "@/components/editor/ToolField";
import { ToolModelSelect } from "@/components/editor/ToolModelSelect";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { useI18n } from "@/i18n/useI18n";
import type { VisionSettings, WeVisOneSettings } from "@/lib/editorSettings";

export function DetectSegmentPanel({
  action,
  capabilities,
  visionModel,
  setVisionModel,
  segmentModel,
  setSegmentModel,
  afterToolDownload,
  segmentPoints,
  s,
  set,
}: {
  action: "detect" | "segment";
  capabilities: EditorCapabilities | null;
  visionModel: string;
  setVisionModel: (v: string) => void;
  segmentModel: string;
  setSegmentModel: (v: string) => void;
  afterToolDownload: (filename: string) => void;
  segmentPoints: SegmentPoint[];
  s: VisionSettings;
  set: (patch: Partial<VisionSettings>) => void;
}) {
  const { t } = useI18n();

  return (
    <>
      {((action === "segment" ? capabilities?.segment_models : capabilities?.vision_models)
        ?.length ?? 0) +
        (capabilities?.downloads?.[action]?.length ?? 0) >
        0 && (
        <ToolModelSelect
          label={t("Model")}
          value={action === "segment" ? segmentModel : visionModel}
          onChange={(val) => (action === "segment" ? setSegmentModel(val) : setVisionModel(val))}
          installed={
            (action === "segment" ? capabilities?.segment_models : capabilities?.vision_models) ||
            []
          }
          downloads={capabilities?.downloads?.[action]}
          onDownloaded={afterToolDownload}
        />
      )}

      {action === "detect" && (
        <>
          <ToolSelect
            label={t("What to find")}
            value={s.detectClass}
            onChange={(detectClass) => set({ detectClass })}
            searchable
            options={[
              { value: "all", label: t("Everything it knows") },
              ...(capabilities?.coco_classes || []),
            ]}
          />
          <ToolNumber
            label={t("Max objects")}
            min={1}
            max={500}
            value={s.detectMaxCount}
            onChange={(detectMaxCount) => set({ detectMaxCount })}
          />
        </>
      )}

      {action === "segment" && (
        <>
          <div className="space-y-1">
            <span className="rf-label block">{t("Segment by")}</span>
            <div className="grid grid-cols-3 gap-1.5">
              {(
                [
                  ["points", "Points"],
                  ["boxes", "Boxes"],
                  ["text", "Text (SAM 3)"],
                ] as const
              ).map(([by, label]) => (
                <ToolToggle
                  key={by}
                  pressed={s.segmentBy === by}
                  onClick={() => set({ segmentBy: by })}
                >
                  {t(label)}
                </ToolToggle>
              ))}
            </div>
            {s.segmentBy === "points" && (
              <p className="rf-hint tabular-nums">
                {t("Points placed")}: +{segmentPoints.filter((p) => p.positive).length} / −
                {segmentPoints.filter((p) => !p.positive).length}
              </p>
            )}
          </div>
          {s.segmentBy === "text" && (
            <ToolField
              label={t("What to find")}
              hint={t("Separate with commas. person finds all of them, person:2 at most two.")}
              stacked
            >
              <input
                type="text"
                value={s.segmentText}
                onChange={(e) => set({ segmentText: e.target.value })}
                placeholder={t("person:2, dog")}
                className="rf-input h-8 w-full px-2 text-xs"
              />
            </ToolField>
          )}
          {s.segmentBy !== "points" && (
            <ToolCheck
              label={t("One image per object")}
              checked={s.segmentIndividual}
              onChange={(segmentIndividual) => set({ segmentIndividual })}
            />
          )}
          <div className="space-y-1">
            <span className="rf-label block">{t("Result")}</span>
            <div className="grid grid-cols-2 gap-1.5">
              {(
                [
                  ["cutout", "Cutout"],
                  ["mask", "Mask"],
                ] as const
              ).map(([mode, label]) => (
                <ToolToggle
                  key={mode}
                  pressed={s.segmentOutput === mode}
                  onClick={() => set({ segmentOutput: mode })}
                >
                  {t(label)}
                </ToolToggle>
              ))}
            </div>
          </div>
          <ToolSlider
            label={t("Clean up the edges (refine passes)")}
            min={0}
            max={5}
            step={1}
            value={s.segmentRefine}
            onChange={(segmentRefine) => set({ segmentRefine })}
          />
        </>
      )}

      {/* What you point at or box is taken as it is: only words are searched for. */}
      {(action === "detect" || s.segmentBy === "text") && (
        <ToolSlider
          label={t("Threshold")}
          hint={t("Lower finds more, higher only what it is sure of.")}
          min={0.05}
          max={0.95}
          step={0.05}
          value={s.threshold}
          onChange={(threshold) => set({ threshold })}
        />
      )}
    </>
  );
}

export function WeVisOnePanel({
  action,
  capabilities,
  wevisoneModel,
  setWevisoneModel,
  afterToolDownload,
  s,
  set,
}: {
  action: "wevisone-detect" | "wevisone-matte";
  capabilities: EditorCapabilities | null;
  wevisoneModel: string;
  setWevisoneModel: (v: string) => void;
  afterToolDownload: (filename: string) => void;
  s: WeVisOneSettings;
  set: (patch: Partial<WeVisOneSettings>) => void;
}) {
  const { t } = useI18n();

  return (
    <>
      {(capabilities?.wevisone_models?.length ?? 0) > 0 ||
      (capabilities?.downloads?.wevisone?.length ?? 0) > 0 ? (
        <ToolModelSelect
          label={t("Model")}
          value={wevisoneModel}
          onChange={(val) => setWevisoneModel(val)}
          installed={capabilities?.wevisone_models || []}
          downloads={capabilities?.downloads?.wevisone}
          onDownloaded={afterToolDownload}
        />
      ) : (
        <p className="rf-hint">{t("No WeVisOne-VL 2B or 4B encoder installed in models/clip.")}</p>
      )}
      <ToolField
        label={action === "wevisone-detect" ? t("Object labels") : t("Subject description")}
        stacked
      >
        <textarea
          rows={3}
          value={s.query}
          onChange={(e) => set({ query: e.target.value })}
          placeholder={
            action === "wevisone-detect"
              ? t("One object label per line (e.g. person)")
              : t("Describe the subject to isolate (e.g. person)")
          }
          className="rf-input block w-full resize-y px-3 py-2 text-xs"
        />
      </ToolField>
      {action === "wevisone-matte" && (
        <ToolSelect
          label={t("Result")}
          value={s.output}
          onChange={(val) => set({ output: val as "cutout" | "mask" | "overlay" })}
          searchable={false}
          options={[
            { value: "cutout", label: t("Cutout") },
            { value: "mask", label: t("Grayscale matte") },
            { value: "overlay", label: t("Overlay") },
          ]}
        />
      )}
      <CollapsibleSection title={t("Advanced options")}>
        <ToolNumber
          label={t("Max answer length")}
          min={1}
          max={32768}
          step={64}
          value={s.maxLength}
          onChange={(maxLength) => set({ maxLength })}
        />
      </CollapsibleSection>
    </>
  );
}
