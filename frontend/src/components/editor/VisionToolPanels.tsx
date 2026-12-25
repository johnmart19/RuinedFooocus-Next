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
import { useI18n } from "@/i18n/useI18n";

export function DetectSegmentPanel({
  action,
  capabilities,
  visionModel,
  setVisionModel,
  segmentModel,
  setSegmentModel,
  afterToolDownload,
  detectClass,
  setDetectClass,
  detectMaxCount,
  setDetectMaxCount,
  segmentBy,
  setSegmentBy,
  segmentPoints,
  segmentText,
  setSegmentText,
  segmentIndividual,
  setSegmentIndividual,
  segmentOutput,
  setSegmentOutput,
  segmentRefine,
  setSegmentRefine,
  visionThreshold,
  setVisionThreshold,
}: {
  action: "detect" | "segment";
  capabilities: EditorCapabilities | null;
  visionModel: string;
  setVisionModel: (v: string) => void;
  segmentModel: string;
  setSegmentModel: (v: string) => void;
  afterToolDownload: (filename: string) => void;
  detectClass: string;
  setDetectClass: (v: string) => void;
  detectMaxCount: number;
  setDetectMaxCount: (v: number) => void;
  segmentBy: "points" | "boxes" | "text";
  setSegmentBy: (v: "points" | "boxes" | "text") => void;
  segmentPoints: SegmentPoint[];
  segmentText: string;
  setSegmentText: (v: string) => void;
  segmentIndividual: boolean;
  setSegmentIndividual: (v: boolean) => void;
  segmentOutput: "cutout" | "mask";
  setSegmentOutput: (v: "cutout" | "mask") => void;
  segmentRefine: number;
  setSegmentRefine: (v: number) => void;
  visionThreshold: number;
  setVisionThreshold: (v: number) => void;
}) {
  const { t } = useI18n();

  return (
    <>
      {((action === "segment" ? capabilities?.segment_models : capabilities?.vision_models)
        ?.length ?? 0) +
        (capabilities?.downloads?.[action]?.length ?? 0) >
        0 && (
        <ToolModelSelect
          label={t("Vision model")}
          value={action === "segment" ? segmentModel : visionModel}
          onChange={(val) =>
            action === "segment" ? setSegmentModel(val) : setVisionModel(val)
          }
          installed={
            (action === "segment"
              ? capabilities?.segment_models
              : capabilities?.vision_models) || []
          }
          downloads={capabilities?.downloads?.[action]}
          onDownloaded={afterToolDownload}
        />
      )}

      {action === "detect" && (
        <>
          <ToolSelect
            label={t("What to find")}
            value={detectClass}
            onChange={setDetectClass}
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
            value={detectMaxCount}
            onChange={setDetectMaxCount}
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
                <ToolToggle key={by} pressed={segmentBy === by} onClick={() => setSegmentBy(by)}>
                  {t(label)}
                </ToolToggle>
              ))}
            </div>
            {segmentBy === "points" && (
              <p className="rf-hint tabular-nums">
                {t("Points placed")}: +{segmentPoints.filter((p) => p.positive).length} / −
                {segmentPoints.filter((p) => !p.positive).length}
              </p>
            )}
          </div>
          {segmentBy === "text" && (
            <ToolField
              label={t("What to find")}
              hint={t("Separate with commas. person finds all of them, person:2 at most two.")}
              stacked
            >
              <input
                type="text"
                value={segmentText}
                onChange={(e) => setSegmentText(e.target.value)}
                placeholder={t("person:2, dog")}
                className="rf-input h-8 w-full px-2 text-xs"
              />
            </ToolField>
          )}
          {segmentBy !== "points" && (
            <ToolCheck
              label={t("One image per object")}
              checked={segmentIndividual}
              onChange={setSegmentIndividual}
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
                  pressed={segmentOutput === mode}
                  onClick={() => setSegmentOutput(mode)}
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
            value={segmentRefine}
            onChange={setSegmentRefine}
          />
        </>
      )}

      {/* What you point at or box is taken as it is: only words are searched for. */}
      {(action === "detect" || segmentBy === "text") && (
        <ToolSlider
          label={t("Threshold")}
          hint={t("Lower finds more, higher only what it is sure of.")}
          min={0.05}
          max={0.95}
          step={0.05}
          value={visionThreshold}
          onChange={setVisionThreshold}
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
  wevisoneQuery,
  setWevisoneQuery,
  wevisoneOutput,
  setWevisoneOutput,
  wevisoneMaxLength,
  setWevisoneMaxLength,
}: {
  action: "wevisone-detect" | "wevisone-matte";
  capabilities: EditorCapabilities | null;
  wevisoneModel: string;
  setWevisoneModel: (v: string) => void;
  afterToolDownload: (filename: string) => void;
  wevisoneQuery: string;
  setWevisoneQuery: (v: string) => void;
  wevisoneOutput: "cutout" | "mask" | "overlay";
  setWevisoneOutput: (v: "cutout" | "mask" | "overlay") => void;
  wevisoneMaxLength: number;
  setWevisoneMaxLength: (v: number) => void;
}) {
  const { t } = useI18n();

  return (
    <>
      {(capabilities?.wevisone_models?.length ?? 0) > 0 ||
      (capabilities?.downloads?.wevisone?.length ?? 0) > 0 ? (
        <ToolModelSelect
          label={t("WeVisOne model")}
          value={wevisoneModel}
          onChange={(val) => setWevisoneModel(val)}
          installed={capabilities?.wevisone_models || []}
          downloads={capabilities?.downloads?.wevisone}
          onDownloaded={afterToolDownload}
        />
      ) : (
        <p className="rf-hint">
          {t("No WeVisOne-VL 2B or 4B encoder installed in models/clip.")}
        </p>
      )}
      <ToolField
        label={action === "wevisone-detect" ? t("Object labels") : t("Subject description")}
        stacked
      >
        <textarea
          rows={3}
          value={wevisoneQuery}
          onChange={(e) => setWevisoneQuery(e.target.value)}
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
          value={wevisoneOutput}
          onChange={(val) => setWevisoneOutput(val as "cutout" | "mask" | "overlay")}
          searchable={false}
          options={[
            { value: "cutout", label: t("Cutout") },
            { value: "mask", label: t("Grayscale matte") },
            { value: "overlay", label: t("Overlay") },
          ]}
        />
      )}
      <ToolNumber
        label={t("Max answer length")}
        min={1}
        max={32768}
        step={64}
        value={wevisoneMaxLength}
        onChange={setWevisoneMaxLength}
      />
    </>
  );
}
