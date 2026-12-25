import { Plus, Upload, X } from "lucide-react";
import { mediaUrl } from "@/api/client";
import type { EditorCapabilities } from "@/api/types";
import { ToolCheck, ToolNumber, ToolSelect, UploadButton } from "@/components/editor/ToolField";
import { MediaDropZone } from "@/components/ui/MediaDropZone";
import { useI18n } from "@/i18n/useI18n";
import { TOOL_CHOICES, namedChoices } from "@/lib/editorTools";

export function ComposePanel({
  capabilities,
  hasWorkflowBackground,
  background,
  setBackground,
  composeMode,
  setComposeMode,
  composeX,
  setComposeX,
  composeY,
  setComposeY,
  composeW,
  setComposeW,
  composeH,
  setComposeH,
  composeMasked,
  setComposeMasked,
}: {
  capabilities: EditorCapabilities | null;
  hasWorkflowBackground: boolean;
  background: { path: string; url: string } | null;
  setBackground: (v: { path: string; url: string } | null) => void;
  composeMode: string;
  setComposeMode: (v: string) => void;
  composeX: number;
  setComposeX: (v: number) => void;
  composeY: number;
  setComposeY: (v: number) => void;
  composeW: number;
  setComposeW: (v: number) => void;
  composeH: number;
  setComposeH: (v: number) => void;
  composeMasked: boolean;
  setComposeMasked: (v: boolean) => void;
}) {
  const { t } = useI18n();

  return (
    <>
      <MediaDropZone
        kind="image"
        label={t("Background image")}
        hint={t("Your picture is laid on top of it.")}
        accept="image/*"
        pickFromGallery
        required={!hasWorkflowBackground}
        value={background}
        onChange={setBackground}
      />
      <ToolSelect
        label={t("Blend mode")}
        value={composeMode}
        onChange={setComposeMode}
        options={namedChoices(
          capabilities?.composition_modes?.filter((id) => id in TOOL_CHOICES.LAYERS),
          TOOL_CHOICES.LAYERS,
          t,
        )}
      />
      <div className="space-y-1">
        <div className="grid grid-cols-2 gap-2">
          {(
            [
              ["From the left (px)", composeX, setComposeX],
              ["From the top (px)", composeY, setComposeY],
              ["Width", composeW, setComposeW],
              ["Height", composeH, setComposeH],
            ] as const
          ).map(([label, value, onValue]) => (
            <ToolNumber
              key={label}
              label={t(label)}
              stacked
              min={0}
              max={16384}
              value={value}
              onChange={onValue}
            />
          ))}
        </div>
        <p className="rf-hint">{t("A width or height of 0 is set automatically.")}</p>
      </div>
      <ToolCheck
        label={t("Only where I paint")}
        checked={composeMasked}
        onChange={setComposeMasked}
      />
    </>
  );
}

export function ImageGridPanel({
  gridImages,
  setGridImages,
  onPickFromGallery,
  addToGrid,
  gridColumns,
  setGridColumns,
  gridPadding,
  setGridPadding,
  gridCellWidth,
  setGridCellWidth,
  gridCellHeight,
  setGridCellHeight,
  quiet,
}: {
  gridImages: Array<{ path: string; url: string }>;
  setGridImages: React.Dispatch<React.SetStateAction<Array<{ path: string; url: string }>>>;
  onPickFromGallery: () => void;
  addToGrid: (file: File) => Promise<void>;
  gridColumns: number;
  setGridColumns: (v: number) => void;
  gridPadding: number;
  setGridPadding: (v: number) => void;
  gridCellWidth: number;
  setGridCellWidth: (v: number) => void;
  gridCellHeight: number;
  setGridCellHeight: (v: number) => void;
  quiet: string;
}) {
  const { t } = useI18n();

  return (
    <>
      <div className="space-y-2">
        <div className="flex items-center justify-between gap-2">
          <span className="rf-label">
            {t("Grid tiles")} ({gridImages.length + 1})
          </span>
          <div className="flex gap-1">
            <button type="button" onClick={onPickFromGallery} className={quiet}>
              <Plus className="h-3.5 w-3.5" />
              {t("Gallery")}
            </button>
            <UploadButton
              accept="image/*"
              onFile={(file) => void addToGrid(file)}
              className={quiet}
            >
              <Upload className="h-3.5 w-3.5" />
              {t("Upload")}
            </UploadButton>
          </div>
        </div>
        {gridImages.length > 0 ? (
          <div className="flex flex-wrap gap-1.5">
            {gridImages.map((g, idx) => (
              <div
                key={`${g.path}-${idx}`}
                className="relative h-16 w-16 overflow-hidden rounded-lg border border-[var(--rf-border)]"
              >
                <img src={mediaUrl(g.url)} alt="" className="h-full w-full object-cover" />
                <button
                  type="button"
                  aria-label={`${t("Remove")} ${t("Image")} ${idx + 2}`}
                  title={t("Remove")}
                  onClick={() => setGridImages((prev) => prev.filter((_, i) => i !== idx))}
                  className="absolute right-0 top-0 grid h-6 w-6 cursor-pointer place-items-center rounded-bl-lg bg-black/70 text-white"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        ) : (
          <p className="rf-hint">{t("Your picture comes first. Add the others here.")}</p>
        )}
      </div>
      <div className="grid grid-cols-2 gap-2">
        <ToolNumber
          label={t("Columns")}
          stacked
          min={1}
          max={8}
          value={gridColumns}
          onChange={setGridColumns}
        />
        <ToolNumber
          label={t("Padding")}
          stacked
          min={0}
          max={50}
          value={gridPadding}
          onChange={setGridPadding}
        />
        <ToolNumber
          label={t("Cell width")}
          stacked
          min={64}
          max={2048}
          step={32}
          value={gridCellWidth}
          onChange={setGridCellWidth}
        />
        <ToolNumber
          label={t("Cell height")}
          stacked
          min={64}
          max={2048}
          step={32}
          value={gridCellHeight}
          onChange={setGridCellHeight}
        />
      </div>
    </>
  );
}
