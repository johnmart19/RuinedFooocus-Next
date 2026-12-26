import { Plus, Upload, X } from "lucide-react";
import { mediaUrl } from "@/api/client";
import type { EditorCapabilities } from "@/api/types";
import { ToolCheck, ToolNumber, ToolSelect, UploadButton } from "@/components/editor/ToolField";
import { MediaDropZone } from "@/components/ui/MediaDropZone";
import { useI18n } from "@/i18n/useI18n";
import type { ComposeSettings, GridSettings } from "@/lib/editorSettings";
import { TOOL_CHOICES, namedChoices } from "@/lib/editorTools";

export function ComposePanel({
  capabilities,
  hasWorkflowBackground,
  s,
  set,
}: {
  capabilities: EditorCapabilities | null;
  hasWorkflowBackground: boolean;
  s: ComposeSettings;
  set: (patch: Partial<ComposeSettings>) => void;
}) {
  const { t } = useI18n();

  return (
    <>
      <MediaDropZone
        kind="image"
        label={t("Background image")}
        accept="image/*"
        pickFromGallery
        required={!hasWorkflowBackground}
        value={s.background}
        onChange={(background) => set({ background })}
      />
      <ToolSelect
        label={t("Blend mode")}
        value={s.mode}
        onChange={(mode) => set({ mode })}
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
              ["From the left (px)", "x"],
              ["From the top (px)", "y"],
              ["Width", "width"],
              ["Height", "height"],
            ] as const
          ).map(([label, field]) => (
            <ToolNumber
              key={label}
              label={t(label)}
              stacked
              min={0}
              max={16384}
              value={s[field]}
              onChange={(value) => set({ [field]: value })}
            />
          ))}
        </div>
        <p className="rf-hint">{t("A width or height of 0 is set automatically.")}</p>
      </div>
      <ToolCheck
        label={t("Only where I paint")}
        checked={s.masked}
        onChange={(masked) => set({ masked })}
      />
    </>
  );
}

export function ImageGridPanel({
  s,
  set,
  onPickFromGallery,
  addToGrid,
  quiet,
}: {
  s: GridSettings;
  set: (patch: Partial<GridSettings>) => void;
  onPickFromGallery: () => void;
  addToGrid: (file: File) => Promise<void>;
  quiet: string;
}) {
  const { t } = useI18n();

  return (
    <>
      <div className="space-y-2">
        <div className="flex items-center justify-between gap-2">
          <span className="rf-label">
            {t("Grid tiles")} ({s.images.length + 1})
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
        {s.images.length > 0 ? (
          <div className="flex flex-wrap gap-1.5">
            {s.images.map((g, idx) => (
              <div
                key={`${g.path}-${idx}`}
                className="relative h-16 w-16 overflow-hidden rounded-lg border border-[var(--rf-border)]"
              >
                <img src={mediaUrl(g.url)} alt="" className="h-full w-full object-cover" />
                <button
                  type="button"
                  aria-label={`${t("Remove")} ${t("Image")} ${idx + 2}`}
                  title={t("Remove")}
                  onClick={() => set({ images: s.images.filter((_, i) => i !== idx) })}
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
          value={s.columns}
          onChange={(columns) => set({ columns })}
        />
        <ToolNumber
          label={t("Padding")}
          stacked
          min={0}
          max={50}
          value={s.padding}
          onChange={(padding) => set({ padding })}
        />
        <ToolNumber
          label={t("Cell width")}
          stacked
          min={64}
          max={2048}
          step={32}
          value={s.cellWidth}
          onChange={(cellWidth) => set({ cellWidth })}
        />
        <ToolNumber
          label={t("Cell height")}
          stacked
          min={64}
          max={2048}
          step={32}
          value={s.cellHeight}
          onChange={(cellHeight) => set({ cellHeight })}
        />
      </div>
    </>
  );
}
