import React, { useState } from "react";
import { useFileDrop } from "@/hooks/useFileDrop";
import { Box, FolderOpen, ImagePlus, Music, Sparkles, Upload, Video, X } from "lucide-react";
import { mediaUrl, uploadMedia } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";
import { GalleryPickerDialog } from "@/components/ui/GalleryPicker";
import { latestGalleryItem } from "@/lib/handoff";

interface DropMediaValue {
  path: string;
  url: string;
  filename?: string;
}

export const MediaDropZone: React.FC<{
  kind: "image" | "video" | "audio" | "3d";
  label: string;
  value: DropMediaValue | null;
  accept: string;
  required?: boolean;
  onChange: (value: DropMediaValue | null) => void;
  onChooseFromGallery?: () => void;
  /** Offer "Latest" (the newest Gallery file of this kind) and a Gallery picker. */
  pickFromGallery?: boolean;
  /** The draft field it fills (for "go to the missing input"). */
  field?: string;
  /** A line under the label: whether it is optional, or used only with another input. */
  hint?: string | null;
}> = ({
  kind,
  label,
  value,
  accept,
  required = false,
  onChange,
  onChooseFromGallery,
  pickFromGallery = false,
  field,
  hint,
}) => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [uploading, setUploading] = useState(false);
  const [pickerOpen, setPickerOpen] = useState(false);
  const fromGallery = (item: { path: string; image_url: string; filename: string }) =>
    onChange({ path: item.path, url: item.image_url || item.path, filename: item.filename });
  const pickLatest = async () => {
    const item = await latestGalleryItem(kind);
    if (item) fromGallery(item);
    else pushToast("info", t("No matching files found in Gallery."));
  };
  const chooseFromGallery =
    onChooseFromGallery ?? (pickFromGallery ? () => setPickerOpen(true) : undefined);

  const handleFile = async (file: File | undefined) => {
    if (!file) return;
    setUploading(true);
    try {
      const up = await uploadMedia(file);
      onChange({
        path: up.path,
        url: mediaUrl(up.url),
        filename: up.filename,
      });
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Upload failed"));
    } finally {
      setUploading(false);
    }
  };

  const Icon =
    kind === "video" ? Video : kind === "audio" ? Music : kind === "3d" ? Box : ImagePlus;
  // The whole field takes a drop, empty or filled (a drop replaces the file).
  const { dragging, handlers } = useFileDrop({
    accept,
    disabled: uploading,
    onFile: (file) => void handleFile(file),
    onRefuse: (file) =>
      pushToast(
        "error",
        t("{name} cannot be used here: {label} takes {accept}.", {
          name: file.name,
          label,
          accept,
        }),
      ),
  });

  return (
    <div
      {...handlers}
      data-rf-field={field}
      className={`space-y-1.5 rounded-lg transition-shadow ${
        dragging && value
          ? "ring-2 ring-[var(--rf-accent)] ring-offset-2 ring-offset-[var(--rf-bg-panel)]"
          : ""
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="rf-label">
          {label}
          {required && !value && (
            <span className="rf-badge ml-1.5" data-tone="accent">
              {t("Required")}
            </span>
          )}
        </span>
        <div className="flex items-center gap-1.5">
          {pickFromGallery && (
            <button
              type="button"
              onClick={() => void pickLatest()}
              title={
                kind === "image"
                  ? t("Use the newest picture in the Gallery")
                  : t("Use the newest matching file in the Gallery")
              }
              className="text-xs text-[var(--rf-accent-text)] hover:underline flex min-h-6 items-center gap-1 cursor-pointer"
            >
              <Sparkles className="w-3 h-3" />
              {t("Latest")}
            </button>
          )}
          {chooseFromGallery && (
            <button
              type="button"
              onClick={chooseFromGallery}
              className="text-xs text-[var(--rf-accent-text)] hover:underline flex min-h-6 items-center gap-1 cursor-pointer"
            >
              <FolderOpen className="w-3 h-3" />
              {t("Gallery")}
            </button>
          )}
          {value && (
            <button
              type="button"
              onClick={() => onChange(null)}
              title={t("Clear")}
              className="text-xs text-[var(--rf-text-muted)] hover:text-[var(--rf-danger)] flex min-h-6 items-center gap-0.5 cursor-pointer"
            >
              <X className="w-3 h-3" />
              {t("Clear")}
            </button>
          )}
        </div>
      </div>

      {hint && !value && (
        <p className="text-xs leading-snug text-[var(--rf-text-dim)] -mt-0.5">{hint}</p>
      )}

      {value ? (
        <div className="rounded-lg border border-[var(--rf-border)] bg-[var(--rf-bg-input)] p-2 space-y-2">
          {kind === "image" && (
            <img
              src={mediaUrl(value.url)}
              alt={label}
              className="w-full max-h-32 object-contain rounded bg-[var(--rf-bg)]"
            />
          )}
          {kind === "video" && (
            <video
              src={mediaUrl(value.url)}
              controls
              className="w-full max-h-32 rounded bg-black"
            />
          )}
          {kind === "audio" && <audio src={mediaUrl(value.url)} controls className="w-full h-8" />}
          {kind === "3d" && (
            <div className="flex items-center gap-2 text-xs text-[var(--rf-text)] py-1">
              <Box className="w-4 h-4 text-[var(--rf-accent-text)] shrink-0" />
              <span className="truncate">{value.filename || value.path.split(/[\\/]/).pop()}</span>
            </div>
          )}
          <div className="flex items-center justify-between text-xs text-[var(--rf-text-dim)] gap-2">
            <span className="truncate">{value.filename || value.path.split(/[\\/]/).pop()}</span>
            <label className="relative rounded text-[var(--rf-accent-text)] hover:underline cursor-pointer shrink-0 focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[var(--rf-accent)]">
              {t("Replace")}
              <input
                type="file"
                accept={accept}
                className="sr-only"
                onChange={(e) => {
                  void handleFile(e.target.files?.[0]);
                  e.target.value = "";
                }}
              />
            </label>
          </div>
        </div>
      ) : (
        <label
          className={`relative flex flex-col items-center justify-center gap-1 rounded-lg border border-dashed focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[var(--rf-accent)] px-3 py-4 text-center text-xs cursor-pointer transition-colors ${
            dragging
              ? "border-[var(--rf-accent)] bg-[var(--rf-accent-soft)] text-[var(--rf-text)]"
              : "border-[var(--rf-edge)] bg-[var(--rf-bg-input)]/60 text-[var(--rf-text-muted)] hover:border-[var(--rf-accent)]"
          }`}
        >
          {uploading ? (
            <Upload className="w-4 h-4 animate-bounce text-[var(--rf-accent-text)]" />
          ) : (
            <Icon className="w-4 h-4 text-[var(--rf-text-dim)]" />
          )}
          <span>{uploading ? t("Uploading...") : t("Drop file here or click to upload")}</span>
          <input
            type="file"
            accept={accept}
            className="sr-only"
            onChange={(e) => {
              void handleFile(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
        </label>
      )}
      {pickerOpen && (
        <GalleryPickerDialog
          kind={kind}
          onClose={() => setPickerOpen(false)}
          onPick={(item) => {
            fromGallery(item);
            setPickerOpen(false);
          }}
        />
      )}
    </div>
  );
};
