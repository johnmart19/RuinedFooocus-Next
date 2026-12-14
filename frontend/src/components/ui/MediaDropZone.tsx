import React, { useState } from "react";
import { useFileDrop } from "@/hooks/useFileDrop";
import { Box, FolderOpen, ImagePlus, Music, Upload, Video, X } from "lucide-react";
import { mediaUrl, uploadMedia } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

export interface DropMediaValue {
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
  field,
  hint,
}) => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [uploading, setUploading] = useState(false);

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
        <span className="text-[0.6875rem] text-[var(--rf-text-muted)]">
          {label}
          {required && !value && (
            <span className="ml-1.5 px-1.5 py-0.5 rounded bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] text-[0.625rem] font-medium">
              {t("Required")}
            </span>
          )}
        </span>
        <div className="flex items-center gap-1.5">
          {onChooseFromGallery && (
            <button
              type="button"
              onClick={onChooseFromGallery}
              className="text-[0.6875rem] text-[var(--rf-accent)] hover:underline flex items-center gap-1 cursor-pointer"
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
              className="text-[0.6875rem] text-[var(--rf-text-muted)] hover:text-[var(--rf-danger)] flex items-center gap-0.5 cursor-pointer"
            >
              <X className="w-3 h-3" />
              {t("Clear")}
            </button>
          )}
        </div>
      </div>

      {hint && !value && (
        <p className="text-[0.6875rem] leading-snug text-[var(--rf-text-dim)] -mt-0.5">{hint}</p>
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
              <Box className="w-4 h-4 text-[var(--rf-accent)] shrink-0" />
              <span className="truncate">{value.filename || value.path.split(/[\\/]/).pop()}</span>
            </div>
          )}
          <div className="flex items-center justify-between text-[0.6875rem] text-[var(--rf-text-dim)] gap-2">
            <span className="truncate">{value.filename || value.path.split(/[\\/]/).pop()}</span>
            <label className="text-[var(--rf-accent)] hover:underline cursor-pointer shrink-0">
              {t("Replace")}
              <input
                type="file"
                accept={accept}
                className="hidden"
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
          className={`flex flex-col items-center justify-center gap-1 rounded-lg border border-dashed px-3 py-3 text-center text-xs cursor-pointer transition-colors ${
            dragging
              ? "border-[var(--rf-accent)] bg-[var(--rf-accent-soft)] text-[var(--rf-text)]"
              : "border-[var(--rf-border)] bg-[var(--rf-bg-input)]/60 text-[var(--rf-text-muted)] hover:border-[var(--rf-accent)]"
          }`}
        >
          {uploading ? (
            <Upload className="w-4 h-4 animate-bounce text-[var(--rf-accent)]" />
          ) : (
            <Icon className="w-4 h-4 text-[var(--rf-text-dim)]" />
          )}
          <span>{uploading ? t("Uploading...") : t("Drop file here or click to upload")}</span>
          <input
            type="file"
            accept={accept}
            className="hidden"
            onChange={(e) => {
              void handleFile(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
        </label>
      )}
    </div>
  );
};
