import { useId, useRef, useState } from "react";
import { FileText, Upload, X } from "lucide-react";
import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

const baseName = (path: string) => path.split(/[\\/]/).pop() || path;

/**
 * A data file a model reads (a speaker embedding, an RVC index, a noise schedule):
 * uploaded to the engine's own data upload, which checks the file's type, then sent
 * as its path. No preview: these are not media. List options take several files.
 */
export function DataFileField({
  label,
  required,
  accept,
  upload,
  multiple,
  value,
  onChange,
}: {
  label: React.ReactNode;
  required?: boolean;
  accept: string;
  upload: string;
  multiple?: boolean;
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const id = useId();
  const paths = Array.isArray(value)
    ? value.map(String)
    : typeof value === "string" && value
      ? [value]
      : [];

  const add = async (files: FileList | null) => {
    if (!files?.length) return;
    setBusy(true);
    const added: string[] = [];
    try {
      for (const file of Array.from(files)) {
        const form = new FormData();
        form.append("file", file);
        const res = await apiFetch<{ path: string }>(upload, { method: "POST", body: form });
        added.push(res.path);
      }
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Upload failed"));
    } finally {
      setBusy(false);
      if (input.current) input.current.value = "";
    }
    if (!added.length) return;
    onChange(multiple ? [...paths, ...added] : added[0]);
  };

  const remove = (path: string) => {
    const rest = paths.filter((item) => item !== path);
    onChange(multiple ? (rest.length ? rest : undefined) : undefined);
  };

  return (
    <div className="space-y-1.5 text-xs">
      <label htmlFor={id} className="block text-[var(--rf-text-muted)] text-[0.6875rem]">
        {label}
        {required && <span className="text-[var(--rf-accent)]"> *</span>}
      </label>
      {paths.map((path) => (
        <div
          key={path}
          className="flex items-center gap-2 rounded-lg bg-[var(--rf-bg-input)] px-2.5 py-1.5"
        >
          <FileText className="w-3.5 h-3.5 shrink-0 text-[var(--rf-text-dim)]" />
          <span className="min-w-0 flex-1 truncate" title={path}>
            {baseName(path)}
          </span>
          <button
            type="button"
            onClick={() => remove(path)}
            aria-label={t("Remove")}
            className="p-0.5 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      ))}
      {(multiple || paths.length === 0) && (
        <button
          type="button"
          disabled={busy}
          onClick={() => input.current?.click()}
          className="rf-btn w-full flex items-center justify-center gap-1.5 py-1.5 px-2.5 cursor-pointer disabled:opacity-60"
        >
          <Upload className="w-3.5 h-3.5" />
          <span>{busy ? t("Uploading...") : t("Choose file ({types})", { types: accept })}</span>
        </button>
      )}
      <input
        id={id}
        ref={input}
        type="file"
        accept={accept}
        multiple={multiple}
        className="hidden"
        onChange={(e) => void add(e.target.files)}
      />
    </div>
  );
}
