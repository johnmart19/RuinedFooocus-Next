import React from "react";
import { ArrowUp, FolderOpen, Plus, X } from "lucide-react";
import { pickFolder } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

/** One folder setting. Model types take several folders: all are searched, and new files go
 * into the first. */
export const FolderRows: React.FC<{
  name: string;
  label: string;
  /** The resolved folders, as the server shows them. */
  shown: string;
  saved: unknown;
  onSave: (value: string | string[]) => Promise<void>;
}> = ({ name, label, shown, saved, onSave }) => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const several = Array.isArray(saved);
  const folders = several ? saved.map(String) : [shown];
  const resolved = several ? shown.split(",").map((part) => part.trim()) : [shown];

  const save = async (value: string | string[]) => {
    try {
      await onSave(value);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };
  const choose = async (index: number) => {
    const chosen = await pickFolder((resolved[index] || resolved[0]).split(" + ")[0]);
    if (!chosen) return;
    if (!several) return save(chosen);
    if (folders.includes(chosen)) return;
    await save(
      index < folders.length
        ? folders.map((folder, i) => (i === index ? chosen : folder))
        : [...folders, chosen],
    );
  };
  const button = "rf-btn-secondary p-1.5 cursor-pointer disabled:opacity-40";

  return (
    <div className="flex items-start gap-2">
      <span className="w-44 truncate pt-1.5 text-[var(--rf-text-muted)]" title={name}>
        {label}
      </span>
      <div className="flex-1 min-w-0 space-y-1">
        {folders.map((folder, index) => (
          <div key={`${index}:${folder}`} className="flex items-center gap-1.5">
            <input
              type="text"
              value={resolved[index] || folder}
              readOnly
              aria-label={label}
              className="rf-input px-2.5 py-1.5 flex-1 min-w-0 text-[0.6875rem]"
            />
            <button
              type="button"
              className={button}
              title={t("Choose another folder")}
              onClick={() => void choose(index)}
            >
              <FolderOpen className="w-3.5 h-3.5" />
            </button>
            {several && folders.length > 1 && (
              <>
                <button
                  type="button"
                  className={button}
                  disabled={index === 0}
                  title={t("Move up: new files go into the first folder")}
                  onClick={() => {
                    const next = [...folders];
                    [next[index - 1], next[index]] = [next[index], next[index - 1]];
                    void save(next);
                  }}
                >
                  <ArrowUp className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  className={button}
                  title={t("Stop using this folder. Its files stay.")}
                  onClick={() => void save(folders.filter((_, i) => i !== index))}
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </>
            )}
            {several && index === folders.length - 1 && (
              <button
                type="button"
                className={button}
                title={t("Add another folder")}
                onClick={() => void choose(folders.length)}
              >
                <Plus className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        ))}
      </div>
    </div>
  );
};
