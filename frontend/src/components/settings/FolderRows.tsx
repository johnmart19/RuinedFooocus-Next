import React from "react";
import { ArrowUp, FolderOpen, Plus, X } from "lucide-react";
import { pickFolder } from "@/api/client";
import { IconButton } from "@/components/ui/IconButton";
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

  return (
    <div
      data-rf-field={name}
      className="grid gap-x-4 gap-y-1 py-2 sm:grid-cols-[11rem_minmax(0,1fr)]"
    >
      <span className="rf-label pt-1.5 !text-[var(--rf-text)]" title={name}>
        {label}
      </span>
      <div className="min-w-0 space-y-1">
        {folders.map((folder, index) => (
          <div key={`${index}:${folder}`} className="flex items-start gap-1">
            {/* One setting can stand for a folder per kind of media: one line each. */}
            <div className="min-w-0 flex-1 select-text py-1.5 text-xs leading-5 text-[var(--rf-text-muted)] [overflow-wrap:anywhere]">
              {(resolved[index] || folder).split(" + ").map((path) => (
                <div key={path}>{path}</div>
              ))}
            </div>
            <IconButton
              icon={FolderOpen}
              label={t("Choose another folder")}
              onClick={() => void choose(index)}
            />
            {several && folders.length > 1 && (
              <>
                <IconButton
                  icon={ArrowUp}
                  label={t("Move up: new files go into the first folder")}
                  disabled={index === 0}
                  onClick={() => {
                    const next = [...folders];
                    [next[index - 1], next[index]] = [next[index], next[index - 1]];
                    void save(next);
                  }}
                />
                <IconButton
                  icon={X}
                  label={t("Stop using this folder. Its files stay.")}
                  onClick={() => void save(folders.filter((_, i) => i !== index))}
                />
              </>
            )}
            {several && index === folders.length - 1 ? (
              <IconButton
                icon={Plus}
                label={t("Add another folder")}
                onClick={() => void choose(folders.length)}
              />
            ) : (
              <span className="w-8 shrink-0" aria-hidden />
            )}
          </div>
        ))}
      </div>
    </div>
  );
};
