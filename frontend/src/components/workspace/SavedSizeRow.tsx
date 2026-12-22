import React, { useState } from "react";
import { Bookmark, Trash2 } from "lucide-react";
import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

interface SizeLists {
  selection?: string;
  resolutions: string[];
  saved_sizes: string[];
}

/** Keeps the current custom size under a name for this model family, or removes the
 * saved size that is selected. */
export const SavedSizeRow: React.FC<{
  family?: string;
  checkpoint: string;
  selection: string;
  width: number;
  height: number;
  saved: string[];
  onLists: (lists: { resolutions: string[]; saved_sizes: string[] }, selection: string) => void;
}> = ({ family, checkpoint, selection, width, height, saved, onLists }) => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [name, setName] = useState("");
  const isSaved = saved.includes(selection);
  if (!family || (!isSaved && selection !== "Custom...")) return null;

  const send = async (path: string, values: Record<string, unknown>) => {
    try {
      const { selection: added, ...lists } = await apiFetch<SizeLists>(
        `/api/v1/generation/${path}`,
        { method: "POST", body: JSON.stringify({ family, checkpoint, ...values }) },
      );
      setName("");
      onLists(lists, added ?? "Custom...");
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Save failed."));
    }
  };

  if (isSaved)
    return (
      <button
        type="button"
        onClick={() => void send("sizes/remove", { selection })}
        className="flex items-center gap-1 text-[0.6875rem] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] cursor-pointer"
      >
        <Trash2 className="w-3 h-3" />
        {t("Remove saved custom size")}
      </button>
    );
  return (
    <form
      className="flex items-center gap-2"
      onSubmit={(event) => {
        event.preventDefault();
        if (name.trim()) void send("sizes", { name, width, height });
      }}
    >
      <input
        type="text"
        maxLength={80}
        value={name}
        onChange={(event) => setName(event.target.value)}
        placeholder={t("Saved size name")}
        aria-label={t("Saved size name")}
        className="rf-input w-full px-2.5 py-1.5 text-xs"
      />
      <button
        type="submit"
        disabled={!name.trim()}
        className="rf-btn-secondary px-2.5 py-1.5 text-xs flex items-center gap-1 shrink-0 cursor-pointer disabled:opacity-50"
      >
        <Bookmark className="w-3.5 h-3.5" />
        {t("Save size")}
      </button>
    </form>
  );
};
