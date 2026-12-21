import { useEffect, useEffectEvent, useState } from "react";
import { ArrowLeft, Brain, Plus, X } from "lucide-react";
import { apiFetch } from "@/api/client";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

interface Memory {
  id: string;
  text: string;
  details?: string;
  category: string;
  source?: string;
  created?: string;
  modified?: number;
  path?: string;
}

const CATEGORY_LABELS: Record<string, string> = {
  user: "About you",
  preference: "Preferences",
  project: "Projects",
  reference: "References",
};

/** Chat's memory: the notes an assistant keeps across chats (the same markdown files
 * the model reads and changes with its memory tool), and the switch to use them. */
export function MemoryPanel({
  enabled,
  onEnabled,
  refreshTick,
  assistant,
}: {
  enabled: boolean;
  onEnabled: (value: boolean) => void;
  /** Changes when a turn or a compaction may have changed notes. */
  refreshTick: number;
  /** Each assistant keeps its own notes. */
  assistant: string;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [open, setOpen] = useState(false);
  const [memories, setMemories] = useState<Memory[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
  const [always, setAlways] = useState<string[]>([]);
  const [folder, setFolder] = useState("");
  const [selected, setSelected] = useState<string | null>(null);
  // The note being written: an existing one's id, "new", or none.
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState({ text: "", details: "", category: "user" });
  const scope = `assistant=${encodeURIComponent(assistant)}`;

  const load = async () => {
    try {
      const res = await apiFetch<{
        memories: Memory[];
        folder: string;
        categories: string[];
        always: string[];
      }>(`/api/v1/chat/memories?${scope}`);
      setMemories(res.memories || []);
      setFolder(res.folder || "");
      setCategories(res.categories || []);
      setAlways(res.always || []);
    } catch {
      // Keep what is shown.
    }
  };
  const reload = useEffectEvent(() => void load());
  useEffect(() => {
    // oxlint-disable-next-line react/set-state-in-effect -- load sets state after its await
    if (open) reload();
  }, [open, refreshTick, assistant]);
  useEffect(() => {
    if (!open) return;
    const close = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    document.addEventListener("keydown", close);
    return () => document.removeEventListener("keydown", close);
  }, [open]);

  const failed = (error: unknown) =>
    pushToast("error", error instanceof Error ? error.message : t("Failed"));
  const save = async () => {
    try {
      if (editing === "new") {
        const row = await apiFetch<Memory>("/api/v1/chat/memories", {
          method: "POST",
          body: JSON.stringify({ ...draft, assistant }),
        });
        setSelected(row.id);
      } else if (editing) {
        await apiFetch(`/api/v1/chat/memories/${editing}`, {
          method: "PUT",
          body: JSON.stringify({ ...draft, assistant }),
        });
      }
      setEditing(null);
      await load();
    } catch (error) {
      failed(error);
    }
  };
  const remove = async (id: string) => {
    try {
      await apiFetch(`/api/v1/chat/memories/${id}?${scope}`, { method: "DELETE" });
      setSelected(null);
      await load();
    } catch (error) {
      failed(error);
    }
  };
  const clearAll = async () => {
    if (!window.confirm(t("Delete all {count} memories?", { count: memories.length }))) return;
    try {
      await apiFetch(`/api/v1/chat/memories?${scope}`, { method: "DELETE" });
      setSelected(null);
      await load();
    } catch (error) {
      failed(error);
    }
  };

  const note = memories.find((row) => row.id === selected) || null;
  const showingNote = Boolean(note || editing);
  const savedAt = (row: Memory) =>
    row.modified ? new Date(row.modified * 1000).toLocaleString() : row.created || "";
  const loading = (category: string) =>
    always.includes(category) ? t("always loaded") : t("when needed");

  return (
    <>
      <button
        type="button"
        onClick={() => setOpen(true)}
        title={t("Memory: what Chat remembers about you across chats")}
        className={`px-2.5 py-1.5 rounded flex items-center gap-1 cursor-pointer ${
          enabled
            ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] border border-[var(--rf-accent)]/30"
            : "rf-btn-secondary"
        }`}
      >
        <Brain className="w-3.5 h-3.5" />
        <span>{t("Memory")}</span>
      </button>
      {open && (
        <div
          className="fixed inset-0 z-50 bg-black/50 flex items-center justify-center p-4"
          onPointerDown={(event) => {
            if (event.target === event.currentTarget) setOpen(false);
          }}
        >
          <div
            role="dialog"
            aria-modal="true"
            aria-label={t("Memory")}
            className="rf-panel rounded-xl w-full max-w-4xl h-[min(40rem,90vh)] flex flex-col text-xs shadow-xl"
          >
            <div className="flex items-start justify-between gap-3 p-4 border-b border-[var(--rf-border)]">
              <div className="space-y-1 min-w-0">
                <h2 className="text-base font-semibold">{t("Memory")}</h2>
                <p className="text-[var(--rf-text-muted)]">
                  {t(
                    "Notes this assistant keeps across chats. You and the model read and change the same notes.",
                  )}
                </p>
                {folder && (
                  <p className="text-[0.625rem] text-[var(--rf-text-dim)] break-all">
                    {t("Notes are markdown files you can also edit: {folder}", { folder })}
                  </p>
                )}
              </div>
              <button
                type="button"
                aria-label={t("Close")}
                onClick={() => setOpen(false)}
                className="p-1 text-[var(--rf-text-dim)] hover:text-[var(--rf-text)] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="flex-1 min-h-0 grid grid-cols-1 md:grid-cols-[16rem_1fr]">
              {/* On a phone one view at a time: the list, or the open note. */}
              <div
                className={`min-h-0 flex-col md:flex md:border-r border-[var(--rf-border)] ${
                  showingNote ? "hidden" : "flex"
                }`}
              >
                <div className="p-2">
                  <button
                    type="button"
                    onClick={() => {
                      setEditing("new");
                      setSelected(null);
                      setDraft({ text: "", details: "", category: "user" });
                    }}
                    className="rf-btn-secondary w-full px-2 py-1.5 flex items-center justify-center gap-1 cursor-pointer"
                  >
                    <Plus className="w-3.5 h-3.5" />
                    {t("New note")}
                  </button>
                </div>
                <div className="flex-1 overflow-y-auto px-2 pb-2 space-y-3">
                  {memories.length === 0 && (
                    <p className="px-1 text-[var(--rf-text-muted)]">{t("No memories yet.")}</p>
                  )}
                  {categories.map((category) => {
                    const rows = memories.filter((row) => row.category === category);
                    if (!rows.length) return null;
                    return (
                      <div key={category} className="space-y-0.5">
                        <div className="px-1 flex items-baseline justify-between text-[0.625rem] uppercase tracking-wide text-[var(--rf-text-dim)]">
                          <span>{t(CATEGORY_LABELS[category] || category)}</span>
                          <span className="normal-case tracking-normal">{loading(category)}</span>
                        </div>
                        {[...rows].reverse().map((row) => (
                          <button
                            key={row.id}
                            type="button"
                            onClick={() => {
                              setSelected(row.id);
                              setEditing(null);
                            }}
                            className={`w-full text-left px-2 py-1.5 rounded truncate cursor-pointer ${
                              selected === row.id
                                ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)]"
                                : "hover:bg-[var(--rf-bg-input)]"
                            }`}
                            title={row.text}
                          >
                            {row.text}
                          </button>
                        ))}
                      </div>
                    );
                  })}
                </div>
                <div className="p-3 border-t border-[var(--rf-border)] space-y-2">
                  <label className="flex items-center justify-between gap-2">
                    <span>{t("Use memories in chats")}</span>
                    <input
                      type="checkbox"
                      checked={enabled}
                      onChange={(event) => onEnabled(event.target.checked)}
                    />
                  </label>
                  {memories.length > 0 && (
                    <button
                      type="button"
                      onClick={() => void clearAll()}
                      className="text-[var(--rf-danger)] hover:underline cursor-pointer"
                    >
                      {t("Delete all memories")}
                    </button>
                  )}
                </div>
              </div>
              <div
                className={`min-h-0 overflow-y-auto p-4 space-y-3 md:block ${
                  showingNote ? "block" : "hidden"
                }`}
              >
                <button
                  type="button"
                  onClick={() => {
                    setSelected(null);
                    setEditing(null);
                  }}
                  className="md:hidden flex items-center gap-1 text-[var(--rf-text-muted)] cursor-pointer"
                >
                  <ArrowLeft className="w-3.5 h-3.5" />
                  {t("All notes")}
                </button>
                {editing ? (
                  <div className="space-y-2">
                    <input
                      value={draft.text}
                      autoFocus
                      onChange={(event) => setDraft({ ...draft, text: event.target.value })}
                      placeholder={t("One sentence: what to remember")}
                      className="rf-input w-full px-2 py-1.5 text-sm"
                      maxLength={200}
                    />
                    <RfSelect
                      size="sm"
                      value={draft.category}
                      onChange={(value) => setDraft({ ...draft, category: value })}
                      options={categories.map((category) => ({
                        value: category,
                        label: `${t(CATEGORY_LABELS[category] || category)} (${loading(category)})`,
                      }))}
                    />
                    <textarea
                      value={draft.details}
                      onChange={(event) => setDraft({ ...draft, details: event.target.value })}
                      placeholder={t("Details (optional, read only when needed)")}
                      className="rf-input w-full px-2 py-1.5 min-h-48 font-mono"
                      maxLength={4000}
                    />
                    <div className="flex gap-2">
                      <button
                        type="button"
                        disabled={!draft.text.trim()}
                        onClick={() => void save()}
                        className="rf-btn-primary px-3 py-1.5 disabled:opacity-50 cursor-pointer"
                      >
                        {t("Save")}
                      </button>
                      <button
                        type="button"
                        onClick={() => setEditing(null)}
                        className="rf-btn-secondary px-3 py-1.5 cursor-pointer"
                      >
                        {t("Cancel")}
                      </button>
                    </div>
                  </div>
                ) : note ? (
                  <>
                    <h3 className="text-sm font-semibold break-words">{note.text}</h3>
                    <div className="text-[0.625rem] text-[var(--rf-text-dim)] space-y-0.5">
                      <div>
                        {t(CATEGORY_LABELS[note.category] || note.category)} ·{" "}
                        {loading(note.category)}
                        {note.source ? ` · ${t("saved by {who}", { who: note.source })}` : ""}
                      </div>
                      {note.path && (
                        <div className="font-mono [overflow-wrap:anywhere]">{note.path}</div>
                      )}
                      <div>{t("Saved {when}", { when: savedAt(note) })}</div>
                    </div>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() => {
                          setEditing(note.id);
                          setDraft({
                            text: note.text,
                            details: note.details || "",
                            category: note.category,
                          });
                        }}
                        className="rf-btn-secondary px-3 py-1.5 cursor-pointer"
                      >
                        {t("Edit")}
                      </button>
                      <button
                        type="button"
                        onClick={() => void remove(note.id)}
                        className="rf-btn-secondary px-3 py-1.5 text-[var(--rf-danger)] cursor-pointer"
                      >
                        {t("Delete")}
                      </button>
                    </div>
                    {note.details ? (
                      <div className="rounded-lg bg-[var(--rf-bg-input)] p-3 whitespace-pre-wrap leading-relaxed [overflow-wrap:anywhere]">
                        {note.details}
                      </div>
                    ) : (
                      <p className="text-[var(--rf-text-muted)]">{t("No details.")}</p>
                    )}
                  </>
                ) : (
                  <p className="text-[var(--rf-text-muted)]">
                    {t(
                      "Pick a note to read or change it. About you and Preferences are in every chat; Projects and References are read when a chat needs them.",
                    )}
                  </p>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
