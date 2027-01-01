import { useEffect, useEffectEvent, useRef, useState } from "react";
import { ArrowLeft, Brain, FileUp, Plus } from "lucide-react";
import { apiFetch } from "@/api/client";
import { RfSelect } from "@/components/RfSelect";
import { ChatDialog } from "@/components/chat/ChatDialog";
import { SwitchRow } from "@/components/chat/ChatPopover";
import { Field } from "@/components/ui/Field";
import { useI18n } from "@/i18n/useI18n";
import { confirmAction } from "@/lib/ask";
import { dateTime } from "@/lib/dateTime";
import { latestOnly } from "@/lib/latest";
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
  const locale = useAppStore((s) => s.locale);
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

  const [requests] = useState(latestOnly);
  const load = async () => {
    const request = requests.start();
    try {
      const res = await apiFetch<{
        memories: Memory[];
        folder: string;
        categories: string[];
        always: string[];
      }>(`/api/v1/chat/memories?${scope}`);
      if (!requests.isCurrent(request)) return; // Another assistant's, or older than the last.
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
  const picker = useRef<HTMLInputElement>(null);
  const importFiles = async (files: File[]) => {
    try {
      const read = await Promise.all(
        files.map(async (file) => ({ name: file.name, text: await file.text() })),
      );
      const res = await apiFetch<{ saved: string[]; refused: Record<string, string> }>(
        "/api/v1/chat/memories/import",
        { method: "POST", body: JSON.stringify({ files: read, assistant }) },
      );
      if (res.saved.length)
        pushToast("info", t("Notes saved: {count}", { count: res.saved.length }));
      // An index only lists the other files: nothing of it is missing.
      const left = Object.keys(res.refused).filter((name) => res.refused[name] !== "index");
      if (left.length)
        pushToast(
          "error",
          t("Not saved (already there, empty or too large): {names}", { names: left.join(", ") }),
        );
      await load();
    } catch (error) {
      failed(error);
    }
  };
  const clearAll = async () => {
    const question = t("Delete all {count} memories?", { count: memories.length });
    if (!(await confirmAction(t("Delete all memories"), question, t("Delete")))) return;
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
    row.modified ? dateTime(new Date(row.modified * 1000), locale) : row.created || "";
  const loading = (category: string) =>
    always.includes(category) ? t("always loaded") : t("when needed");

  const button = "inline-flex h-8 cursor-pointer items-center gap-1.5 px-3 text-[0.8125rem]";

  return (
    <>
      <div className="-mx-2.5">
        <SwitchRow
          label={t("Use memories in chats")}
          hint={t("What Chat remembers about you across chats")}
          checked={enabled}
          onChange={() => onEnabled(!enabled)}
        />
      </div>
      <button
        type="button"
        onClick={() => setOpen(true)}
        className={`rf-btn-secondary w-full justify-center ${button}`}
      >
        <Brain className="h-4 w-4" />
        {t("Open notes")}
      </button>
      {open && (
        <ChatDialog
          title={t("Memory")}
          description={
            <>
              <p>
                {t(
                  "Notes this assistant keeps across chats. You and the model read and change the same notes.",
                )}
              </p>
              {folder && (
                <p className="break-all">
                  {t("Notes are markdown files you can also edit: {folder}", { folder })}
                </p>
              )}
            </>
          }
          onClose={() => setOpen(false)}
          keepOnOutsideClick={Boolean(editing)}
          className="h-[min(40rem,90vh)] max-w-4xl"
        >
          <div className="grid min-h-0 flex-1 grid-cols-1 text-[0.8125rem] md:grid-cols-[17rem_1fr]">
            {/* On a phone one view at a time: the list, or the open note. */}
            <div
              className={`min-h-0 flex-col border-[var(--rf-border)] md:flex md:border-r ${
                showingNote ? "hidden" : "flex"
              }`}
            >
              <div className="space-y-2 p-3">
                <button
                  type="button"
                  onClick={() => {
                    setEditing("new");
                    setSelected(null);
                    setDraft({ text: "", details: "", category: "user" });
                  }}
                  className={`rf-btn-secondary w-full justify-center ${button}`}
                >
                  <Plus className="h-4 w-4" />
                  {t("New note")}
                </button>
                <button
                  type="button"
                  onClick={() => picker.current?.click()}
                  title={t(
                    "Markdown or text files, such as another program's memory. The originals stay unchanged.",
                  )}
                  className={`rf-btn-secondary w-full justify-center ${button}`}
                >
                  <FileUp className="h-4 w-4" />
                  {t("Import files")}
                </button>
                <input
                  ref={picker}
                  type="file"
                  multiple
                  hidden
                  accept=".md,.markdown,.txt"
                  onChange={(event) => {
                    const files = [...(event.target.files ?? [])];
                    event.target.value = "";
                    if (files.length) void importFiles(files);
                  }}
                />
              </div>
              <div className="flex-1 space-y-4 overflow-y-auto px-3 pb-3">
                {memories.length === 0 && (
                  <p className="px-1 text-[var(--rf-text-muted)]">{t("No memories yet.")}</p>
                )}
                {categories.map((category) => {
                  const rows = memories.filter((row) => row.category === category);
                  if (!rows.length) return null;
                  return (
                    <div key={category} className="space-y-0.5">
                      <div className="flex items-baseline justify-between gap-2 px-2 pb-1">
                        <span className="rf-label">{t(CATEGORY_LABELS[category] || category)}</span>
                        <span className="rf-hint">{loading(category)}</span>
                      </div>
                      {[...rows].reverse().map((row) => (
                        <button
                          key={row.id}
                          type="button"
                          aria-current={selected === row.id || undefined}
                          onClick={() => {
                            setSelected(row.id);
                            setEditing(null);
                          }}
                          className={`min-h-8 w-full cursor-pointer truncate rounded-lg px-2 py-1.5 text-left ${
                            selected === row.id
                              ? "bg-[var(--rf-bg-selected)] font-medium"
                              : "hover:bg-[var(--rf-bg-hover)]"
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
              {memories.length > 0 && (
                <div className="border-t border-[var(--rf-border)] p-2">
                  <button
                    type="button"
                    onClick={() => void clearAll()}
                    className="min-h-7 cursor-pointer px-2.5 text-[var(--rf-danger)] hover:underline"
                  >
                    {t("Delete all memories")}
                  </button>
                </div>
              )}
            </div>
            <div
              className={`min-h-0 space-y-4 overflow-y-auto p-5 md:block ${
                showingNote ? "block" : "hidden"
              }`}
            >
              <button
                type="button"
                onClick={() => {
                  setSelected(null);
                  setEditing(null);
                }}
                className="flex min-h-8 cursor-pointer items-center gap-1 text-[var(--rf-text-muted)] md:hidden"
              >
                <ArrowLeft className="h-4 w-4" />
                {t("All notes")}
              </button>
              {editing ? (
                <>
                  <Field label={t("One sentence: what to remember")}>
                    <input
                      value={draft.text}
                      autoFocus
                      aria-label={t("One sentence: what to remember")}
                      onChange={(event) => setDraft({ ...draft, text: event.target.value })}
                      className="rf-input w-full px-3 py-2 text-sm"
                      maxLength={200}
                    />
                  </Field>
                  <Field label={t("Category")}>
                    <RfSelect
                      size="sm"
                      ariaLabel={t("Category")}
                      value={draft.category}
                      onChange={(value) => setDraft({ ...draft, category: value })}
                      options={categories.map((category) => ({
                        value: category,
                        label: `${t(CATEGORY_LABELS[category] || category)} (${loading(category)})`,
                      }))}
                      className="w-full"
                    />
                  </Field>
                  <Field label={t("Details (optional, read only when needed)")}>
                    <textarea
                      value={draft.details}
                      aria-label={t("Details (optional, read only when needed)")}
                      onChange={(event) => setDraft({ ...draft, details: event.target.value })}
                      className="rf-input min-h-40 w-full px-3 py-2 text-sm leading-relaxed"
                      maxLength={100000}
                    />
                  </Field>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      disabled={!draft.text.trim()}
                      onClick={() => void save()}
                      className={`rf-btn-primary ${button}`}
                    >
                      {t("Save")}
                    </button>
                    <button
                      type="button"
                      onClick={() => setEditing(null)}
                      className={`rf-btn-secondary ${button}`}
                    >
                      {t("Cancel")}
                    </button>
                  </div>
                </>
              ) : note ? (
                <>
                  <h3 className="text-base font-semibold break-words">{note.text}</h3>
                  <div className="rf-hint space-y-0.5">
                    <div>
                      {t(CATEGORY_LABELS[note.category] || note.category)} ·{" "}
                      {loading(note.category)}
                      {note.source ? ` · ${t("saved by {who}", { who: note.source })}` : ""}
                    </div>
                    <div>{t("Saved {when}", { when: savedAt(note) })}</div>
                    {note.path && <div className="[overflow-wrap:anywhere]">{note.path}</div>}
                  </div>
                  {note.details ? (
                    <div className="text-sm leading-relaxed whitespace-pre-wrap [overflow-wrap:anywhere]">
                      {note.details}
                    </div>
                  ) : (
                    <p className="text-[var(--rf-text-muted)]">{t("No details.")}</p>
                  )}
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
                      className={`rf-btn-secondary ${button}`}
                    >
                      {t("Edit")}
                    </button>
                    <button
                      type="button"
                      onClick={() => void remove(note.id)}
                      className={`rf-btn-danger ${button}`}
                    >
                      {t("Delete")}
                    </button>
                  </div>
                </>
              ) : (
                <p className="max-w-prose text-[var(--rf-text-muted)]">
                  {t(
                    "Pick a note to read or change it. About you and Preferences are in every chat; Projects and References are read when a chat needs them.",
                  )}
                </p>
              )}
            </div>
          </div>
        </ChatDialog>
      )}
    </>
  );
}
