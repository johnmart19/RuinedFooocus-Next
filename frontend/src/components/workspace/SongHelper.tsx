import { Loader2, Wand2 } from "lucide-react";
import { useEffect, useState } from "react";
import { apiFetch } from "@/api/client";
import { RfSelect } from "@/components/RfSelect";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { useI18n } from "@/i18n/useI18n";
import { fileTitle } from "@/lib/chatModelNames";
import { useAppStore } from "@/stores/useAppStore";

type Part = "style" | "lyrics";

interface ChatModels {
  models: Array<{ name: string; path: string; category?: string }>;
  selected?: string;
}

/** A chat model on this PC improves a song's description or lyrics. Nothing changes before
 * the click on Use this. */
export function SongHelper({
  checkpoint,
  style,
  lyrics,
  onStyle,
  onLyrics,
}: {
  /** The music model: each one was trained on another kind of text. */
  checkpoint: string;
  style: string;
  lyrics: string;
  onStyle: (text: string) => void;
  onLyrics: (text: string) => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [wish, setWish] = useState("");
  const [busy, setBusy] = useState<Part | null>(null);
  const [found, setFound] = useState<{ part: Part; text: string } | null>(null);

  // Null until the list is there.
  const [models, setModels] = useState<ChatModels["models"] | null>(null);
  // The one last used in Chat, until another is chosen here.
  const [model, setModel] = useState(() => localStorage.getItem("rf.chat.model") ?? "");

  useEffect(() => {
    apiFetch<ChatModels>("/api/v1/chat/models")
      .then((found) => {
        const chat = found.models.filter((one) => one.category !== "vision");
        setModels(chat);
        setModel((now) => {
          const kept = [now, found.selected].map((want) =>
            chat.find((one) => want && (one.name === want || one.path === want)),
          );
          return (kept[0] ?? kept[1] ?? chat[0])?.path ?? "";
        });
      })
      .catch(() => setModels(null)); // The server then takes the one from Settings.
  }, []);

  const improve = async (part: Part) => {
    setBusy(part);
    setFound(null);
    try {
      const { text } = await apiFetch<{ text: string }>("/api/v1/prompting/song", {
        method: "POST",
        body: JSON.stringify({ part, checkpoint, style, lyrics, wish, model }),
      });
      setFound({ part, text });
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Rewrite failed"));
    } finally {
      setBusy(null);
    }
  };

  const before = found?.part === "style" ? style : lyrics;
  const nothing = !style.trim() && !lyrics.trim() && !wish.trim();
  const button = (part: Part, label: string) => (
    <button
      type="button"
      disabled={busy !== null || nothing}
      onClick={() => void improve(part)}
      className="rf-btn-secondary flex min-h-8 cursor-pointer items-center justify-center gap-1.5 px-2 py-1 text-[0.8125rem] disabled:opacity-50"
    >
      {busy === part ? (
        <Loader2 className="h-3.5 w-3.5 animate-spin" />
      ) : (
        <Wand2 className="h-3.5 w-3.5" />
      )}
      {label}
    </button>
  );

  return (
    <CollapsibleSection title={t("Improve with chat model")}>
      {models?.length === 0 ? (
        <p className="rf-hint">
          {t("This needs a local chat model, and none is installed yet.")}{" "}
          <button
            type="button"
            onClick={() => useAppStore.getState().openModels("chat", true)}
            className="cursor-pointer text-[var(--rf-accent-text)] hover:underline"
          >
            {t("Find a model")}
          </button>
        </p>
      ) : (
        <div className="space-y-2">
          <p className="rf-hint">
            {t("Describes how your music should sound in detail, or writes and tidies the lyrics.")}
          </p>
          <textarea
            rows={2}
            value={wish}
            onChange={(event) => setWish(event.target.value)}
            aria-label={t("Your idea or what to change (optional)")}
            placeholder={t("Your idea or what to change (optional)")}
            className="rf-input w-full px-2.5 py-1.5 text-[0.8125rem]"
          />
          {models && models.length > 1 && (
            <>
              <RfSelect
                ariaLabel={t("Chat model")}
                value={model}
                onChange={setModel}
                options={models.map((one) => ({ value: one.path, label: fileTitle(one.name) }))}
              />
              <p className="rf-hint">{t("Larger models write better.")}</p>
            </>
          )}
          <div className="grid grid-cols-2 gap-1.5">
            {button("style", t("Improve the style"))}
            {button("lyrics", t(lyrics.trim() ? "Tidy the lyrics" : "Write lyrics"))}
          </div>
          {nothing && <p className="rf-hint">{t("Describe the music or write an idea first.")}</p>}
          {found && (
            <div
              role="status"
              className="space-y-1.5 rounded-lg border border-[var(--rf-border)] bg-[var(--rf-bg-input)] p-2 text-xs"
            >
              {before.trim() && (
                <details>
                  <summary className="cursor-pointer text-[var(--rf-text-muted)]">
                    {t("Your text")}
                  </summary>
                  <div className="max-h-40 overflow-y-auto pt-1 whitespace-pre-wrap text-[var(--rf-text-muted)]">
                    {before}
                  </div>
                </details>
              )}
              <div className="max-h-64 overflow-y-auto whitespace-pre-wrap">{found.text}</div>
              <div className="flex gap-3">
                <button
                  type="button"
                  onClick={() => {
                    (found.part === "style" ? onStyle : onLyrics)(found.text);
                    setFound(null);
                  }}
                  className="cursor-pointer text-[var(--rf-accent-text)] hover:underline"
                >
                  {t("Use this")}
                </button>
                <button
                  type="button"
                  onClick={() => setFound(null)}
                  className="cursor-pointer text-[var(--rf-text-muted)] hover:underline"
                >
                  {t("Keep mine")}
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </CollapsibleSection>
  );
}
