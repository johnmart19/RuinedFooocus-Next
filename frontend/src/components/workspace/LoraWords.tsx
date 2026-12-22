import React, { useEffect, useRef, useState } from "react";
import { Check, Plus } from "lucide-react";
import { apiFetch } from "@/api/client";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { useI18n } from "@/i18n/useI18n";
import { addTriggerWords, hasTriggerWords, removeTriggerWords } from "@/lib/triggerWords";

interface LoraNotes {
  looks: string[];
  outfits: Array<{ label: string; words: string }>;
  strength: number | null;
  text: string;
}

/** The strength a newly chosen LoRA starts with. */
export const STARTING_STRENGTH = 0.8;

/** What a chosen LoRA needs in the prompt: its trigger words, a character's looks, the
 * maker's outfits, strength and notes. Each button adds words to the prompt or takes them out. */
export const LoraWords: React.FC<{
  name: string;
  strength: number;
  triggerWords: string[];
  prompt: string;
  onPrompt: (change: (prompt: string) => string) => void;
  onStrength: (strength: number) => void;
}> = ({ name, strength, triggerWords, prompt, onPrompt, onStrength }) => {
  const { t } = useI18n();
  const [notes, setNotes] = useState<LoraNotes | null>(null);
  const latest = useRef({ strength, onStrength });
  useEffect(() => {
    latest.current = { strength, onStrength };
  });

  useEffect(() => {
    let cancelled = false;
    apiFetch<LoraNotes>(`/api/v1/models/loras/notes?name=${encodeURIComponent(name)}`)
      .then((found) => {
        if (cancelled) return;
        setNotes(found);
        // The maker's strength replaces RF's starting value, not one the user chose.
        if (found.strength && latest.current.strength === STARTING_STRENGTH)
          latest.current.onStrength(found.strength);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [name]);

  const groups = [
    { label: t("Trigger words"), phrases: triggerWords.map((words) => ({ label: "", words })) },
    {
      label: t("Character looks"),
      phrases: notes?.looks.length ? [{ label: "", words: notes.looks.join(", ") }] : [],
    },
    { label: t("From the maker's page"), phrases: notes?.outfits || [] },
  ].filter((group) => group.phrases.length > 0);

  return (
    <>
      {notes?.strength && notes.strength !== strength && (
        <button
          type="button"
          onClick={() => onStrength(notes.strength as number)}
          className="text-[0.6875rem] text-[var(--rf-accent)] hover:underline cursor-pointer"
        >
          {t("Use the maker's strength: {value}", { value: notes.strength })}
        </button>
      )}
      {groups.map((group) => (
        <div key={group.label} className="space-y-1">
          <div className="text-[0.6875rem] text-[var(--rf-text-muted)]">{group.label}</div>
          <div className="flex flex-wrap gap-1">
            {group.phrases.map(({ label, words }) => {
              const used = hasTriggerWords(prompt, words);
              return (
                <button
                  key={`${label}:${words}`}
                  type="button"
                  aria-pressed={used}
                  onClick={() =>
                    onPrompt((text) => (used ? removeTriggerWords : addTriggerWords)(text, words))
                  }
                  className={`inline-flex items-start gap-1 text-left px-1.5 py-0.5 rounded border text-[0.6875rem] cursor-pointer break-words min-w-0 ${
                    used
                      ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent)]"
                      : "bg-[var(--rf-bg-input)] border-[var(--rf-border)] hover:bg-[var(--rf-bg-hover)]"
                  }`}
                >
                  {used ? (
                    <Check aria-hidden className="w-3 h-3 mt-0.5 shrink-0" />
                  ) : (
                    <Plus aria-hidden className="w-3 h-3 mt-0.5 shrink-0" />
                  )}
                  <span className="min-w-0">
                    {label && <span className="font-medium">{label}: </span>}
                    {words}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      ))}
      {groups.length > 0 && (
        <p className="text-[0.625rem] text-[var(--rf-text-dim)]">
          {t("Click to add them to your prompt, click again to remove them.")}
        </p>
      )}
      {notes?.text && (
        <CollapsibleSection title={t("Maker's notes")} defaultOpen={false}>
          <p className="whitespace-pre-wrap break-words text-[0.6875rem] text-[var(--rf-text-muted)] max-h-64 overflow-y-auto">
            {notes.text}
          </p>
        </CollapsibleSection>
      )}
    </>
  );
};
