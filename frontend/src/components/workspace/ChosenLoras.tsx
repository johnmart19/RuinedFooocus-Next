import React, { useEffect, useEffectEvent, useMemo, useRef, useState } from "react";
import { Check, Plus, X } from "lucide-react";
import { apiFetch } from "@/api/client";
import type { InstalledModelItem } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { IconButton } from "@/components/ui/IconButton";
import { SliderNumberField } from "@/components/ui/SliderNumberField";
import { embeddingStem } from "@/components/workspace/inspectorHelpers";
import { useI18n } from "@/i18n/useI18n";
import {
  presetIn,
  sameCharacter,
  withPreset,
  type LoraPhrase,
  type LoraPlace,
} from "@/lib/loraPresets";
import { addTriggerWords, hasTriggerWords, removeTriggerWords } from "@/lib/triggerWords";
import type { WorkspaceDraft } from "@/lib/workspaceCapabilities";

/** The menu entry for the character without its usual outfit. */
const OWN_CLOTHES = "own";
/** Where a LoRA still draws its character but no longer its outfit (tried on Anima LoRAs). */
const OWN_CLOTHES_STRENGTH = 0.65;

/** The strength a newly chosen LoRA starts with. */
export const STARTING_STRENGTH = 0.8;

type ChosenLora = WorkspaceDraft["selectedLoras"][number];

interface LoraNotes {
  looks: string[];
  identity: string[];
  presets: LoraPhrase[];
  extras: LoraPhrase[];
  strength: number | null;
  /** Tags of its training pictures, when the maker names no words. */
  trained?: string[];
  /** No words and no page: they may exist all the same. */
  unknown?: boolean;
  text: string;
}

/** Words as buttons: a click adds them to the text or takes them out. */
const Phrases: React.FC<{
  title: string;
  phrases: LoraPhrase[];
  text: string;
  onText: (change: (text: string) => string) => void;
}> = ({ title, phrases, text, onText }) => (
  <div className="space-y-1">
    <div className="rf-label">{title}</div>
    <div className="flex flex-wrap gap-1">
      {phrases.map(({ label, words }) => {
        const used = hasTriggerWords(text, words);
        return (
          <button
            key={`${label}:${words}`}
            type="button"
            aria-pressed={used}
            title={words}
            onClick={() =>
              onText((current) => (used ? removeTriggerWords : addTriggerWords)(current, words))
            }
            className={`inline-flex items-start gap-1 text-left px-1.5 py-0.5 rounded border text-xs cursor-pointer break-words min-w-0 ${
              used
                ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent-text)]"
                : "bg-[var(--rf-bg-input)] border-[var(--rf-border)] hover:bg-[var(--rf-bg-hover)]"
            }`}
          >
            {used ? (
              <Check aria-hidden className="w-3 h-3 mt-0.5 shrink-0" />
            ) : (
              <Plus aria-hidden className="w-3 h-3 mt-0.5 shrink-0" />
            )}
            <span className="min-w-0 line-clamp-3">
              {label && <span className="font-medium">{label}: </span>}
              {words}
            </span>
          </button>
        );
      })}
    </div>
  </div>
);

const Notice: React.FC<{ text: string; action: string; onAction: () => void }> = ({
  text,
  action,
  onAction,
}) => (
  <div className="rf-panel rounded-lg p-2.5 text-xs text-[var(--rf-text-muted)]">
    {text}{" "}
    <button
      type="button"
      onClick={onAction}
      className="text-[var(--rf-accent-text)] hover:underline cursor-pointer"
    >
      {action}
    </button>
  </div>
);

/** The chosen LoRAs: strength, the maker's presets and notes, and, for several characters,
 * which part of the picture each one draws. */
export const ChosenLoras: React.FC<{
  loras: ChosenLora[];
  info: Record<string, InstalledModelItem>;
  prompt: string;
  /** RF adds the words of a LoRA whose preset is not chosen. */
  automatic: boolean;
  /** Turbo mode is on: its few steps draw the LoRA's own outfit whatever the prompt says. */
  turbo: boolean;
  onLoras: (change: (loras: ChosenLora[]) => ChosenLora[]) => void;
  onPrompt: (change: (prompt: string) => string) => void;
}> = ({ loras, info, prompt, automatic, turbo, onLoras, onPrompt }) => {
  const { t } = useI18n();
  const [notes, setNotes] = useState<Record<string, LoraNotes>>({});
  const asked = useRef(new Set<string>());
  const change = (name: string, patch: Partial<ChosenLora>) =>
    onLoras((all) => all.map((lora) => (lora.name === name ? { ...lora, ...patch } : lora)));

  const names = loras.map((lora) => lora.name).join("\n");
  useEffect(() => {
    for (const name of names ? names.split("\n") : []) {
      if (asked.current.has(name)) continue;
      asked.current.add(name);
      apiFetch<LoraNotes>(`/api/v1/models/loras/notes?name=${encodeURIComponent(name)}`)
        .then((found) => setNotes((all) => ({ ...all, [name]: found })))
        .catch(() => asked.current.delete(name));
    }
  }, [names]);

  // The maker's strength replaces RF's starting value, not one the user chose: also for a
  // LoRA taken out and added again, whose notes are known already.
  const takeMakerStrength = useEffectEvent(() => {
    const strengthOf = (lora: ChosenLora) =>
      lora.starting && lora.strength === STARTING_STRENGTH ? notes[lora.name]?.strength : null;
    if (loras.some(strengthOf))
      onLoras((all) =>
        all.map((lora) => {
          const strength = strengthOf(lora);
          return strength ? { ...lora, strength, starting: false } : lora;
        }),
      );
  });
  useEffect(() => {
    takeMakerStrength();
  }, [names, notes]);

  const twins = useMemo(
    () =>
      sameCharacter(
        Object.fromEntries(
          loras
            .filter((lora) => !lora.place && notes[lora.name])
            .map((lora) => [lora.name, notes[lora.name].identity]),
        ),
      ),
    [loras, notes],
  );
  const shared = Math.max(0.2, Math.floor((0.9 / Math.max(twins.length, 1)) * 20) / 20);
  const heavy =
    twins.length > 1 &&
    loras.some((lora) => twins.includes(lora.name) && lora.strength > shared + 0.1);
  // Characters: LoRAs with words of their own. Styles and speed LoRAs have none or one.
  const characters = loras.filter(
    (lora) =>
      (notes[lora.name]?.presets.length || notes[lora.name]?.looks.length || 0) > 0 ||
      (info[lora.name]?.trigger_words?.length ?? 0) > 0,
  );
  const mixed =
    characters.length > 1 && twins.length < 2 && characters.every((lora) => !lora.place);
  const spots: LoraPlace[] =
    characters.length > 2 ? ["left", "middle", "right"] : ["left", "right"];

  return (
    <>
      {mixed && (
        <Notice
          text={t(
            "On the whole picture, two characters mix their faces and clothes. Give each one its own side.",
          )}
          action={t("Place them side by side")}
          onAction={() =>
            onLoras((all) => {
              let next = 0;
              return all.map((lora) =>
                characters.some((one) => one.name === lora.name) && next < spots.length
                  ? { ...lora, place: spots[next++] }
                  : lora,
              );
            })
          }
        />
      )}
      {heavy && (
        <Notice
          text={t("These LoRAs draw the same character. Together at full strength they overdo it.")}
          action={t("Share the strength ({value} each)", { value: shared })}
          onAction={() =>
            onLoras((all) =>
              all.map((lora) => (twins.includes(lora.name) ? { ...lora, strength: shared } : lora)),
            )
          }
        />
      )}
      {loras.map((lora) => {
        const own = notes[lora.name];
        const presets = own?.presets || [];
        // A placed character has its own text; the others share the prompt.
        const text = lora.place ? lora.prompt || "" : prompt;
        const onText = (edit: (current: string) => string) =>
          lora.place
            ? onLoras((all) =>
                all.map((item) =>
                  item.name === lora.name ? { ...item, prompt: edit(item.prompt || "") } : item,
                ),
              )
            : onPrompt(edit);
        const words = [
          ...(info[lora.name]?.trigger_words || []).map((phrase) => ({ label: "", words: phrase })),
          ...(!presets.length && own?.looks.length
            ? [{ label: t("Character looks"), words: own.looks.join(", ") }]
            : []),
          ...(own?.extras || []),
          ...(own?.trained?.length
            ? [{ label: t("Common in its training pictures"), words: own.trained.join(", ") }]
            : []),
        ].filter(
          (phrase, index, all) =>
            all.findIndex((other) => other.words === phrase.words) === index &&
            !presets.some((preset) => presetIn(phrase.words, [preset]) === 0),
        );
        return (
          <div key={lora.name} className="rf-panel rounded-lg p-2.5 space-y-2 text-xs">
            <div className="flex items-center justify-between gap-2">
              <span className="truncate font-medium" title={lora.name}>
                {info[lora.name]?.display_name || embeddingStem(lora.name)}
              </span>
              <IconButton
                icon={X}
                label={t("Remove")}
                onClick={() => onLoras((all) => all.filter((item) => item.name !== lora.name))}
              />
            </div>
            <SliderNumberField
              label={t("Strength")}
              value={lora.strength}
              min={-2}
              max={2}
              step={0.05}
              defaultValue={own?.strength || STARTING_STRENGTH}
              onChange={(strength) => change(lora.name, { strength, starting: false })}
            />
            {(loras.length > 1 || lora.place) && (
              <label className="flex items-center justify-between gap-2">
                <span className="rf-label">{t("Where it draws")}</span>
                <RfSelect
                  size="sm"
                  className="w-40"
                  ariaLabel={t("Where it draws")}
                  value={lora.place || ""}
                  onChange={(place) => change(lora.name, { place: place as LoraPlace })}
                  options={[
                    { value: "", label: t("Whole picture") },
                    { value: "left", label: t("Left") },
                    { value: "middle", label: t("Middle") },
                    { value: "right", label: t("Right") },
                  ]}
                />
              </label>
            )}
            {presets.length > 0 && (
              <div className="space-y-1">
                <div className="rf-label">{t("Maker's presets")}</div>
                <RfSelect
                  size="sm"
                  className="w-full"
                  ariaLabel={t("Maker's presets")}
                  value={
                    lora.own_clothes && presetIn(text, presets) < 0
                      ? OWN_CLOTHES
                      : String(presetIn(text, presets))
                  }
                  onChange={(choice) => {
                    change(lora.name, { own_clothes: choice === OWN_CLOTHES });
                    onText((current) =>
                      withPreset(current, presets, choice === OWN_CLOTHES ? -1 : Number(choice)),
                    );
                  }}
                  options={[
                    {
                      value: "-1",
                      label: automatic ? t("Automatic: usual outfit") : t("None in the prompt"),
                    },
                    ...(automatic
                      ? [{ value: OWN_CLOTHES, label: t("Character only: your own clothes") }]
                      : []),
                    ...presets.map((preset, index) => ({
                      value: String(index),
                      label: preset.label,
                    })),
                  ]}
                />
                {automatic && lora.own_clothes && presetIn(text, presets) < 0 && (
                  <p className="rf-hint">
                    {t("Write the clothes in your prompt, for example: white swimsuit, straw hat.")}{" "}
                    {turbo && (
                      <span className="block text-[var(--rf-warning)]">
                        {t(
                          "Turbo mode often keeps the usual outfit. Turn it off to dress the character yourself.",
                        )}
                      </span>
                    )}
                    {!turbo && lora.strength > OWN_CLOTHES_STRENGTH && (
                      <button
                        type="button"
                        onClick={() => change(lora.name, { strength: OWN_CLOTHES_STRENGTH })}
                        className="text-[var(--rf-accent-text)] hover:underline cursor-pointer"
                      >
                        {t("Usual outfit still visible? Set the strength to {value}", {
                          value: OWN_CLOTHES_STRENGTH,
                        })}
                      </button>
                    )}
                  </p>
                )}
              </div>
            )}
            {lora.place && (
              <textarea
                value={lora.prompt || ""}
                onChange={(e) => change(lora.name, { prompt: e.target.value })}
                placeholder={t("What this character does and wears")}
                aria-label={t("What this character does and wears")}
                rows={3}
                className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem] resize-y"
              />
            )}
            {words.length > 0 && (
              <Phrases title={t("Trigger words")} phrases={words} text={text} onText={onText} />
            )}
            {own && !presets.length && !words.length && (
              <p className="rf-hint">
                {own.unknown
                  ? t(
                      "RF found no page for this file and cannot tell whether it has trigger words. Look where you downloaded it. Speed and editing LoRAs need none; for a character, try its name.",
                    )
                  : t(
                      "Its maker names no trigger words. Set the strength and write your prompt as usual.",
                    )}
              </p>
            )}
            {(presets.length > 0 || words.length > 0) && (
              <p className="rf-hint">
                {lora.place
                  ? t("Goes into this character's text, where you can edit it.")
                  : automatic
                    ? t(
                        "The main words are added when generating. Click any to write it into your prompt yourself.",
                      )
                    : t("Goes into your prompt, where you can edit it.")}
              </p>
            )}
            {own?.text && (
              <CollapsibleSection title={t("Maker's notes")} defaultOpen={false}>
                <p className="whitespace-pre-wrap break-words text-xs text-[var(--rf-text-muted)] max-h-64 overflow-y-auto">
                  {own.text}
                </p>
              </CollapsibleSection>
            )}
          </div>
        );
      })}
    </>
  );
};
