import React, { useEffect, useState } from "react";
import { Dices, Wand2 } from "lucide-react";
import { apiFetch } from "@/api/client";
import type { BootstrapPayload, ModelConfigPayload } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { EvolvePanel } from "@/components/create/EvolvePanel";
import { QwenRewritePanel } from "@/components/create/QwenRewritePanel";
import { ImageToPromptPanel } from "@/components/workspace/ImageToPromptPanel";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { SettingsList } from "@/components/workspace/SettingsList";
import { SliderNumberField } from "@/components/ui/SliderNumberField";
import { useI18n } from "@/i18n/useI18n";
import { hasWords } from "@/lib/hasWords";
import { wildcardItemFromRaw, type WildcardItem } from "@/lib/resourceHelpers";
import { useAppStore } from "@/stores/useAppStore";

type PromptModels = Pick<BootstrapPayload, "chat_models_installed" | "vision_model_installed">;

interface ObpOptions {
  subjects: string[];
  subtypes_object: string[];
  subtypes_humanoid: string[];
  subtypes_concept: string[];
  artists: string[];
  image_types: string[];
  genders: string[];
  formats: Array<{ label: string; value: string }>;
  presets: string[];
  own_presets: string[];
  preset_values: Record<string, Record<string, unknown>>;
}

const ObpOptionsForm: React.FC<{
  options: ObpOptions;
  presetValues: Record<string, unknown>;
  overrides: Record<string, unknown>;
  onChange: (field: string, value: unknown) => void;
  /** A local chat model is installed. */
  chatModel: boolean;
  t: (text: string) => string;
}> = ({ options, presetValues, overrides, onChange, chatModel, t }) => {
  const current = (field: string, presetKey: string, fallback: unknown) =>
    overrides[field] ?? presetValues[presetKey] ?? fallback;

  const selects: Array<[string, string, string, string[]]> = [
    ["subject_type", "subject", "Subject type", options.subjects],
    ["subtype_object", "chosensubjectsubtypeobject", "Object type", options.subtypes_object],
    [
      "subtype_humanoid",
      "chosensubjectsubtypehumanoid",
      "Character type",
      options.subtypes_humanoid,
    ],
    ["subtype_concept", "chosensubjectsubtypeconcept", "Concept type", options.subtypes_concept],
    ["gender", "chosengender", "Gender", options.genders],
    ["artist", "artist", "Artists", options.artists],
    ["image_type", "imagetype", "Image type", options.image_types],
  ];

  // "object - vehicle" names its kind already; only a whole group leaves it open.
  const subject = String(current("subject_type", "subject", "all"));
  const open = (group: string) => subject === "all" || subject.endsWith(`${group} - all`);
  const applies: Record<string, boolean> = {
    subtype_object: open("object"),
    subtype_humanoid: open("human"),
    subtype_concept: open("concept"),
  };

  const texts: Array<[string, string, string]> = [
    ["given_subject", "givensubject", "Always this subject"],
    ["given_outfit", "givenoutfit", "Always this outfit"],
    ["given_type_of_image", "giventypeofimage", "Always this image type"],
    ["prefix", "prefixprompt", "Text before the prompt"],
    ["suffix", "suffixprompt", "Text after the prompt"],
    ["antistring", "antistring", "Leave out (separate with commas)"],
  ];

  return (
    <div className="space-y-2 text-xs">
      <label className="block space-y-1">
        <span className="rf-label">{t("Prompt format")}</span>
        <RfSelect
          size="sm"
          value={String(overrides.model_type ?? options.formats[0]?.value ?? "")}
          onChange={(val) => onChange("model_type", val)}
          options={options.formats.map((f, index) => ({
            value: f.value,
            label: index ? t(f.label) : t("Fits the chosen model"),
          }))}
          className="w-full"
        />
      </label>
      {selects
        .filter(([field]) => applies[field] !== false)
        .map(([field, key, label, choices]) => (
          <label key={field} className="block space-y-1">
            <span className="rf-label">{t(label)}</span>
            <RfSelect
              size="sm"
              value={String(current(field, key, choices[0] ?? ""))}
              onChange={(val) => onChange(field, val)}
              options={choices.map((choice) => ({
                value: choice,
                label: choice === "all" ? "All" : choice,
              }))}
              className="w-full"
            />
          </label>
        ))}
      <label className="block space-y-1">
        <span className="rf-label">{t("Special image types: one in how many")}</span>
        <input
          type="number"
          min={1}
          max={100}
          value={Number(current("image_mode_chance", "imagemodechance", 20))}
          onChange={(e) => onChange("image_mode_chance", Number(e.target.value))}
          className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem]"
        />
      </label>
      <label className="flex items-center gap-2 cursor-pointer">
        <input
          type="checkbox"
          checked={Boolean(current("smart_subject", "smartsubject", true))}
          onChange={(e) => onChange("smart_subject", e.target.checked)}
        />
        <span>{t("Smart subject")}</span>
      </label>
      {chatModel && (
        <label className="flex items-center gap-2 cursor-pointer">
          <input
            type="checkbox"
            checked={overrides.prompt_enhance === "llama"}
            onChange={(e) => onChange("prompt_enhance", e.target.checked ? "llama" : "none")}
          />
          <span>{t("Let the chat model write it out")}</span>
        </label>
      )}
      <CollapsibleSection
        title={t("Your own words")}
        badgeCount={texts.filter(([field]) => overrides[field]).length}
      >
        {texts.map(([field, key, label]) => (
          <label key={field} className="block space-y-1">
            <span className="rf-label">{t(label)}</span>
            <input
              type="text"
              value={String(current(field, key, ""))}
              onChange={(e) => onChange(field, e.target.value)}
              className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem]"
            />
          </label>
        ))}
      </CollapsibleSection>
    </div>
  );
};

export const ImagePromptToolsPanel: React.FC<{
  prompt: string;
  checkpoint: string;
  config: ModelConfigPayload | null;
  onPrompt: (next: string | ((prev: string) => string)) => void;
  shownImage?: string;
  /** One Button options while it writes every image's prompt; null when it does not. */
  randomPrompt: Record<string, unknown> | null;
  onRandomPrompt: (options: Record<string, unknown> | null) => void;
}> = ({ prompt, checkpoint, config, onPrompt, shownImage, randomPrompt, onRandomPrompt }) => {
  const bootstrap = useAppStore((s) => s.bootstrap);
  const [loaded, setLoaded] = useState<{ source: BootstrapPayload; models: PromptModels }>();
  const supplied = bootstrap && "chat_models_installed" in bootstrap;
  useEffect(() => {
    if (!bootstrap || supplied) return;
    let current = true;
    apiFetch<PromptModels>("/api/v1/prompting/model-availability")
      .then((models) => {
        if (current) setLoaded({ source: bootstrap, models });
      })
      .catch(() => {});
    return () => {
      current = false;
    };
  }, [bootstrap, supplied]);
  const availability = supplied
    ? bootstrap
    : loaded?.source === bootstrap
      ? loaded.models
      : undefined;
  const chatModelsInstalled = availability?.chat_models_installed;
  const visionModelInstalled = availability?.vision_model_installed;
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);

  const [busy, setBusy] = useState(false);
  const [obpPresets, setObpPresets] = useState<string[]>(["Standard"]);
  // While One Button writes every prompt, its options live in the draft.
  const [obpPreset, setObpPreset] = useState(String(randomPrompt?.preset ?? "Standard"));
  const [obpSubject, setObpSubject] = useState(String(randomPrompt?.subject ?? ""));
  const [obpName, setObpName] = useState("");
  const [obpOptions, setObpOptions] = useState<ObpOptions | null>(null);
  const [obpOverrides, setObpOverrides] = useState<Record<string, unknown>>(() => {
    const { preset: _preset, subject: _subject, ...rest } = randomPrompt || {};
    return rest;
  });
  const obpInsanity = Number(
    obpOverrides.insanity_level ?? obpOptions?.preset_values[obpPreset]?.insanitylevel ?? 5,
  );
  const obpRequest = { preset: obpPreset, subject: obpSubject, ...obpOverrides };
  const everyImage = Boolean(randomPrompt);
  const obpKey = JSON.stringify(obpRequest);
  useEffect(() => {
    if (everyImage) onRandomPrompt(JSON.parse(obpKey));
    // Follows the options only; the callback is new on every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [everyImage, obpKey]);

  const changePresets = async (path: string, init: RequestInit, chosen: string) => {
    try {
      const options = await apiFetch<ObpOptions>(
        `/api/v1/prompting/one-button/presets${path}`,
        init,
      );
      setObpOptions(options);
      setObpPresets(options.presets);
      setObpPreset(chosen);
      setObpOverrides({});
      setObpName("");
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };
  const [rewritePresets, setRewritePresets] = useState<Array<{ name: string; path: string }>>([]);
  const [rewritePreset, setRewritePreset] = useState("");
  const [rewritePreview, setRewritePreview] = useState("");
  const [wildcardSearch, setWildcardSearch] = useState("");
  const [wildcards, setWildcards] = useState<WildcardItem[]>([]);

  useEffect(() => {
    apiFetch<{
      one_button_presets: string[];
      rewrite_presets: Array<{ name: string; path: string }>;
    }>("/api/v1/prompting/presets")
      .then((res) => {
        if (res.one_button_presets?.length) setObpPresets(res.one_button_presets);
        if (res.rewrite_presets?.length) {
          setRewritePresets(res.rewrite_presets);
          setRewritePreset((cur) => cur || res.rewrite_presets[0].name);
        }
      })
      .catch(() => {});

    apiFetch<{ wildcards: string[]; items?: WildcardItem[] }>("/api/v1/prompting/wildcards")
      .then((res) =>
        setWildcards(
          res.items?.length ? res.items : (res.wildcards || []).map((w) => wildcardItemFromRaw(w)),
        ),
      )
      .catch(() => {});

    apiFetch<ObpOptions>("/api/v1/prompting/one-button/options")
      .then((opts) => {
        setObpOptions(opts);
        if (opts.presets?.length) setObpPresets(opts.presets);
      })
      .catch(() => {});
  }, []);

  return (
    <SettingsList>
      <CollapsibleSection
        title={t("One Button Prompt")}
        subtitle={everyImage ? t("Active") : undefined}
        defaultOpen
      >
        <p className="rf-hint">{t("Writes a random prompt for you.")}</p>
        <RfSelect
          size="sm"
          ariaLabel={t("Preset")}
          value={obpPreset}
          onChange={(val) => {
            setObpPreset(val);
            setObpOverrides({});
          }}
          options={obpPresets}
          className="w-full"
        />
        <input
          type="text"
          value={obpSubject}
          onChange={(e) => setObpSubject(e.target.value)}
          placeholder={t("Optional subject (e.g. cyberpunk fox)")}
          aria-label={t("Subject")}
          className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem]"
        />
        <SliderNumberField
          label={t("Insanity")}
          value={obpInsanity}
          min={1}
          max={10}
          step={1}
          defaultValue={5}
          onChange={(val) => {
            setObpOverrides((cur) => ({ ...cur, insanity_level: val }));
          }}
        />
        <button
          type="button"
          disabled={busy}
          onClick={async () => {
            setBusy(true);
            try {
              const res = await apiFetch<{ prompt: string }>("/api/v1/prompting/one-button", {
                method: "POST",
                body: JSON.stringify({ ...obpRequest, checkpoint }),
              });
              onPrompt(res.prompt);
            } catch (err) {
              pushToast("error", err instanceof Error ? err.message : t("Failed"));
            } finally {
              setBusy(false);
            }
          }}
          className="rf-btn-secondary w-full min-h-8 py-1 text-[0.8125rem] flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <Dices className="w-3.5 h-3.5" />
          {t("Generate random prompt")}
        </button>
        <label className="flex items-start gap-2 cursor-pointer">
          <input
            type="checkbox"
            checked={everyImage}
            onChange={(e) => onRandomPrompt(e.target.checked ? obpRequest : null)}
            className="mt-0.5"
          />
          <span>
            {t("New random prompt for every image")}
            <span className="rf-hint block">
              {t("Generate uses these options instead of the typed prompt.")}
            </span>
          </span>
        </label>
        {obpOptions && (
          <CollapsibleSection
            title={t("One Button Prompt options")}
            badgeCount={Object.keys(obpOverrides).length}
            onReset={() => setObpOverrides({})}
          >
            <ObpOptionsForm
              options={obpOptions}
              presetValues={obpOptions.preset_values[obpPreset] || {}}
              overrides={obpOverrides}
              onChange={(field, value) =>
                setObpOverrides((cur) => {
                  const next = { ...cur, [field]: value };
                  if (field === "subject_type")
                    // A kind chosen for the old subject would still count, unseen.
                    for (const kind of ["subtype_object", "subtype_humanoid", "subtype_concept"])
                      delete next[kind];
                  return next;
                })
              }
              chatModel={chatModelsInstalled !== 0}
              t={t}
            />
            <div className="flex gap-1.5 pt-1">
              <input
                type="text"
                value={obpName}
                onChange={(e) => setObpName(e.target.value)}
                placeholder={t("Preset name")}
                aria-label={t("Preset name")}
                maxLength={60}
                className="rf-input flex-1 min-w-0 min-h-8 px-2.5 py-1 text-[0.8125rem]"
              />
              <button
                type="button"
                disabled={!obpName.trim()}
                onClick={() =>
                  changePresets(
                    "",
                    {
                      method: "POST",
                      body: JSON.stringify({ name: obpName, options: obpRequest }),
                    },
                    obpName.trim().replace(/\s+/g, " "),
                  )
                }
                className="rf-btn-secondary px-2.5 min-h-8 py-1 text-[0.8125rem] cursor-pointer disabled:opacity-50"
              >
                {t("Save preset")}
              </button>
            </div>
            {obpOptions.own_presets.includes(obpPreset) && (
              <button
                type="button"
                onClick={() =>
                  changePresets(
                    `/${encodeURIComponent(obpPreset)}`,
                    { method: "DELETE" },
                    "Standard",
                  )
                }
                className="text-xs text-[var(--rf-danger)] hover:underline cursor-pointer"
              >
                {t("Delete preset {name}", { name: obpPreset })}
              </button>
            )}
          </CollapsibleSection>
        )}
      </CollapsibleSection>

      {/* Evolve / Variations */}
      <EvolvePanel prompt={prompt} checkpoint={checkpoint} onPrompt={(next) => onPrompt(next)} />

      {/* Qwen Image 2.1 Rewrite */}
      {config?.family === "QwenImage21" && (
        <QwenRewritePanel prompt={prompt} onPrompt={(next) => onPrompt(next)} />
      )}

      {/* Chat Model Prompt Rewrite */}
      <CollapsibleSection title={t("Rewrite with chat model")}>
        {chatModelsInstalled === 0 ? (
          <p className="rf-hint">
            {t("This needs a local chat model, and none is installed yet.")}{" "}
            <button
              type="button"
              onClick={() => useAppStore.getState().openModels("chat", true)}
              className="text-[var(--rf-accent-text)] hover:underline cursor-pointer"
            >
              {t("Find a model")}
            </button>
          </p>
        ) : (
          <>
            {rewritePresets.length > 0 && (
              <RfSelect
                size="sm"
                ariaLabel={t("Rewrite with chat model")}
                value={rewritePreset}
                onChange={(val) => setRewritePreset(val)}
                options={rewritePresets.map((rp) => ({ value: rp.name, label: rp.name }))}
                className="w-full"
              />
            )}
            <button
              type="button"
              disabled={busy || !prompt.trim()}
              onClick={async () => {
                setBusy(true);
                try {
                  const res = await apiFetch<{ prompt: string }>("/api/v1/prompting/rewrite", {
                    method: "POST",
                    body: JSON.stringify({
                      prompt,
                      preset: rewritePreset,
                      model_type: config?.family || "",
                    }),
                  });
                  setRewritePreview(res.prompt);
                } catch (err) {
                  pushToast("error", err instanceof Error ? err.message : t("Rewrite failed"));
                } finally {
                  setBusy(false);
                }
              }}
              className="rf-btn-secondary w-full min-h-8 py-1 text-[0.8125rem] flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              <Wand2 className="w-3.5 h-3.5" />
              {t("Preview rewrite")}
            </button>
            {!prompt.trim() && (
              <p className="rf-hint">{t("Write a prompt first, then it can be rewritten.")}</p>
            )}
          </>
        )}
        {rewritePreview && (
          <div className="bg-[var(--rf-bg-input)] border border-[var(--rf-border)] rounded-lg p-2 text-xs space-y-1.5">
            <div>{rewritePreview}</div>
            <button
              type="button"
              onClick={() => {
                onPrompt(rewritePreview);
                setRewritePreview("");
              }}
              className="text-[var(--rf-accent-text)] hover:underline cursor-pointer"
            >
              {t("Apply rewrite")}
            </button>
          </div>
        )}
      </CollapsibleSection>

      <ImageToPromptPanel
        prompt={prompt}
        onPrompt={onPrompt}
        family={config?.family}
        shownImage={shownImage}
        visionModelInstalled={visionModelInstalled}
      />

      <CollapsibleSection
        title={t("Wildcards")}
        subtitle={String(wildcards.length)}
        defaultOpen={false}
      >
        {wildcards.length ? (
          <div className="space-y-2.5 text-xs">
            <p className="rf-hint">
              {t(
                "Choose a wildcard to insert a token. Each generation picks a random entry from that list.",
              )}
            </p>
            <input
              type="search"
              aria-label={t("Search wildcards...")}
              placeholder={t("Search wildcards...")}
              value={wildcardSearch}
              onChange={(event) => setWildcardSearch(event.target.value)}
              className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem]"
            />
            {(() => {
              const visible = wildcards.filter((item) =>
                hasWords(
                  wildcardSearch,
                  item.label,
                  t(item.label),
                  item.group,
                  t(item.group),
                  item.token,
                  ...(item.samples || []),
                ),
              );
              if (visible.length === 0) {
                return <p className="rf-hint">{t("No wildcards match your search.")}</p>;
              }
              const grouped = new Map<string, WildcardItem[]>();
              for (const item of visible) {
                const list = grouped.get(item.group) || [];
                list.push(item);
                grouped.set(item.group, list);
              }
              const showGroupHeaders = grouped.size > 1;
              return (
                <div className="space-y-2.5 max-h-60 overflow-y-auto pr-0.5">
                  {Array.from(grouped.entries()).map(([groupName, groupItems]) => (
                    <div key={groupName} className="space-y-1">
                      {showGroupHeaders && <div className="rf-label">{t(groupName)}</div>}
                      <div className="flex flex-wrap gap-1.5">
                        {groupItems.map((item) => {
                          const sampleText =
                            item.samples && item.samples.length > 0
                              ? `${item.token} · ${item.samples.slice(0, 3).join(", ")}`
                              : item.token;
                          return (
                            <button
                              key={item.path || item.name}
                              type="button"
                              onClick={() =>
                                onPrompt((p) => (p ? `${p} ${item.token}` : item.token))
                              }
                              className="rf-btn-secondary px-2 min-h-8 py-1 text-[0.8125rem] inline-flex items-center gap-1 cursor-pointer"
                              title={sampleText}
                            >
                              <span>{t(item.label)}</span>
                              {typeof item.count === "number" && item.count > 0 && (
                                <span className="text-xs text-[var(--rf-text-dim)]">
                                  ({item.count})
                                </span>
                              )}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  ))}
                </div>
              );
            })()}
          </div>
        ) : (
          <p className="rf-hint">{t("No wildcard files found in wildcards folder.")}</p>
        )}
      </CollapsibleSection>
    </SettingsList>
  );
};
