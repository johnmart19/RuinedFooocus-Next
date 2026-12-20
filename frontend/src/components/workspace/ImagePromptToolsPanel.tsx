import React, { useEffect, useState } from "react";
import { Dices, Upload, Wand2 } from "lucide-react";
import { apiFetch, uploadMedia } from "@/api/client";
import type { ModelConfigPayload } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { EvolvePanel } from "@/components/create/EvolvePanel";
import { QwenRewritePanel } from "@/components/create/QwenRewritePanel";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { SliderNumberField } from "@/components/ui/SliderNumberField";
import { useI18n } from "@/i18n/useI18n";
import { wildcardItemFromRaw, type WildcardItem } from "@/lib/resourceHelpers";
import { useAppStore } from "@/stores/useAppStore";

interface ObpOptions {
  subjects: string[];
  subtypes_object: string[];
  subtypes_humanoid: string[];
  subtypes_concept: string[];
  artists: string[];
  image_types: string[];
  genders: string[];
  prompt_enhancements: string[];
  formats: Array<{ label: string; value: string }>;
  presets: string[];
  preset_values: Record<string, Record<string, unknown>>;
}

const ObpOptionsForm: React.FC<{
  options: ObpOptions;
  presetValues: Record<string, unknown>;
  overrides: Record<string, unknown>;
  onChange: (field: string, value: unknown) => void;
  t: (text: string) => string;
}> = ({ options, presetValues, overrides, onChange, t }) => {
  const current = (field: string, presetKey: string, fallback: unknown) =>
    overrides[field] ?? presetValues[presetKey] ?? fallback;

  const selects: Array<[string, string, string, string[]]> = [
    ["subject_type", "subject", "Subject Types", options.subjects],
    ["subtype_object", "chosensubjectsubtypeobject", "Type of object", options.subtypes_object],
    [
      "subtype_humanoid",
      "chosensubjectsubtypehumanoid",
      "Type of humanoids",
      options.subtypes_humanoid,
    ],
    ["subtype_concept", "chosensubjectsubtypeconcept", "Type of concept", options.subtypes_concept],
    ["gender", "chosengender", "gender", options.genders],
    ["artist", "artist", "Artists", options.artists],
    ["image_type", "imagetype", "type of image", options.image_types],
    ["prompt_enhance", "-", "Prompt enhancement", options.prompt_enhancements],
  ];

  const texts: Array<[string, string, string]> = [
    ["given_subject", "givensubject", "Overwrite subject: "],
    ["given_outfit", "givenoutfit", "Overwrite outfit: "],
    ["given_type_of_image", "giventypeofimage", "Overwrite type of image: "],
    ["prefix", "prefixprompt", "Place this in front of generated prompt (prefix)"],
    ["suffix", "suffixprompt", "Place this at back of generated prompt (suffix)"],
    [
      "antistring",
      "antistring",
      "Filter out following properties (comma seperated). Example film grain, purple, cat ",
    ],
  ];

  return (
    <div className="space-y-2 text-xs">
      <label className="block space-y-1">
        <span className="text-[var(--rf-text-muted)]">{t("Prompt format")}</span>
        <RfSelect
          size="sm"
          value={String(overrides.model_type ?? options.formats[0]?.value ?? "")}
          onChange={(val) => onChange("model_type", val)}
          options={options.formats.map((f) => ({ value: f.value, label: t(f.label) }))}
          className="w-full"
        />
      </label>
      {selects.map(([field, key, label, choices]) => (
        <label key={field} className="block space-y-1">
          <span className="text-[var(--rf-text-muted)]">{t(label)}</span>
          <RfSelect
            size="sm"
            value={String(current(field, key, choices[0] ?? ""))}
            onChange={(val) => onChange(field, val)}
            options={choices}
            className="w-full"
          />
        </label>
      ))}
      <label className="block space-y-1">
        <span className="text-[var(--rf-text-muted)]">
          {t("One in X chance to use special image type mode")}
        </span>
        <input
          type="number"
          min={1}
          max={100}
          value={Number(current("image_mode_chance", "imagemodechance", 20))}
          onChange={(e) => onChange("image_mode_chance", Number(e.target.value))}
          className="rf-input w-full px-2.5 py-1.5 text-xs"
        />
      </label>
      <label className="flex items-center gap-2 cursor-pointer">
        <input
          type="checkbox"
          checked={Boolean(current("smart_subject", "smartsubject", true))}
          onChange={(e) => onChange("smart_subject", e.target.checked)}
          className="accent-[var(--rf-accent)]"
        />
        <span>{t("Smart subject")}</span>
      </label>
      {texts.map(([field, key, label]) => (
        <label key={field} className="block space-y-1">
          <span className="text-[var(--rf-text-muted)]">{t(label)}</span>
          <input
            type="text"
            value={String(current(field, key, ""))}
            onChange={(e) => onChange(field, e.target.value)}
            className="rf-input w-full px-2.5 py-1.5 text-xs"
          />
        </label>
      ))}
    </div>
  );
};

export const ImagePromptToolsPanel: React.FC<{
  prompt: string;
  checkpoint: string;
  config: ModelConfigPayload | null;
  onPrompt: (next: string | ((prev: string) => string)) => void;
}> = ({ prompt, checkpoint, config, onPrompt }) => {
  const chatModelsInstalled = useAppStore((s) => s.bootstrap?.chat_models_installed);
  const visionModelInstalled = useAppStore((s) => s.bootstrap?.vision_model_installed);
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);

  const [busy, setBusy] = useState(false);
  const [obpPresets, setObpPresets] = useState<string[]>(["Standard"]);
  const [obpPreset, setObpPreset] = useState("Standard");
  const [obpSubject, setObpSubject] = useState("");
  const [obpInsanity, setObpInsanity] = useState(5);
  const [obpOptions, setObpOptions] = useState<ObpOptions | null>(null);
  const [obpOverrides, setObpOverrides] = useState<Record<string, unknown>>({});
  const [rewritePresets, setRewritePresets] = useState<Array<{ name: string; path: string }>>([]);
  const [rewritePreset, setRewritePreset] = useState("");
  const [rewritePreview, setRewritePreview] = useState("");
  const [captionStyle, setCaptionStyle] = useState("Descriptive");
  const [captionResult, setCaptionResult] = useState("");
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
    <div className="space-y-3">
      {/* One Button Prompt */}
      <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
        <div className="font-semibold text-[var(--rf-text-muted)]">{t("One Button Prompt")}</div>
        <RfSelect
          size="sm"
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
          className="rf-input w-full px-2.5 py-1.5 text-xs"
        />
        <SliderNumberField
          label={t("Insanity")}
          value={obpInsanity}
          min={1}
          max={10}
          step={1}
          defaultValue={5}
          onChange={(val) => {
            setObpInsanity(val);
            setObpOverrides((cur) => ({ ...cur, insanity_level: val }));
          }}
        />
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
              onChange={(field, value) => setObpOverrides((cur) => ({ ...cur, [field]: value }))}
              t={t}
            />
          </CollapsibleSection>
        )}
        <button
          type="button"
          disabled={busy}
          onClick={async () => {
            setBusy(true);
            try {
              const res = await apiFetch<{ prompt: string }>("/api/v1/prompting/one-button", {
                method: "POST",
                body: JSON.stringify({
                  preset: obpPreset,
                  subject: obpSubject,
                  checkpoint,
                  ...obpOverrides,
                }),
              });
              onPrompt(res.prompt);
            } catch (err) {
              pushToast("error", err instanceof Error ? err.message : t("Failed"));
            } finally {
              setBusy(false);
            }
          }}
          className="rf-btn-secondary w-full py-1.5 text-xs flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <Dices className="w-3.5 h-3.5" />
          {t("Generate random prompt")}
        </button>
      </div>

      {/* Evolve / Variations */}
      <EvolvePanel prompt={prompt} checkpoint={checkpoint} onPrompt={(next) => onPrompt(next)} />

      {/* Qwen Image 2.1 Rewrite */}
      {config?.family === "QwenImage21" && (
        <QwenRewritePanel prompt={prompt} onPrompt={(next) => onPrompt(next)} />
      )}

      {/* Chat Model Prompt Rewrite */}
      <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
        <div className="font-semibold text-[var(--rf-text-muted)]">
          {t("Rewrite with chat model")}
        </div>
        {chatModelsInstalled === 0 && (
          <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
            {t("This needs a local chat model, and none is installed yet.")}{" "}
            <button
              type="button"
              onClick={() => useAppStore.getState().openModels("chat", true)}
              className="text-[var(--rf-accent)] hover:underline cursor-pointer"
            >
              {t("Browse models")}
            </button>
          </p>
        )}
        {rewritePresets.length > 0 && (
          <RfSelect
            size="sm"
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
          className="rf-btn-secondary w-full py-1.5 text-xs flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
        >
          <Wand2 className="w-3.5 h-3.5" />
          {t("Preview rewrite")}
        </button>
        {rewritePreview && (
          <div className="bg-[var(--rf-bg-input)] border border-[var(--rf-border)] rounded-lg p-2 text-[0.6875rem] space-y-1.5">
            <div>{rewritePreview}</div>
            <button
              type="button"
              onClick={() => {
                onPrompt(rewritePreview);
                setRewritePreview("");
              }}
              className="text-[var(--rf-accent)] hover:underline cursor-pointer"
            >
              {t("Apply rewrite")}
            </button>
          </div>
        )}
      </div>

      {/* Image to Prompt Captioning */}
      <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
        <div className="font-semibold text-[var(--rf-text-muted)]">{t("Image to prompt")}</div>
        {visionModelInstalled === false && (
          <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
            {t("This needs a local vision chat model, and none is installed yet.")}{" "}
            <button
              type="button"
              onClick={() => useAppStore.getState().openModels("chat", true)}
              className="text-[var(--rf-accent)] hover:underline cursor-pointer"
            >
              {t("Browse models")}
            </button>
          </p>
        )}
        <RfSelect
          size="sm"
          value={captionStyle}
          onChange={(val) => setCaptionStyle(val)}
          options={["Descriptive", "Tags", "Anime"]}
          className="w-full"
        />
        <label className="rf-btn-secondary w-full py-1.5 flex items-center justify-center gap-1.5 cursor-pointer">
          <Upload className="w-3.5 h-3.5" />
          <span>{t("Caption uploaded image")}</span>
          <input
            type="file"
            accept="image/*"
            className="hidden"
            onChange={async (e) => {
              const file = e.target.files?.[0];
              if (!file) return;
              setBusy(true);
              try {
                const up = await uploadMedia(file);
                const res = await apiFetch<{ caption: string }>("/api/v1/prompting/caption", {
                  method: "POST",
                  body: JSON.stringify({ image_path: up.path, style: captionStyle }),
                });
                setCaptionResult(res.caption);
              } catch (err) {
                pushToast("error", err instanceof Error ? err.message : t("Caption failed"));
              } finally {
                setBusy(false);
              }
            }}
          />
        </label>
        {captionResult && (
          <div className="bg-[var(--rf-bg-input)] border border-[var(--rf-border)] rounded-lg p-2 text-[0.6875rem] space-y-1.5">
            <div>{captionResult}</div>
            <button
              type="button"
              onClick={() => onPrompt(captionResult)}
              className="text-[var(--rf-accent)] hover:underline cursor-pointer"
            >
              {t("Apply to prompt")}
            </button>
          </div>
        )}
      </div>

      <CollapsibleSection title={t("Wildcards")} badgeCount={wildcards.length} defaultOpen={false}>
        {wildcards.length ? (
          <div className="space-y-2.5 text-xs">
            <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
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
              className="rf-input w-full px-2.5 py-1.5 text-xs"
            />
            {(() => {
              const q = wildcardSearch.trim().toLowerCase();
              const visible = wildcards.filter(
                (item) =>
                  !q ||
                  item.label.toLowerCase().includes(q) ||
                  item.group.toLowerCase().includes(q) ||
                  item.token.toLowerCase().includes(q) ||
                  (item.samples || []).some((s) => s.toLowerCase().includes(q)),
              );
              if (visible.length === 0) {
                return (
                  <p className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t("No wildcards match your search.")}
                  </p>
                );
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
                      {showGroupHeaders && (
                        <div className="text-[0.625rem] font-semibold uppercase tracking-wide text-[var(--rf-text-dim)]">
                          {t(groupName)}
                        </div>
                      )}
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
                              className="rf-btn-secondary px-2 py-1 text-[0.6875rem] inline-flex items-center gap-1 cursor-pointer"
                              title={sampleText}
                            >
                              <span>{t(item.label)}</span>
                              {typeof item.count === "number" && item.count > 0 && (
                                <span className="text-[0.625rem] text-[var(--rf-text-dim)]">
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
          <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
            {t("No wildcard files found in wildcards folder.")}
          </p>
        )}
      </CollapsibleSection>
    </div>
  );
};
