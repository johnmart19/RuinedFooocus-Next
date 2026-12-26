import { memo, useEffect, useMemo, useState } from "react";
import { apiFetch, mediaUrl, uploadMedia } from "@/api/client";
import type { BootstrapPayload, InstalledModelItem, ModelConfigPayload } from "@/api/types";
import { ImagePromptToolsPanel } from "@/components/workspace/ImagePromptToolsPanel";
import { InspectorConditioningTab } from "@/components/workspace/InspectorConditioningTab";
import { InspectorMainTab } from "@/components/workspace/InspectorMainTab";
import { InspectorModelsTab } from "@/components/workspace/InspectorModelsTab";
import { SavedSettingsNotice } from "@/components/workspace/SavedSettingsNotice";
import { splitExpert } from "@/components/workspace/expertOptions";
import {
  CONDITIONING_FIELDS,
  NEGATIVE_EMBEDDING_RE,
  embeddingStem,
  insertEmbeddingToken,
  removeSessionToken,
  type EmbeddingTargetChoice,
  type InspectorTab,
} from "@/components/workspace/inspectorHelpers";
import { useToolDownloads } from "@/hooks/useToolDownloads";
import { useI18n } from "@/i18n/useI18n";
import { GUIDES, activeGuide } from "@/lib/controlGuides";
import { hasWords } from "@/lib/hasWords";
import { startersFor, type Purpose, type Starters } from "@/lib/purposes";
import { loraMatchesFamily } from "@/lib/resourceHelpers";
import { REVEAL_FIELD } from "@/lib/revealField";
import { savedExtras } from "@/lib/savedDefaults";
import { onSegmentedKeyDown } from "@/lib/segmented";
import { downloadLabel } from "@/lib/toolDownloads";
import {
  hasImageModel,
  activeReader,
  countSectionOverrides,
  generateModels,
  readsReferences,
  setTemplateOptionValue,
  shownOptions,
  turboIsOn,
  withoutCfg,
  type DerivedCapabilities,
  type WorkspaceDraft,
} from "@/lib/workspaceCapabilities";
import { useAppStore } from "@/stores/useAppStore";

/** Settings of a picture. Memoized: a running job's progress draws the page many times a
 * second. */
export const ImageInspector = memo(function ImageInspector({
  bootstrap,
  config,
  caps,
  draft,
  lastSeed,
  onUpdateDraft,
  onSelectCheckpoint,
  onConfigUpdated,
  onRetryRoute,
  shownImage,
  onResetSection,
}: {
  bootstrap: BootstrapPayload | null;
  config: ModelConfigPayload | null;
  caps: DerivedCapabilities;
  draft: WorkspaceDraft;
  /** Seed of the last completed job's first picture, for "use last seed". */
  lastSeed: number | null;
  onUpdateDraft: (
    patch: Partial<WorkspaceDraft> | ((prev: WorkspaceDraft) => WorkspaceDraft),
  ) => void;
  onSelectCheckpoint: (ckpt: string) => void;
  onConfigUpdated: (cfg: ModelConfigPayload) => void;
  /** Asks again which workflow Automatic runs, after it failed. */
  onRetryRoute?: () => void;
  /** Server path of the picture on the stage. */
  shownImage?: string;
  onResetSection: (section: string) => void;
}) {
  const { t } = useI18n();
  // Workflow settings that apply now: a turbo-only setting shows with Turbo on, the
  // other side's with it off, a choice's own input with that choice.
  const templateRead = activeReader(
    [...caps.primaryTemplateOptions, ...caps.advancedTemplateOptions],
    draft.templateValues,
  );
  const { common: primaryOptions, expert } = splitExpert(
    shownOptions(caps.primaryTemplateOptions, templateRead),
  );
  const advancedOptions = [...expert, ...shownOptions(caps.advancedTemplateOptions, templateRead)];
  const pushToast = useAppStore((s) => s.pushToast);

  const [tab, setInspectorTab] = useState<InspectorTab>("main");
  // "Go to the missing input": switch to the tab that holds the field.
  useEffect(() => {
    const show = (event: Event) => {
      const field = String((event as CustomEvent).detail);
      setInspectorTab(CONDITIONING_FIELDS.includes(field) ? "conditioning" : "main");
    };
    window.addEventListener(REVEAL_FIELD, show);
    return () => window.removeEventListener(REVEAL_FIELD, show);
  }, []);
  const [modelsSubTab, setModelsSubTab] = useState<
    "models" | "loras" | "embeddings" | "components"
  >("models");
  const [modelSearch, setModelSearch] = useState("");
  const [styleSearch, setStyleSearch] = useState("");
  const [styleViewMode, setStyleViewMode] = useState<"cards" | "compact">("cards");
  const [styleCatalog, setStyleCatalog] = useState<
    Record<string, { name: string; label: string; category: string; preview_url: string }>
  >({});
  const [componentDownloadPending, setComponentDownloadPending] = useState(false);
  const [resourceView, setResourceView] = useState<"cards" | "compact">(() => {
    const saved = localStorage.getItem("rf_resource_view");
    return saved === "list" || saved === "compact" ? "compact" : "cards";
  });
  const cardView = resourceView === "cards";
  const setViewMode = (next: "cards" | "compact") => {
    localStorage.setItem("rf_resource_view", next);
    setResourceView(next);
  };
  const resourceGrid = cardView ? "grid grid-cols-2 gap-2 items-stretch" : "flex flex-col gap-1.5";
  // Only LoRAs that fit the selected model, read from the files by the server; read again
  // when LoRAs were added or removed.
  const loraCount = bootstrap?.loras?.length;
  const [matchingLoras, setMatchingLoras] = useState(true);
  const [loraFit, setLoraFit] = useState<{
    checkpoint: string;
    loras: Record<string, string>;
  } | null>(null);
  useEffect(() => {
    if (!draft.checkpoint) return;
    let live = true;
    apiFetch<{ loras: Record<string, string> }>(
      `/api/v1/models/loras/fit?checkpoint=${encodeURIComponent(draft.checkpoint)}`,
    )
      .then((res) => live && setLoraFit({ checkpoint: draft.checkpoint, loras: res.loras || {} }))
      .catch(() => live && setLoraFit(null));
    return () => {
      live = false;
    };
  }, [draft.checkpoint, loraCount]);
  const fitFor = (name: string) =>
    loraFit && loraFit.checkpoint === draft.checkpoint ? loraFit.loras[name] : undefined;
  const [loraSearch, setLoraSearch] = useState("");
  const [embeddingSearch, setEmbeddingSearch] = useState("");
  const [embeddingTargets, setEmbeddingTargets] = useState<Record<string, EmbeddingTargetChoice>>(
    {},
  );
  const [sessionEmbeddings, setSessionEmbeddings] = useState<
    Record<string, { target: "positive" | "negative"; token: string }>
  >({});

  useEffect(() => {
    if (!bootstrap) return;
    apiFetch<{
      styles: Array<{ name: string; label: string; category: string; preview_url: string }>;
    }>("/api/v1/prompting/styles")
      .then((res) => {
        const next: Record<
          string,
          { name: string; label: string; category: string; preview_url: string }
        > = {};
        for (const item of res.styles || []) next[item.name] = item;
        setStyleCatalog(next);
      })
      .catch(() => {});
  }, [bootstrap]);

  const activeConfig =
    !caps.isConfigStale && config?.checkpoint === draft.checkpoint ? config : null;
  const models = generateModels(bootstrap?.checkpoints, "images", "comfyui");
  // Without any image model: a few to start with, that this card holds. With one, the list
  // of models says more than a button "Photo", which could load one far too large.
  const [starters, setStarters] = useState<Starters | null>(null);
  const [startersFailed, setStartersFailed] = useState(false);
  const [offer, setOffer] = useState<Purpose | null>(null);
  const isGuest = Boolean(bootstrap?.health?.guest);
  const lacksModel = Boolean(bootstrap) && !hasImageModel(bootstrap!.checkpoints);
  useEffect(() => {
    if (!lacksModel || isGuest) return;
    apiFetch<Starters>("/api/v1/models/starters")
      .then(setStarters)
      .catch(() => setStartersFailed(true)); // Only an offer: the Models page has them all.
  }, [lacksModel, isGuest]);
  const purposes = lacksModel && starters ? startersFor(starters) : [];
  const counts = countSectionOverrides(draft, activeConfig);

  const resolutions = activeConfig?.resolutions || bootstrap?.resolutions || [];
  const hiresChoices = activeConfig?.hires_upscalers || bootstrap?.hires_upscalers || ["Latent"];
  // A component still to download: its published size (what the download takes).
  const componentBytes = (row: Record<string, unknown>) =>
    Number(row.published_bytes || row.bytes || 0);
  const missingComponentBytes = (activeConfig?.components?.rows || [])
    .filter((row) => row.download_available === true && Boolean(row.location))
    .reduce((sum, row) => sum + componentBytes(row), 0);
  // ControlNet files not on disk: a preset or recipe that needs one shows its size.
  const tools = useToolDownloads();
  // Only ControlNets made for this model's family (SDXL, Flux, Qwen-Image...).
  const controlFamily = activeConfig?.control_family || (activeConfig?.is_sdxl ? "SDXL" : null);
  const controlDownloads = controlFamily
    ? tools.controlnet?.filter((r) => (r.families || []).includes(controlFamily))
    : undefined;
  // The file a recipe needs (the family's union, Qwen's inpaint) and its size.
  const recipeCost = (recipe: string, name: string) => {
    const row = controlDownloads?.find((r) => r.recipe === recipe);
    return row ? downloadLabel({ ...row, label: name }, t) : name;
  };
  const controlCost = (key: string, name: string) => {
    const row = controlDownloads?.find((r) => r.key === key);
    return row ? downloadLabel({ ...row, label: name }, t) : name;
  };
  // An upscaler not on disk shows its size: it downloads when it is first used.
  const upscalerOption = (name: string) => {
    const cost = bootstrap?.upscaler_downloads?.[name];
    return {
      value: name,
      label: cost ? downloadLabel({ label: name, bytes: cost.bytes }, t) : name,
    };
  };
  const cfgModes = activeConfig?.family_flags?.cfg_guidance_modes || ["Off"];
  const guides = GUIDES.filter(({ kind }) => activeConfig?.control_guides?.[kind]);
  const guide = activeGuide(draft, activeConfig);
  const controlRecipes = (activeConfig?.control_recipes || []).filter(
    (recipe) => recipe !== "alimama-inpaint",
  );
  // Without a workflow that looks at them, reference images only stop Generate.
  const canReference = !activeConfig || readsReferences(activeConfig);
  const guidanceFieldList = activeConfig?.guidance_fields || [];
  // PAG and FreeU change blocks only SDXL has.
  const turbo = turboIsOn(
    [...caps.primaryTemplateOptions, ...caps.advancedTemplateOptions],
    draft.templateValues,
  );
  const isUnet = Boolean(activeConfig?.is_sdxl);
  // The methods change how CFG is applied; at CFG 1 there is none.
  const showsCfgModes =
    caps.supportsUsesCfg && cfgModes.length > 1 && !withoutCfg(activeConfig) && !turbo;
  const hasExpert =
    showsCfgModes ||
    caps.supportsSamplingShift ||
    caps.supportsTiledVae ||
    caps.isLcmSampler ||
    isUnet ||
    guidanceFieldList.some((field) => field.group === "model");
  const outputFormats = activeConfig?.output_formats || {
    png: { bit_depths: ["8-bit"], color_spaces: ["sRGB"] },
  };
  const outputFormatOptions = outputFormats[draft.outputFormat];
  // A style's readable name ("Anime" for "Style: sai-anime") in the UI language.
  const styleName = (style: string) =>
    t(
      styleCatalog[style]?.label ||
        (style.includes(": ") ? style.split(": ").slice(1).join(": ") : style),
    );
  const groupedStyles = useMemo(() => {
    const groups: Record<string, string[]> = {};
    for (const style of bootstrap?.styles || []) {
      if (style === "None") continue; // Choosing nothing says that.
      // Found by its id or by the name shown for it.
      if (!hasWords(styleSearch, style, styleName(style))) continue;
      const [cat] = style.includes(": ") ? style.split(": ", 1) : ["General"];
      (groups[cat] ||= []).push(style);
    }
    return groups;
    // styleName follows the catalogue and the language.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bootstrap?.styles, styleSearch, styleCatalog, t]);

  // Pictures, readable names, families and trigger words of installed models, LoRAs
  // and embeddings, as the Models page lists them; loaded when the tab opens, and again
  // once the page's data was read again (a finished download).
  const [installedInfo, setInstalledInfo] = useState<Record<string, InstalledModelItem> | null>(
    null,
  );
  const [infoSource, setInfoSource] = useState<BootstrapPayload | null>(null);
  useEffect(() => {
    if (tab !== "models" || !bootstrap || infoSource === bootstrap) return;
    let cancelled = false;
    apiFetch<{ items: InstalledModelItem[] }>("/api/v1/models/installed?kind=all&q=")
      .then((res) => {
        if (cancelled) return;
        setInfoSource(bootstrap);
        setInstalledInfo(
          Object.fromEntries((res.items || []).map((item) => [`${item.kind}:${item.name}`, item])),
        );
      })
      // Without it the lists show file names; the tab asks again when it is next opened.
      .catch(() => !cancelled && setInstalledInfo((known) => known ?? {}));
    return () => {
      cancelled = true;
    };
  }, [tab, bootstrap, infoSource]);
  const loraInfo = useMemo(
    () =>
      Object.fromEntries(
        Object.entries(installedInfo || {})
          .filter(([key]) => key.startsWith("loras:"))
          .map(([key, item]) => [key.slice(6), item]),
      ) as Record<string, InstalledModelItem>,
    [installedInfo],
  );
  const infoFor = (kind: string, name: string) => installedInfo?.[`${kind}:${name}`];

  const currentFamily = activeConfig?.family || "";
  const filteredLoras = useMemo(() => {
    return (bootstrap?.loras || [])
      .filter((name) => {
        if (!matchingLoras) return true;
        const fit = fitFor(name);
        // Read from the files: fitting and not-checked LoRAs; the family otherwise.
        if (fit === "fits" || fit === "no") return fit === "fits";
        // Not readable from its layers: hidden when it names another family.
        if (fit && !loraInfo[name]?.family) return true;
        return loraMatchesFamily(loraInfo[name]?.family, currentFamily);
      })
      .sort((a, b) => Number(fitFor(a) === "unknown") - Number(fitFor(b) === "unknown"))
      .filter((l) => {
        const info = loraInfo?.[l];
        const words = info?.trigger_words ?? [];
        return hasWords(loraSearch, l, info?.display_name, info?.civitai_name, ...words);
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bootstrap?.loras, loraSearch, loraInfo, matchingLoras, currentFamily, loraFit]);

  const search = {
    models: { value: modelSearch, set: setModelSearch, hint: t("Search models...") },
    loras: { value: loraSearch, set: setLoraSearch, hint: t("Search LoRAs...") },
    embeddings: {
      value: embeddingSearch,
      set: setEmbeddingSearch,
      hint: t("Search embeddings..."),
    },
  }[modelsSubTab === "components" ? "models" : modelsSubTab];

  const filteredEmbeddings = useMemo(() => {
    return (bootstrap?.embeddings || []).filter((name) => hasWords(embeddingSearch, name));
  }, [bootstrap?.embeddings, embeddingSearch]);

  // Several values may change at once (Done in the editor): each reads the newest draft.
  const setOption = (opt: Parameters<typeof setTemplateOptionValue>[1], value: unknown) =>
    onUpdateDraft((d) => ({
      ...d,
      templateValues: setTemplateOptionValue(d.templateValues, opt, value),
    }));

  const setGuidance = (key: string, value: unknown) =>
    onUpdateDraft((d) => ({ ...d, guidanceValues: { ...d.guidanceValues, [key]: value } }));

  const applyRecommendedSize = (cfg: ModelConfigPayload | null) => {
    if (!cfg?.recommendedResolution) return;
    onUpdateDraft({
      aspectRatio: cfg.recommendedResolution,
      width: cfg.recommendedSize?.[0] ?? draft.width,
      height: cfg.recommendedSize?.[1] ?? draft.height,
    });
  };

  const activateEmbedding = (name: string) => {
    const token = embeddingStem(name);
    const choice = embeddingTargets[name] ?? "auto";
    const target: "positive" | "negative" =
      choice === "positive" || choice === "negative"
        ? choice
        : NEGATIVE_EMBEDDING_RE.test(token)
          ? "negative"
          : "positive";
    const prev = sessionEmbeddings[name];
    if (target === "negative" && !caps.supportsNegative) {
      pushToast("info", t("This model reads no negative prompt, so this would change nothing."));
      return;
    }
    onUpdateDraft((d) => {
      let nextPos = d.prompt;
      let nextNeg = d.negativePrompt;
      if (prev) {
        if (prev.target === "positive") nextPos = removeSessionToken(nextPos, prev.token);
        else nextNeg = removeSessionToken(nextNeg, prev.token);
      }
      if (target === "positive") nextPos = insertEmbeddingToken(nextPos, token);
      else nextNeg = insertEmbeddingToken(nextNeg, token);
      return { ...d, prompt: nextPos, negativePrompt: nextNeg };
    });
    setSessionEmbeddings((cur) => ({ ...cur, [name]: { target, token } }));
  };

  const removeEmbedding = (name: string) => {
    const entry = sessionEmbeddings[name];
    if (!entry) return;
    onUpdateDraft((d) => ({
      ...d,
      prompt: entry.target === "positive" ? removeSessionToken(d.prompt, entry.token) : d.prompt,
      negativePrompt:
        entry.target === "negative"
          ? removeSessionToken(d.negativePrompt, entry.token)
          : d.negativePrompt,
    }));
    setSessionEmbeddings((cur) => {
      const next = { ...cur };
      delete next[name];
      return next;
    });
  };

  const bakeStyles = async () => {
    try {
      const baked = await apiFetch<{ prompt: string; negative_prompt: string }>(
        "/api/v1/prompting/styles/bake",
        {
          method: "POST",
          body: JSON.stringify({
            prompt: draft.prompt,
            negative_prompt: draft.negativePrompt,
            styles: draft.selectedStyles,
          }),
        },
      );
      onUpdateDraft({
        prompt: baked.prompt,
        negativePrompt: baked.negative_prompt,
        selectedStyles: [],
      });
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  const addReferences = async (files: File[]) => {
    try {
      for (const file of files) {
        const up = await uploadMedia(file);
        onUpdateDraft((d) => ({
          ...d,
          referenceImages: [...d.referenceImages, { path: up.path, url: mediaUrl(up.url) }],
        }));
      }
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Upload failed"));
    }
  };

  const handleSaveDefaults = async () => {
    try {
      await apiFetch("/api/v1/generation/defaults", {
        method: "PUT",
        body: JSON.stringify({
          values: {
            base_model: draft.checkpoint,
            performance: draft.performancePreset,
            custom_width: draft.width,
            custom_height: draft.height,
            resolution_own: !draft.followSize,
            image_number: draft.imageNumber,
            seed_random: draft.randomSeed,
            seed: draft.seed,
            auto_negative_prompt: draft.autoNegative,
            output_format: draft.outputFormat,
            output_bit_depth: draft.outputBitDepth || undefined,
            output_color_space: draft.outputColorSpace || undefined,
            style: draft.selectedStyles,
            ...savedExtras(draft),
            // The API and Chat read these five.
            ...Object.fromEntries(
              [0, 1, 2, 3, 4].flatMap((slot) => {
                const lora = draft.selectedLoras[slot];
                return [
                  [`lora_${slot + 1}_model`, lora?.name || "None"],
                  [`lora_${slot + 1}_weight`, lora?.strength ?? 0.5],
                ];
              }),
            ),
          },
        }),
      });
      pushToast("success", t("Saved current defaults."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Save failed."));
    }
  };

  return (
    <div className="flex-1 min-h-0 flex flex-col">
      {/* Inspector Tab Bar */}
      <div className="px-3 pt-2.5 pb-1.5 shrink-0 overflow-x-auto border-b border-[var(--rf-border)]/60">
        <div
          className="rf-segmented rf-segmented-fill"
          role="tablist"
          aria-label={t("Settings")}
          onKeyDown={onSegmentedKeyDown}
        >
          {(
            [
              ["main", t("Main"), 0],
              ["models", t("Models"), counts.models],
              ["conditioning", t("From image"), counts.conditioning],
              ["prompt", t("Prompt tools"), 0],
            ] as Array<[InspectorTab, string, number]>
          )
            // Those tools use the owner's chat and tagging models.
            .filter(([id]) => !(isGuest && id === "prompt"))
            .map(([id, label, count]) => (
              <button
                key={id}
                type="button"
                onClick={() => setInspectorTab(id)}
                role="tab"
                aria-selected={tab === id}
                tabIndex={tab === id ? 0 : -1}
                title={label}
                data-active={tab === id ? "true" : "false"}
                className="rf-segmented-btn whitespace-nowrap gap-1"
              >
                <span>{label}</span>
                {count > 0 && (
                  <span className="ml-1 px-1 rounded-full bg-[var(--rf-accent-soft)] text-[var(--rf-accent-text)] text-xs">
                    {count}
                  </span>
                )}
              </button>
            ))}
        </div>
      </div>

      <div className="flex-1 min-h-0 overflow-y-auto p-4 space-y-5">
        {(tab === "main" || (tab === "models" && ((draft.savedSettings?.mode ?? 7) & 4) > 0)) && (
          <SavedSettingsNotice
            value={draft.savedSettings}
            onStop={() => onUpdateDraft({ savedSettings: null })}
          />
        )}
        {tab === "main" && (
          <InspectorMainTab
            bootstrap={bootstrap}
            activeConfig={activeConfig}
            caps={caps}
            draft={draft}
            lastSeed={lastSeed}
            isGuest={isGuest}
            models={models}
            purposes={purposes}
            loadingStarters={lacksModel && !isGuest && !starters && !startersFailed}
            starters={starters}
            offer={offer}
            setOffer={setOffer}
            counts={counts}
            resolutions={resolutions}
            hiresChoices={hiresChoices}
            cfgModes={cfgModes}
            guidanceFieldList={guidanceFieldList}
            turbo={turbo}
            isUnet={isUnet}
            showsCfgModes={showsCfgModes}
            hasExpert={hasExpert}
            outputFormats={outputFormats}
            outputFormatOptions={outputFormatOptions}
            primaryOptions={primaryOptions}
            advancedOptions={advancedOptions}
            styleSearch={styleSearch}
            setStyleSearch={setStyleSearch}
            styleViewMode={styleViewMode}
            setStyleViewMode={setStyleViewMode}
            styleCatalog={styleCatalog}
            styleName={styleName}
            groupedStyles={groupedStyles}
            upscalerOption={upscalerOption}
            onUpdateDraft={onUpdateDraft}
            onSelectCheckpoint={onSelectCheckpoint}
            onConfigUpdated={onConfigUpdated}
            onRetryRoute={onRetryRoute}
            onOpenLoras={() => {
              setModelsSubTab("loras");
              setInspectorTab("models");
            }}
            onResetSection={onResetSection}
            setOption={setOption}
            setGuidance={setGuidance}
            applyRecommendedSize={applyRecommendedSize}
            bakeStyles={bakeStyles}
            handleSaveDefaults={handleSaveDefaults}
          />
        )}

        {tab === "models" && (
          <InspectorModelsTab
            bootstrap={bootstrap}
            activeConfig={activeConfig}
            turbo={turbo}
            caps={caps}
            draft={draft}
            models={models}
            modelsSubTab={modelsSubTab}
            setModelsSubTab={setModelsSubTab}
            modelSearch={modelSearch}
            search={search}
            resourceView={resourceView}
            cardView={cardView}
            resourceGrid={resourceGrid}
            setViewMode={setViewMode}
            matchingLoras={matchingLoras}
            setMatchingLoras={setMatchingLoras}
            installedInfo={installedInfo}
            loraInfo={loraInfo}
            infoFor={infoFor}
            fitFor={fitFor}
            filteredLoras={filteredLoras}
            filteredEmbeddings={filteredEmbeddings}
            embeddingTargets={embeddingTargets}
            setEmbeddingTargets={setEmbeddingTargets}
            sessionEmbeddings={sessionEmbeddings}
            activateEmbedding={activateEmbedding}
            removeEmbedding={removeEmbedding}
            componentDownloadPending={componentDownloadPending}
            setComponentDownloadPending={setComponentDownloadPending}
            missingComponentBytes={missingComponentBytes}
            tools={tools}
            onUpdateDraft={onUpdateDraft}
            onSelectCheckpoint={onSelectCheckpoint}
            onConfigUpdated={onConfigUpdated}
          />
        )}

        {tab === "conditioning" && (
          <InspectorConditioningTab
            activeConfig={activeConfig}
            caps={caps}
            draft={draft}
            isGuest={isGuest}
            canReference={canReference}
            guides={guides}
            guide={guide}
            controlRecipes={controlRecipes}
            controlDownloads={controlDownloads}
            tools={tools}
            controlCost={controlCost}
            recipeCost={recipeCost}
            addReferences={addReferences}
            onUpdateDraft={onUpdateDraft}
            onResetSection={onResetSection}
          />
        )}

        {tab === "prompt" && (
          <ImagePromptToolsPanel
            prompt={draft.prompt}
            checkpoint={draft.checkpoint}
            config={activeConfig}
            shownImage={shownImage}
            randomPrompt={draft.randomPrompt}
            onRandomPrompt={(randomPrompt) => onUpdateDraft({ randomPrompt })}
            onPrompt={(next) =>
              onUpdateDraft((d) => ({
                ...d,
                prompt: typeof next === "function" ? next(d.prompt) : next,
              }))
            }
          />
        )}
      </div>
    </div>
  );
});
