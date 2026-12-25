import {
  GUIDES,
  activeGuide,
  chosenGuide,
  listedControlModel,
  pickGuide,
} from "@/lib/controlGuides";
import { hasWords } from "@/lib/hasWords";
import { LATENT_DENOISE, UPSCALER_DENOISE, hiresStart, withHiresUpscaler } from "@/lib/hiresStart";
import { LORA_KEYWORDS, withLoras } from "@/lib/draftLoras";
import React, { useEffect, useMemo, useState } from "react";
import { Boxes, ImagePlus, Layers, RotateCcw, Save, Search, X, Download } from "lucide-react";
import { StarterOffer } from "@/components/workspace/StarterOffer";
import {
  BANNER_SIZE,
  PURPOSES,
  offeredPurposes,
  type Purpose,
  type Starters,
} from "@/lib/purposes";
import { apiFetch, mediaUrl, pickFile, uploadMedia } from "@/api/client";
import type { BootstrapPayload, InstalledModelItem, ModelConfigPayload } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { downloadLabel } from "@/lib/toolDownloads";
import { familyLabel } from "@/lib/familyLabel";
import { formatSize } from "@/lib/formatSize";
import { ToolModelSelect } from "@/components/editor/ToolModelSelect";
import { ComponentSlots } from "@/components/create/ComponentSlots";
import { useToolDownloads } from "@/hooks/useToolDownloads";
import { ControlOptions } from "@/components/create/ControlOptions";
import { GuidanceFields } from "@/components/create/GuidanceFields";
import { LayeredPanel } from "@/components/create/LayeredPanel";
import { savedExtras } from "@/lib/savedDefaults";
import { SavedSettingsNotice } from "@/components/workspace/SavedSettingsNotice";
import { SavedSettingsPanel } from "@/components/create/SavedSettingsPanel";
import { ScheduledLoraPanel } from "@/components/create/ScheduledLoraPanel";
import { OptionGroups } from "@/components/templates/OptionGroups";
import { TemplateOptionField } from "@/components/templates/TemplateOptionField";
import { OptionList } from "@/components/templates/OptionList";
import { RouteStatus } from "@/components/workspace/RouteStatus";
import { useWorkspaceStore } from "@/stores/useWorkspaceStore";
import { Badge } from "@/components/ui/Badge";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { IconButton } from "@/components/ui/IconButton";
import { MediaDropZone } from "@/components/ui/MediaDropZone";
import { SliderNumberField } from "@/components/ui/SliderNumberField";
import { ViewToggle } from "@/components/ui/ViewToggle";
import { ChosenLoras, STARTING_STRENGTH } from "@/components/workspace/ChosenLoras";
import { splitExpert } from "@/components/workspace/expertOptions";
import { SavedSizeRow } from "@/components/workspace/SavedSizeRow";
import { ImagePromptToolsPanel } from "@/components/workspace/ImagePromptToolsPanel";
import { SamplingPanel } from "@/components/workspace/SamplingPanel";
import { SeedField } from "@/components/workspace/SeedField";
import { SettingsList } from "@/components/workspace/SettingsList";
import { SizeFields } from "@/components/workspace/SizeFields";
import { WorkflowPicker } from "@/components/workspace/WorkflowPicker";
import { useI18n } from "@/i18n/useI18n";
import {
  activeReader,
  countSectionOverrides,
  generateModels,
  shownOptions,
  getTemplateOptionValue,
  turboIsOn,
  optionId,
  setTemplateOptionValue,
  draftValueOf,
  type DerivedCapabilities,
  type WorkspaceDraft,
  keptAt,
  readsReferences,
  withoutCfg,
  NO_REFERENCES,
} from "@/lib/workspaceCapabilities";
import { useAppStore } from "@/stores/useAppStore";
import { onSegmentedKeyDown } from "@/lib/segmented";
import { REVEAL_FIELD } from "@/lib/revealField";
import { loraMatchesFamily } from "@/lib/resourceHelpers";

const CONDITIONING_FIELDS = ["refAdapterImg", "gligenBoxes", "workflowInputs"];

type InspectorTab = "main" | "models" | "conditioning" | "prompt";
/** The style that adds the chosen LoRAs' trigger words (style_catalog.py). */

const CFG_LABELS: Record<string, string> = {
  "CFG-Zero*": "Cleaner first steps (CFG-Zero*)",
  TCFG: "Softer negative prompt (TCFG)",
  Mahiro: "Closer to the prompt (Mahiro)",
  APG: "Less harsh colors (APG)",
  FreSca: "Finer detail (FreSca)",
  RescaleCFG: "Less burnt at a high CFG (RescaleCFG)",
};

const ADAPTERS: Record<string, string> = {
  none: "Off",
  photomaker: "Keep a person's face (PhotoMaker)",
  redux: "Follow a picture's look (Redux)",
};

type EmbeddingTargetChoice = "auto" | "positive" | "negative";

const NEGATIVE_EMBEDDING_RE =
  /^(?:(?:lazyneg|lazyhand|lazydn|easynegative|bad[-_]?prompt|bad[-_]?hands?|badhandv4|negative[-_]?hands?|neg[-_]?hands?|verybadimagenegative|negative|neg|unaesthetic)(?:[-_]?v?\d+(?:\.\d+)?)?|ng_deepnegative_v1_75t)$/i;

const escapeRegExp = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

const embeddingStem = (name: string) =>
  name
    .split(/[\\/]/)
    .pop()
    ?.replace(/\.[^/.]+$/, "") || name;

const removeSessionToken = (text: string, token: string): string => {
  const esc = escapeRegExp(token);
  return text
    .replace(new RegExp(`^\\s*${esc}(?:\\s*,\\s*|\\s+|$)`), "")
    .replace(new RegExp(`,\\s*${esc}(?=\\s*,|\\s*$)`), "")
    .trim();
};

const insertEmbeddingToken = (text: string, token: string): string => {
  const esc = escapeRegExp(token);
  if (new RegExp(`(?:^|[,\\s])${esc}(?:$|[,\\s])`).test(text)) return text;
  return text.trim() ? `${token}, ${text}` : token;
};

export const ImageInspector: React.FC<{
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
}> = ({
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
}) => {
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
  const toggleOffline = useAppStore((s) => s.toggleOffline);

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
  // Only LoRAs that fit the selected model, read from the files by the server.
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
  }, [draft.checkpoint]);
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
  // Purposes without an installed model offer one to download; guests can't download.
  const [starters, setStarters] = useState<Starters | null>(null);
  const [offer, setOffer] = useState<Purpose | null>(null);
  const installedPurposes = offeredPurposes(bootstrap?.models_by_purpose);
  const purposes = starters ? PURPOSES : installedPurposes;
  const isGuest = Boolean(bootstrap?.health?.guest);
  const lacksPurpose = Boolean(bootstrap) && installedPurposes.length < PURPOSES.length;
  useEffect(() => {
    if (!lacksPurpose || isGuest) return;
    apiFetch<Starters>("/api/v1/models/starters")
      .then(setStarters)
      .catch(() => {}); // Only an offer: the installed models still work.
  }, [lacksPurpose, isGuest, installedPurposes.length]);
  const chosenPurpose = purposes.find(
    (purpose) => draft.checkpoint === bootstrap?.models_by_purpose?.[purpose.id],
  );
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

  // Each LoRA's picture, readable name and trigger words, as the Models page lists
  // them; loaded the first time the LoRA tab opens.
  // Pictures, readable names, families and trigger words of installed models, LoRAs
  // and embeddings, as the Models page lists them; loaded when the tab first opens.
  const [installedInfo, setInstalledInfo] = useState<Record<string, InstalledModelItem> | null>(
    null,
  );
  useEffect(() => {
    if (tab !== "models" || installedInfo) return;
    let cancelled = false;
    apiFetch<{ items: InstalledModelItem[] }>("/api/v1/models/installed?kind=all&q=")
      .then((res) => {
        if (!cancelled)
          setInstalledInfo(
            Object.fromEntries(
              (res.items || []).map((item) => [`${item.kind}:${item.name}`, item]),
            ),
          );
      })
      .catch(() => !cancelled && setInstalledInfo({}));
    return () => {
      cancelled = true;
    };
  }, [tab, installedInfo]);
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
          <>
            {/* Model & Workflow */}
            <div className="space-y-2" data-rf-field="checkpoint config">
              <div className="flex items-center justify-between gap-2">
                <h3 className="rf-heading flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
                  <span className="truncate">{t("Image model")}</span>
                  {activeConfig?.family && activeConfig.family !== "Unknown" && (
                    <Badge>{familyLabel(activeConfig.family)}</Badge>
                  )}
                </h3>
                {bootstrap && !isGuest && (
                  <button
                    type="button"
                    onClick={() => useAppStore.getState().openModels("images", true)}
                    title={t("Every model ComfyUI offers for this, with its size, to download")}
                    className="flex min-h-6 shrink-0 cursor-pointer items-center gap-1 text-xs text-[var(--rf-accent-text)] hover:underline"
                  >
                    <Boxes className="h-3 w-3" />
                    {models.length === 0 ? t("Find a model") : t("More models")}
                  </button>
                )}
              </div>
              {purposes.length > 1 && (
                <div className="space-y-1">
                  <div className="grid grid-cols-4 gap-1.5">
                    {purposes.map((purpose) => {
                      const chosen =
                        draft.checkpoint === bootstrap?.models_by_purpose?.[purpose.id];
                      return (
                        <button
                          key={purpose.id}
                          type="button"
                          aria-pressed={chosen}
                          title={t(purpose.hint)}
                          onClick={() => {
                            if (!bootstrap?.models_by_purpose?.[purpose.id]) {
                              setOffer(offer === purpose.id ? null : purpose.id);
                              return;
                            }
                            setOffer(null);
                            const wide = purpose.id === "text";
                            onUpdateDraft(
                              wide ? { ...BANNER_SIZE, followSize: false } : { followSize: true },
                            );
                            onSelectCheckpoint(bootstrap!.models_by_purpose![purpose.id]!);
                          }}
                          className={`min-h-10 cursor-pointer rounded-lg border px-1.5 py-1 text-[0.8125rem] leading-tight ${
                            chosen
                              ? "border-[var(--rf-accent)] bg-[var(--rf-accent-soft)] font-medium"
                              : "border-[var(--rf-border-strong)] bg-[var(--rf-bg-input)] hover:border-[var(--rf-edge)]"
                          }`}
                        >
                          {t(purpose.label)}
                          {!bootstrap?.models_by_purpose?.[purpose.id] && (
                            <Download className="inline w-3 h-3 ml-1 opacity-70" />
                          )}
                        </button>
                      );
                    })}
                  </div>
                  <p className="rf-hint">
                    {t(
                      chosenPurpose?.hint ??
                        "What should the picture be? One click picks the model.",
                    )}
                  </p>
                  {offer && starters && !bootstrap?.models_by_purpose?.[offer] && (
                    <StarterOffer
                      purpose={offer}
                      starters={starters}
                      onClose={() => setOffer(null)}
                    />
                  )}
                </div>
              )}
              <RfSelect
                ariaLabel={t("Image model")}
                value={draft.checkpoint}
                onChange={onSelectCheckpoint}
                searchable
                placeholder={
                  !bootstrap || models.length ? t("Loading...") : t("No image models installed")
                }
                options={
                  models.length === 0
                    ? [
                        {
                          value: "",
                          label: bootstrap ? t("No image models installed") : t("Loading..."),
                        },
                      ]
                    : models.map((c) => ({ value: c.value, label: c.label }))
                }
                className="w-full"
              />
              {(activeConfig?.first_use?.files.length ?? 0) > 0 && (
                // A new install's default (or any model not downloaded yet): say what
                // Generate fetches before it runs, and what it needs.
                <p className="rf-hint">
                  {[
                    activeConfig?.first_use?.missing_bytes != null
                      ? t("Generate first downloads {count} files ({size}).", {
                          count: activeConfig.first_use.files.length,
                          size: formatSize(activeConfig.first_use.missing_bytes),
                        })
                      : t("Generate first downloads {count} files.", {
                          count: activeConfig?.first_use?.files.length ?? 0,
                        }),
                    activeConfig?.first_use?.vram_bytes != null
                      ? t("Needs about {size} of GPU memory.", {
                          size: formatSize(activeConfig.first_use.vram_bytes),
                        })
                      : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}{" "}
                  {bootstrap?.health?.offline && (
                    <button
                      type="button"
                      onClick={() => void toggleOffline()}
                      className="min-h-6 cursor-pointer text-[var(--rf-accent-text)] hover:underline"
                    >
                      {t("Go online")}
                    </button>
                  )}
                </p>
              )}
              {activeConfig?.templates.route_state === "failed" && (
                <RouteStatus
                  state="failed"
                  error={activeConfig.templates.route_error}
                  onRetry={onRetryRoute}
                />
              )}
            </div>

            {caps.supportsLayered && (
              <div data-rf-field="layerSource">
                <LayeredPanel
                  layers={draft.qwenLayerCount}
                  onLayers={(qwenLayerCount) => onUpdateDraft({ qwenLayerCount })}
                  source={draft.layerSource}
                  onSource={(layerSource) => onUpdateDraft({ layerSource })}
                />
              </div>
            )}

            <SizeFields
              aspectRatio={draft.aspectRatio}
              width={draft.width}
              height={draft.height}
              resolutions={resolutions}
              recommended={activeConfig?.recommendedResolution}
              onChange={onUpdateDraft}
            >
              <SavedSizeRow
                family={activeConfig?.family}
                checkpoint={draft.checkpoint}
                selection={draft.aspectRatio}
                width={draft.width}
                height={draft.height}
                saved={activeConfig?.saved_sizes ?? []}
                onLists={(lists, selection) => {
                  // The selection must be in the list at every step, or the size is reset.
                  const pick = () => onUpdateDraft({ aspectRatio: selection, followSize: false });
                  if (selection === "Custom...") pick();
                  if (activeConfig) onConfigUpdated({ ...activeConfig, ...lists });
                  if (selection !== "Custom...") pick();
                }}
              />
              <label className="flex items-center gap-2 text-[0.8125rem] text-[var(--rf-text-muted)] cursor-pointer">
                <input
                  type="checkbox"
                  checked={draft.followSize}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    onUpdateDraft({ followSize: checked });
                    if (checked) applyRecommendedSize(activeConfig);
                  }}
                />
                {t("Use model recommended size")}
              </label>
            </SizeFields>

            {caps.supportsSeamless && (
              <label className="block space-y-1.5">
                <span className="rf-label block">{t("Repeating pattern")}</span>
                <RfSelect
                  size="sm"
                  ariaLabel={t("Repeating pattern")}
                  value={draft.hiresEnabled ? "" : draft.seamless}
                  disabled={draft.hiresEnabled}
                  onChange={(value) => onUpdateDraft({ seamless: value as typeof draft.seamless })}
                  options={[
                    { value: "", label: t("Off") },
                    { value: "both", label: t("All sides") },
                    { value: "x", label: t("Left and right") },
                    { value: "y", label: t("Top and bottom") },
                  ]}
                  className="w-full"
                />
                {(draft.hiresEnabled || draft.seamless) && (
                  <span className="rf-hint block">
                    {draft.hiresEnabled
                      ? t("Not together with Hires Fix.")
                      : t("The edges fit together, for textures and wallpapers.")}
                  </span>
                )}
              </label>
            )}

            <div className="grid grid-cols-2 gap-3">
              <div className="min-w-0 space-y-1.5">
                <span className="rf-label block">{t("Number of images")}</span>
                <input
                  type="number"
                  aria-label={t("Number of images")}
                  data-rf-field="imageNumber"
                  min={0}
                  max={64}
                  value={draft.imageNumber}
                  title={t("0 keeps making images until you press Stop.")}
                  onChange={(e) => {
                    // "2." on the way to 2.5 is no number yet: leave the field alone.
                    if (e.target.validity.badInput) return;
                    onUpdateDraft({
                      imageNumber: Math.max(0, Math.round(Number(e.target.value))),
                    });
                  }}
                  className="rf-input h-8 w-full px-2.5 text-[0.8125rem] tabular-nums"
                />
                {draft.imageNumber === 0 && (
                  <span className="rf-hint block">
                    {t("0 keeps making images until you press Stop.")}
                  </span>
                )}
              </div>
              <SeedField
                seed={draft.seed}
                random={draft.randomSeed}
                lastSeed={lastSeed}
                onChange={onUpdateDraft}
              />
            </div>

            {primaryOptions.length > 0 && (
              // While Automatic's workflow is being worked out (or could not be), the last
              // confirmed settings show but cannot be changed.
              <div
                data-rf-field="templateOptions"
                inert={Boolean(activeConfig?.templates.route_state)}
                className={`space-y-3 transition-opacity ${
                  activeConfig?.templates.route_state ? "opacity-50 delay-500" : ""
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <h3 className="rf-heading">{t("Model options")}</h3>
                  {counts.template > 0 && (
                    <IconButton
                      icon={RotateCcw}
                      label={t("Reset section")}
                      onClick={() => onResetSection("template")}
                    />
                  )}
                </div>
                <OptionList
                  options={primaryOptions}
                  idOf={(opt) => optionId(opt)}
                  value={(opt) => draftValueOf(draft.templateValues, opt)}
                  onChange={(opt, val) =>
                    onUpdateDraft({
                      templateValues: setTemplateOptionValue(
                        useWorkspaceStore.getState().drafts.images.templateValues,
                        opt,
                        val,
                      ),
                    })
                  }
                  source={draft.img2imgUrl || draft.referenceImages[0]?.url || null}
                />
              </div>
            )}

            <SettingsList>
              {/* Styles */}
              <CollapsibleSection
                title={t("Styles")}
                subtitle={draft.selectedStyles.map(styleName).join(", ") || t("None")}
                badgeCount={draft.selectedStyles.length}
                onReset={() => onUpdateDraft({ selectedStyles: [] })}
              >
                <div className="flex items-center gap-2">
                  <div className="relative min-w-0 flex-1">
                    <Search className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 text-[var(--rf-text-dim)]" />
                    <input
                      type="text"
                      value={styleSearch}
                      onChange={(e) => setStyleSearch(e.target.value)}
                      placeholder={t("Search styles...")}
                      aria-label={t("Search styles...")}
                      className="rf-input w-full h-8 pl-8 pr-2.5 text-[0.8125rem]"
                    />
                  </div>
                  <ViewToggle value={styleViewMode} onChange={setStyleViewMode} />
                </div>
                {draft.selectedStyles.length > 0 && (
                  <button
                    type="button"
                    onClick={() => void bakeStyles()}
                    className="min-h-6 cursor-pointer text-xs text-[var(--rf-accent-text)] hover:underline"
                  >
                    {t("Bake into prompt")}
                  </button>
                )}
                <div
                  className={`${styleViewMode === "cards" ? "max-h-96" : "max-h-52"} overflow-y-auto space-y-2 pr-1`}
                >
                  {Object.entries(groupedStyles).map(([cat, list]) => (
                    <div key={cat}>
                      <div className="rf-label mb-1.5">{t(cat)}</div>
                      {styleViewMode === "cards" ? (
                        <div className="grid grid-cols-3 gap-1.5">
                          {list.map((s) => {
                            const active = draft.selectedStyles.includes(s);
                            const info = styleCatalog[s];
                            const short = styleName(s);
                            const preview = info?.preview_url ? mediaUrl(info.preview_url) : "";
                            return (
                              <button
                                key={s}
                                type="button"
                                onClick={() =>
                                  onUpdateDraft({
                                    selectedStyles: active
                                      ? draft.selectedStyles.filter((x) => x !== s)
                                      : [...draft.selectedStyles, s],
                                  })
                                }
                                title={s}
                                className={`rounded-lg overflow-hidden border text-left transition-colors cursor-pointer ${
                                  active
                                    ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-text)]"
                                    : "bg-[var(--rf-bg-input)] border-[var(--rf-border)] text-[var(--rf-text-muted)] hover:border-[var(--rf-border-strong)]"
                                }`}
                              >
                                {preview && (
                                  <div className="aspect-[4/3] w-full bg-[var(--rf-bg-sidebar)] overflow-hidden">
                                    <img
                                      src={preview}
                                      alt={t(short)}
                                      loading="lazy"
                                      onError={(e) => {
                                        e.currentTarget.style.display = "none";
                                      }}
                                      className="w-full h-full object-cover"
                                    />
                                  </div>
                                )}
                                <div className="line-clamp-2 hyphens-auto [overflow-wrap:anywhere] px-1.5 py-1 text-xs font-medium leading-tight">
                                  {t(short)}
                                </div>
                              </button>
                            );
                          })}
                        </div>
                      ) : (
                        <div className="flex flex-wrap gap-1">
                          {list.map((s) => {
                            const active = draft.selectedStyles.includes(s);
                            const short = styleName(s);
                            return (
                              <button
                                key={s}
                                type="button"
                                onClick={() =>
                                  onUpdateDraft({
                                    selectedStyles: active
                                      ? draft.selectedStyles.filter((x) => x !== s)
                                      : [...draft.selectedStyles, s],
                                  })
                                }
                                className={`min-h-7 cursor-pointer rounded-md border px-2 text-xs ${
                                  active
                                    ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent-text)]"
                                    : "bg-[var(--rf-bg-input)] border-[var(--rf-border)] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)]"
                                }`}
                              >
                                {t(short)}
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </CollapsibleSection>

              <CollapsibleSection
                title={t("Upscale")}
                subtitle={draft.upscaler === "Off" ? t("Off") : draft.upscaler}
                badgeCount={counts.upscale}
                onReset={() => onResetSection("upscale")}
              >
                <div className="flex gap-2">
                  <RfSelect
                    size="sm"
                    ariaLabel={t("Upscale factor")}
                    value={draft.upscaleFactor}
                    onChange={(val) => {
                      const allowed = bootstrap?.upscaler_factors?.[val];
                      onUpdateDraft({
                        upscaleFactor: val,
                        upscaler:
                          allowed && draft.upscaler !== "Off" && !allowed.includes(draft.upscaler)
                            ? "Off"
                            : draft.upscaler,
                      });
                    }}
                    options={[
                      { value: "any", label: t("Any factor") },
                      { value: "2", label: "2×" },
                      { value: "4", label: "4×" },
                    ]}
                    className="min-w-[7.5rem] shrink-0"
                  />
                  <RfSelect
                    size="sm"
                    ariaLabel={t("Upscaler")}
                    value={draft.upscaler}
                    onChange={(upscaler) => onUpdateDraft({ upscaler })}
                    options={(bootstrap?.upscalers || ["Off"])
                      .filter(
                        (name) =>
                          name === "Off" ||
                          draft.upscaleFactor === "any" ||
                          (bootstrap?.upscaler_factors?.[draft.upscaleFactor] || []).includes(name),
                      )
                      .map(upscalerOption)}
                    className="flex-1 min-w-0"
                  />
                </div>
                {draft.upscaler !== "Off" && Boolean(draft.img2imgPath) && (
                  <label className="block space-y-1">
                    <span className="rf-label block">{t("Upscale target")}</span>
                    <RfSelect
                      size="sm"
                      value={draft.upscaleTarget}
                      onChange={(upscaleTarget) => onUpdateDraft({ upscaleTarget })}
                      options={[
                        { value: "Generated image", label: t("Generated image") },
                        { value: "Input image only", label: t("Input image only") },
                      ]}
                      className="w-full"
                    />
                  </label>
                )}
              </CollapsibleSection>

              {/* Hires Fix */}
              {caps.supportsHires && (
                <CollapsibleSection
                  title={t("More detail and faces (Hires Fix)")}
                  subtitle={draft.hiresEnabled ? `${draft.hiresScale}×` : undefined}
                  badgeCount={counts.hires}
                  onReset={() => onResetSection("hires")}
                >
                  <label className="flex items-center gap-2 text-[0.8125rem] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={draft.hiresEnabled}
                      onChange={(e) =>
                        onUpdateDraft((d) =>
                          e.target.checked
                            ? {
                                ...d,
                                ...hiresStart(d, hiresChoices, bootstrap?.upscaler_downloads),
                                hiresEnabled: true,
                              }
                            : { ...d, hiresEnabled: false },
                        )
                      }
                    />
                    <span>{t("Enlarge and refine the picture (Hires Fix)")}</span>
                  </label>
                  <label className="flex items-start gap-2 text-[0.8125rem] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={draft.faceDetail}
                      onChange={(e) => onUpdateDraft({ faceDetail: e.target.checked })}
                      className="accent-[var(--rf-accent)] mt-0.5"
                    />
                    <span>
                      {t("Refine faces")}
                      <span className="rf-hint block">
                        {t(
                          "Draws each face again on its own for sharper eyes and lines. Works with or without Hires Fix; takes about half a minute per face.",
                        )}
                      </span>
                    </span>
                  </label>
                  {draft.hiresEnabled && (
                    <>
                      <SliderNumberField
                        label={t("Scale")}
                        unit="×"
                        value={draft.hiresScale}
                        min={1.05}
                        max={4}
                        step={0.05}
                        defaultValue={1.5}
                        onChange={(hiresScale) => onUpdateDraft({ hiresScale })}
                      />
                      <SliderNumberField
                        label={t("Denoise")}
                        value={draft.hiresDenoise}
                        min={0.05}
                        max={1}
                        step={0.05}
                        defaultValue={
                          draft.hiresUpscaler === "Latent" ? LATENT_DENOISE : UPSCALER_DENOISE
                        }
                        onChange={(hiresDenoise) => onUpdateDraft({ hiresDenoise })}
                      />
                      {draft.hiresUpscaler !== "Latent" && (
                        <p className="rf-hint">
                          {t(
                            "0.3 keeps faces and lines as they are; higher values draw them anew.",
                          )}
                        </p>
                      )}
                      {/* Some workflows bring a schedule of their own, and Turbo a few steps. */}
                      {activeConfig?.hires_steps !== false && !turbo && (
                        <SliderNumberField
                          label={t("Steps")}
                          value={draft.hiresSteps}
                          min={1}
                          max={200}
                          step={1}
                          defaultValue={20}
                          onChange={(hiresSteps) => onUpdateDraft({ hiresSteps })}
                        />
                      )}
                      <label className="block space-y-1">
                        <span className="rf-label block">{t("Upscaler")}</span>
                        <RfSelect
                          size="sm"
                          value={draft.hiresUpscaler}
                          onChange={(hiresUpscaler) =>
                            onUpdateDraft((d) => ({ ...d, ...withHiresUpscaler(d, hiresUpscaler) }))
                          }
                          options={hiresChoices.map(upscalerOption)}
                          className="w-full"
                        />
                      </label>
                      <GuidanceFields
                        // Only the latent is enlarged with a method; an upscaler is its own.
                        fields={guidanceFieldList.filter(
                          (field) =>
                            field.key !== "hires_upscale_method" ||
                            draft.hiresUpscaler === "Latent",
                        )}
                        group="hires"
                        values={draft.guidanceValues}
                        onChange={(key, val) =>
                          onUpdateDraft((d) => ({
                            ...d,
                            guidanceValues: { ...d.guidanceValues, [key]: val },
                          }))
                        }
                      />
                    </>
                  )}
                </CollapsibleSection>
              )}

              {advancedOptions.length > 0 && (
                <CollapsibleSection
                  title={t("Advanced model options")}
                  fields={primaryOptions.length ? [] : ["templateOptions"]}
                  badgeCount={primaryOptions.length ? 0 : counts.template}
                  onReset={() => onResetSection("template")}
                >
                  <div
                    inert={Boolean(activeConfig?.templates.route_state)}
                    className={`space-y-3 transition-opacity ${
                      activeConfig?.templates.route_state ? "opacity-50 delay-500" : ""
                    }`}
                  >
                    <OptionGroups
                      options={advancedOptions}
                      render={(opt) => (
                        <TemplateOptionField
                          key={optionId(opt)}
                          option={opt}
                          value={getTemplateOptionValue(draft.templateValues, opt)}
                          onChange={(val) =>
                            onUpdateDraft({
                              templateValues: setTemplateOptionValue(
                                draft.templateValues,
                                opt,
                                val,
                              ),
                            })
                          }
                        />
                      )}
                    />
                  </div>
                </CollapsibleSection>
              )}

              {/* Sampling */}
              <SamplingPanel
                checkpoint={draft.checkpoint}
                config={activeConfig}
                performancePreset={draft.performancePreset}
                workflow={draft.selectedWorkflow}
                turbo={turbo}
                onPerformanceChange={(performancePreset) => onUpdateDraft({ performancePreset })}
                onConfigUpdated={onConfigUpdated}
              />

              {caps.supportsWorkflowTemplates && activeConfig && (
                <WorkflowPicker
                  templates={activeConfig.templates}
                  value={draft.selectedWorkflow}
                  onChange={(selectedWorkflow) => onUpdateDraft({ selectedWorkflow })}
                  onRetry={onRetryRoute}
                />
              )}

              {/* Sampling & Model Guidance (capability-gated) */}
              {hasExpert && (
                <CollapsibleSection
                  title={t("Expert settings")}
                  badgeCount={counts.guidance}
                  onReset={() => onResetSection("guidance")}
                >
                  {showsCfgModes && (
                    <div className={isUnet ? "grid grid-cols-2 gap-2" : ""}>
                      <label className="block">
                        <span className="rf-label mb-1.5 block">{t("CFG guidance")}</span>
                        <RfSelect
                          size="sm"
                          value={draft.cfgGuidanceMode}
                          onChange={(cfgGuidanceMode) => onUpdateDraft({ cfgGuidanceMode })}
                          options={cfgModes.map((mode) => ({
                            value: mode,
                            label: CFG_LABELS[mode] ?? mode,
                          }))}
                          className="w-full"
                        />
                      </label>
                      {isUnet && (
                        <label className="block">
                          <span className="rf-label mb-1.5 block">{t("PAG scale")}</span>
                          <input
                            type="number"
                            placeholder={t("Off")}
                            min={0}
                            step={0.5}
                            value={draft.pagScale}
                            onChange={(e) => onUpdateDraft({ pagScale: e.target.value })}
                            className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem]"
                          />
                        </label>
                      )}
                    </div>
                  )}

                  {caps.supportsSamplingShift && (
                    <label className="block">
                      <span className="rf-label mb-1.5 block">{t("Sampling shift")}</span>
                      <input
                        type="number"
                        placeholder={t("Auto")}
                        step={0.1}
                        value={draft.samplingShift}
                        onChange={(e) => onUpdateDraft({ samplingShift: e.target.value })}
                        className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem]"
                      />
                    </label>
                  )}

                  <div className="flex flex-wrap gap-3 text-xs empty:hidden">
                    {isUnet && (
                      <label className="flex items-center gap-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={draft.freeuV2}
                          onChange={(e) => onUpdateDraft({ freeuV2: e.target.checked })}
                        />
                        <span>FreeU v2</span>
                      </label>
                    )}
                    {caps.supportsTiledVae && (
                      <label className="flex items-center gap-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={draft.vaeTiled}
                          onChange={(e) => onUpdateDraft({ vaeTiled: e.target.checked })}
                        />
                        <span>{t("Tiled VAE")}</span>
                      </label>
                    )}
                  </div>

                  {caps.supportsTiledVae && draft.vaeTiled && (
                    <GuidanceFields
                      fields={guidanceFieldList}
                      group="vae"
                      values={draft.guidanceValues}
                      onChange={(k, v) =>
                        onUpdateDraft((d) => ({
                          ...d,
                          guidanceValues: { ...d.guidanceValues, [k]: v },
                        }))
                      }
                    />
                  )}

                  <GuidanceFields
                    fields={guidanceFieldList}
                    group="model"
                    values={draft.guidanceValues}
                    onChange={(k, v) =>
                      onUpdateDraft((d) => ({
                        ...d,
                        guidanceValues: { ...d.guidanceValues, [k]: v },
                      }))
                    }
                  />

                  {caps.isLcmSampler && (
                    <GuidanceFields
                      fields={guidanceFieldList}
                      group="lcm"
                      values={draft.guidanceValues}
                      onChange={(k, v) =>
                        onUpdateDraft((d) => ({
                          ...d,
                          guidanceValues: { ...d.guidanceValues, [k]: v },
                        }))
                      }
                    />
                  )}
                </CollapsibleSection>
              )}

              <SavedSettingsPanel
                value={draft.savedSettings}
                onChange={(savedSettings) => onUpdateDraft({ savedSettings })}
              />

              {/* Output Format & Defaults */}
              <CollapsibleSection
                title={t("Output format & defaults")}
                badgeCount={counts.extras}
                onReset={() => onResetSection("extras")}
              >
                {caps.supportsNegative && (
                  <label className="flex items-center gap-2 text-[0.8125rem] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={draft.autoNegative}
                      onChange={(e) => onUpdateDraft({ autoNegative: e.target.checked })}
                    />
                    <span>
                      {t("Automatic negative prompt")}
                      <span className="rf-hint block">
                        {t("Adds words against what does not suit your prompt.")}
                      </span>
                    </span>
                  </label>
                )}

                <label className="block">
                  <span className="rf-label mb-1.5 block">{t("Output format")}</span>
                  <RfSelect
                    size="sm"
                    value={draft.outputFormat}
                    onChange={(outputFormat) =>
                      onUpdateDraft({
                        outputFormat,
                        outputBitDepth: "",
                        outputColorSpace: "",
                      })
                    }
                    options={Object.keys(outputFormats).map((kind) => ({
                      value: kind,
                      label: kind === "png" ? t("PNG (with metadata)") : kind.toUpperCase(),
                    }))}
                    className="w-full"
                  />
                </label>

                {outputFormatOptions && (
                  <div className="grid grid-cols-2 gap-2">
                    <label className="block">
                      <span className="rf-label mb-1.5 block">{t("Bit depth")}</span>
                      <RfSelect
                        size="sm"
                        value={draft.outputBitDepth || outputFormatOptions.bit_depths[0]}
                        onChange={(outputBitDepth) => onUpdateDraft({ outputBitDepth })}
                        options={outputFormatOptions.bit_depths}
                        className="w-full"
                      />
                    </label>
                    {outputFormatOptions.color_spaces.length > 1 && (
                      <label className="block">
                        <span className="rf-label mb-1.5 block">{t("Color space")}</span>
                        <RfSelect
                          size="sm"
                          value={draft.outputColorSpace || outputFormatOptions.color_spaces[0]}
                          onChange={(outputColorSpace) => onUpdateDraft({ outputColorSpace })}
                          options={outputFormatOptions.color_spaces}
                          className="w-full"
                        />
                      </label>
                    )}
                  </div>
                )}

                {draft.outputFormat === "avif" && (
                  <SliderNumberField
                    label={t("AVIF quality (CRF)")}
                    value={draft.outputCrf}
                    min={1}
                    max={63}
                    step={1}
                    defaultValue={18}
                    onChange={(outputCrf) => onUpdateDraft({ outputCrf })}
                  />
                )}

                <button
                  type="button"
                  onClick={() => void handleSaveDefaults()}
                  className="rf-btn-secondary w-full min-h-8 py-1 text-[0.8125rem] flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  <Save className="w-3.5 h-3.5" />
                  {t("Save current defaults")}
                </button>
                <p className="rf-hint">
                  {t("For the next start. Prompts, pictures and guides are not saved.")}
                </p>
              </CollapsibleSection>
            </SettingsList>
          </>
        )}

        {tab === "models" && (
          <div className="space-y-3">
            <div
              className="rf-segmented rf-segmented-fill"
              role="group"
              aria-label={t("Models")}
              onKeyDown={onSegmentedKeyDown}
            >
              {(
                [
                  ["models", t("Models")],
                  ["loras", t("LoRAs")],
                  ["embeddings", t("Embeddings")],
                  ["components", t("Components")],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setModelsSubTab(id)}
                  aria-pressed={modelsSubTab === id}
                  data-active={modelsSubTab === id ? "true" : "false"}
                  className="rf-segmented-btn"
                >
                  {label}
                </button>
              ))}
            </div>

            {modelsSubTab !== "components" && (
              <div className="flex items-center gap-2">
                <div className="relative min-w-0 flex-1">
                  <Search className="absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--rf-text-dim)]" />
                  <input
                    type="text"
                    value={search.value}
                    onChange={(e) => search.set(e.target.value)}
                    placeholder={search.hint}
                    aria-label={search.hint}
                    className="rf-input h-8 w-full pl-8 pr-2.5 text-[0.8125rem]"
                  />
                </div>
                <ViewToggle value={resourceView} onChange={setViewMode} />
              </div>
            )}
            {modelsSubTab === "loras" && (
              <label className="flex cursor-pointer select-none items-center gap-2 text-[0.8125rem] text-[var(--rf-text-muted)]">
                <input
                  type="checkbox"
                  checked={matchingLoras}
                  onChange={(event) => setMatchingLoras(event.target.checked)}
                />
                <span>{t("Only LoRAs that fit this model")}</span>
              </label>
            )}
            {modelsSubTab === "models" && (
              <div className="space-y-2">
                {models.length === 0 && (
                  <div className="text-xs text-[var(--rf-text-dim)]">
                    {t("No image models installed")}
                  </div>
                )}
                <div className={resourceGrid}>
                  {models
                    .filter((m) => {
                      const info = infoFor("checkpoints", m.value);
                      const family = familyLabel(info?.family);
                      return hasWords(modelSearch, m.value, m.label, info?.display_name, family);
                    })
                    .map((m) => {
                      const info = infoFor("checkpoints", m.value);
                      const active = draft.checkpoint === m.value;
                      const title = info?.display_name || String(m.label || m.value);
                      return (
                        <button
                          key={m.value}
                          type="button"
                          onClick={() => onSelectCheckpoint(m.value)}
                          aria-pressed={active}
                          title={m.value}
                          className={`w-full rounded-lg overflow-hidden text-left border cursor-pointer ${
                            cardView ? "h-full flex flex-col" : "flex items-center gap-2 p-1.5"
                          } ${
                            active
                              ? "border-[var(--rf-accent)] ring-1 ring-[var(--rf-accent)] bg-[var(--rf-accent-soft)]/25"
                              : "rf-panel border-[var(--rf-border)] hover:border-[var(--rf-border-strong)]"
                          }`}
                        >
                          <span
                            className={`block overflow-hidden bg-[var(--rf-bg-input)] relative shrink-0 ${cardView ? "w-full aspect-[4/3]" : "size-10 rounded"}`}
                          >
                            <Boxes
                              aria-hidden
                              className={`absolute inset-0 m-auto text-[var(--rf-text-dim)] opacity-40 ${cardView ? "w-6 h-6" : "w-4 h-4"}`}
                            />
                            {info?.preview_url && (
                              <img
                                src={mediaUrl(info.preview_url)}
                                alt=""
                                loading="lazy"
                                onError={(e) => {
                                  e.currentTarget.style.display = "none";
                                }}
                                className={`relative w-full h-full object-cover ${"mature_preview" in info && info.mature_preview ? "rf-mature" : ""}`}
                              />
                            )}
                            {cardView && info?.family && (
                              <span className="absolute top-1 left-1 px-1 py-0.5 rounded bg-black/70 text-xs text-white">
                                {familyLabel(info.family)}
                              </span>
                            )}
                          </span>
                          <span
                            className={`min-w-0 flex-1 ${cardView ? "px-2 py-1.5 flex flex-col justify-between gap-0.5" : ""}`}
                          >
                            <span
                              className={`text-[0.8125rem] font-medium leading-snug ${cardView ? "line-clamp-2 wrap-anywhere" : "block truncate"}`}
                            >
                              {title}
                            </span>
                            {!cardView && info?.family && (
                              <span className="block truncate text-xs text-[var(--rf-text-dim)]">
                                {familyLabel(info.family)}
                              </span>
                            )}
                          </span>
                        </button>
                      );
                    })}
                </div>
              </div>
            )}

            {modelsSubTab === "loras" && (
              <div className="space-y-2.5">
                <ChosenLoras
                  loras={draft.selectedLoras}
                  info={loraInfo}
                  prompt={draft.prompt}
                  automatic={draft.selectedStyles.includes(LORA_KEYWORDS)}
                  onLoras={(change) => onUpdateDraft((d) => withLoras(d, change(d.selectedLoras)))}
                  onPrompt={(change) => onUpdateDraft((d) => ({ ...d, prompt: change(d.prompt) }))}
                />

                {draft.selectedLoras.length > 0 && (
                  <label className="flex items-start gap-2 text-[0.8125rem] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={draft.selectedStyles.includes(LORA_KEYWORDS)}
                      onChange={(e) =>
                        onUpdateDraft((d) => ({
                          ...d,
                          selectedStyles: e.target.checked
                            ? [...d.selectedStyles, LORA_KEYWORDS]
                            : d.selectedStyles.filter((name) => name !== LORA_KEYWORDS),
                        }))
                      }
                      className="mt-0.5"
                    />
                    <span>
                      {t("Add trigger words and character looks when generating")}
                      <span className="rf-hint block">
                        {t(
                          "Goes in front of your prompt. What you write yourself wins: a red dress replaces the usual clothes.",
                        )}
                      </span>
                    </span>
                  </label>
                )}

                {activeConfig?.family && filteredLoras.length > 0 && (
                  <button
                    type="button"
                    onClick={() =>
                      useAppStore.getState().openModels("images", true, "Civitai", {
                        category: "LoRAs",
                        base: activeConfig.family,
                      })
                    }
                    className="min-h-6 text-xs text-[var(--rf-accent-text)] hover:underline cursor-pointer"
                  >
                    {t("More LoRAs for {model} on Civitai", {
                      model: familyLabel(activeConfig.family),
                    })}
                  </button>
                )}
                <div className={resourceGrid}>
                  {!installedInfo && filteredLoras.length === 0 && (
                    <p role="status" className="rf-hint col-span-full">
                      {t("Loading...")}
                    </p>
                  )}
                  {installedInfo && filteredLoras.length === 0 && (
                    <p className="col-span-full text-xs text-[var(--rf-text-muted)]">
                      {matchingLoras ? t("No matching LoRAs for this model.") : t("No results")}{" "}
                      <button
                        type="button"
                        onClick={() =>
                          useAppStore.getState().openModels("images", true, "Civitai", {
                            category: "LoRAs",
                            base: activeConfig?.family || "",
                          })
                        }
                        className="text-[var(--rf-accent-text)] hover:underline cursor-pointer"
                      >
                        {t("Find LoRAs for it on Civitai")}
                      </button>
                    </p>
                  )}
                  {filteredLoras.map((name) => {
                    const active = draft.selectedLoras.some((l) => l.name === name);
                    const meta = loraInfo?.[name];
                    return (
                      <button
                        key={name}
                        type="button"
                        onClick={() =>
                          onUpdateDraft((d) =>
                            withLoras(
                              d,
                              active
                                ? d.selectedLoras.filter((l) => l.name !== name)
                                : [
                                    ...d.selectedLoras,
                                    { name, strength: STARTING_STRENGTH, starting: true },
                                  ],
                            ),
                          )
                        }
                        title={name}
                        aria-pressed={active}
                        className={`w-full text-left rounded-lg overflow-hidden text-xs border cursor-pointer flex min-w-0 ${
                          cardView ? "h-full flex-col" : "items-center gap-2 p-1.5"
                        } ${
                          active
                            ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent-text)]"
                            : "rf-panel hover:bg-[var(--rf-bg-hover)]"
                        }`}
                      >
                        <span
                          className={`overflow-hidden bg-[var(--rf-bg-input)] relative shrink-0 ${cardView ? "w-full aspect-[4/3]" : "size-10 rounded-md"}`}
                        >
                          <Layers
                            aria-hidden
                            className={`absolute inset-0 m-auto text-[var(--rf-text-dim)] opacity-40 ${cardView ? "w-6 h-6" : "w-4 h-4"}`}
                          />
                          {meta?.preview_url && (
                            <img
                              src={mediaUrl(meta.preview_url)}
                              alt=""
                              loading="lazy"
                              onError={(e) => {
                                e.currentTarget.style.display = "none";
                              }}
                              className={`relative w-full h-full object-cover ${"mature_preview" in meta && meta.mature_preview ? "rf-mature" : ""}`}
                            />
                          )}
                          {cardView && meta?.family && (
                            <span className="absolute top-1 left-1 px-1 py-0.5 rounded bg-black/70 text-xs text-white">
                              {familyLabel(meta.family)}
                            </span>
                          )}
                          {matchingLoras && fitFor(name) === "unknown" && (
                            <span
                              className="absolute top-1 right-1 px-1 py-0.5 rounded bg-black/70 text-xs text-white"
                              title={t("Its layers could not be read; it may not fit this model.")}
                            >
                              {t("Not checked")}
                            </span>
                          )}
                        </span>
                        <span
                          className={`min-w-0 flex-1 ${cardView ? "px-2 py-1.5 space-y-0.5" : ""}`}
                        >
                          <span
                            className={`text-[0.8125rem] font-medium leading-snug ${cardView ? "line-clamp-2 wrap-anywhere" : "block truncate"}`}
                          >
                            {meta?.display_name || name}
                          </span>
                          {(meta?.trigger_words?.length ?? 0) > 0 && (
                            <span className="block truncate text-xs text-[var(--rf-text-dim)]">
                              {meta?.trigger_words.join(", ")}
                            </span>
                          )}
                        </span>
                      </button>
                    );
                  })}
                </div>

                {activeConfig?.lora_hooks?.model !== false && (
                  <ScheduledLoraPanel
                    value={draft.schedLora}
                    onChange={(schedLora) => onUpdateDraft({ schedLora })}
                    caps={activeConfig?.lora_hooks}
                    fallbackLoras={bootstrap?.loras || []}
                    fallbackCheckpoints={(bootstrap?.checkpoints || []).map((c) => c.value)}
                    t={t}
                  />
                )}
              </div>
            )}

            {modelsSubTab === "embeddings" && (
              <div className="space-y-2">
                <div className={resourceGrid}>
                  {filteredEmbeddings.length === 0 && (
                    <div className="col-span-full text-xs text-[var(--rf-text-dim)]">
                      {bootstrap?.embeddings?.length
                        ? t("No results")
                        : t("No embeddings installed")}{" "}
                      <button
                        type="button"
                        onClick={() =>
                          useAppStore.getState().openModels("images", true, "Civitai", {
                            category: "Embeddings",
                            base: activeConfig?.family || "",
                          })
                        }
                        className="text-[var(--rf-accent-text)] hover:underline cursor-pointer"
                      >
                        {t("Find a model")}
                      </button>
                    </div>
                  )}
                  {filteredEmbeddings.map((name) => {
                    const choice = embeddingTargets[name] ?? "auto";
                    const sessionEntry = sessionEmbeddings[name];
                    const embInfo = infoFor("embeddings", name);
                    return (
                      <div
                        key={name}
                        className={`rf-panel rounded-lg overflow-hidden text-xs ${
                          cardView ? "flex flex-col h-full" : "p-2 space-y-1.5"
                        }`}
                      >
                        <div
                          className={`flex gap-2 ${cardView ? "flex-col flex-1" : "items-center"}`}
                        >
                          <span
                            className={`overflow-hidden bg-[var(--rf-bg-input)] relative shrink-0 ${cardView ? "w-full aspect-[4/3]" : "size-10 rounded-md"}`}
                          >
                            <Layers
                              aria-hidden
                              className={`absolute inset-0 m-auto text-[var(--rf-text-dim)] opacity-40 ${cardView ? "w-6 h-6" : "size-4"}`}
                            />
                            {embInfo?.preview_url && (
                              <img
                                src={mediaUrl(embInfo.preview_url)}
                                alt=""
                                loading="lazy"
                                onError={(e) => {
                                  e.currentTarget.style.display = "none";
                                }}
                                className={`relative w-full h-full object-cover ${"mature_preview" in embInfo && embInfo.mature_preview ? "rf-mature" : ""}`}
                              />
                            )}
                            {cardView && sessionEntry && (
                              <span className="absolute top-1 left-1 px-1.5 py-0.5 rounded bg-black/70 text-white text-xs">
                                {sessionEntry.target === "negative" ? t("Negative") : t("Positive")}
                              </span>
                            )}
                          </span>
                          <div
                            className={`flex items-center justify-between gap-1 min-w-0 ${cardView ? "px-2 pt-1.5" : "flex-1"}`}
                          >
                            <span
                              className={`min-w-0 font-medium text-xs flex-1 ${cardView ? "line-clamp-2" : "truncate"}`}
                              title={name}
                            >
                              {embInfo?.display_name || name}
                            </span>
                            {!cardView && sessionEntry && (
                              <span className="px-1.5 py-0.5 rounded bg-[var(--rf-accent-soft)] text-[var(--rf-accent-text)] text-xs shrink-0">
                                {sessionEntry.target === "negative" ? t("Negative") : t("Positive")}
                              </span>
                            )}
                          </div>
                        </div>
                        <div
                          className={`flex flex-wrap items-center gap-1.5 ${cardView ? "p-2" : ""}`}
                        >
                          <RfSelect
                            size="sm"
                            value={choice}
                            onChange={(val) =>
                              setEmbeddingTargets((cur) => ({
                                ...cur,
                                [name]: val as EmbeddingTargetChoice,
                              }))
                            }
                            options={[
                              { value: "auto", label: t("Automatic") },
                              { value: "positive", label: t("Positive") },
                              { value: "negative", label: t("Negative") },
                            ]}
                            // On a card it takes the whole width, or its choice was cut off.
                            ariaLabel={t("Embedding target")}
                            className={cardView ? "w-full" : "min-w-[5.5rem] flex-1"}
                          />
                          <button
                            type="button"
                            onClick={() => activateEmbedding(name)}
                            className="rf-btn-secondary px-2 min-h-8 py-1 text-[0.8125rem] cursor-pointer shrink-0"
                          >
                            {t("Activate")}
                          </button>
                          {sessionEntry && (
                            <button
                              type="button"
                              onClick={() => removeEmbedding(name)}
                              className="rf-btn-secondary px-2 min-h-8 py-1 text-[0.8125rem] cursor-pointer shrink-0"
                            >
                              {t("Remove")}
                            </button>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {modelsSubTab === "components" && (
              <div className="space-y-3">
                <div className="space-y-2 text-xs">
                  <div className="flex items-center justify-between">
                    <h3 className="rf-heading">{t("Checkpoint components")}</h3>
                    {draft.checkpoint &&
                      activeConfig?.components?.rows?.some(
                        (row) => row.download_available === true && Boolean(row.location),
                      ) && (
                        <button
                          type="button"
                          disabled={componentDownloadPending}
                          onClick={async () => {
                            setComponentDownloadPending(true);
                            try {
                              const result = await apiFetch<{ started: string[] }>(
                                `/api/v1/models/checkpoints/${encodeURIComponent(draft.checkpoint)}/components/download`,
                                { method: "POST" },
                              );
                              if (result.started.length)
                                pushToast("info", t("Queued missing component downloads."));
                            } catch (error) {
                              pushToast(
                                "error",
                                error instanceof Error
                                  ? error.message
                                  : t("Download failed to start."),
                              );
                            } finally {
                              setComponentDownloadPending(false);
                            }
                          }}
                          className="min-h-6 text-xs text-[var(--rf-accent-text)] hover:underline cursor-pointer"
                        >
                          {missingComponentBytes > 0
                            ? t("Download missing ({size})", {
                                size: formatSize(missingComponentBytes),
                              })
                            : t("Download missing")}
                        </button>
                      )}
                  </div>
                  {(activeConfig?.components?.rows || []).length === 0 &&
                  (activeConfig?.first_use?.files.length ?? 0) > 0 ? (
                    // Not downloaded yet: the parts come with it when Generate runs.
                    <ul className="space-y-1 text-xs text-[var(--rf-text-muted)]">
                      {activeConfig?.first_use?.files.map((file) => (
                        <li key={file.name} className="flex justify-between gap-2">
                          <span className="truncate" title={`${file.folder}/${file.name}`}>
                            {file.name}
                          </span>
                          <span className="shrink-0 font-mono text-[var(--rf-text-dim)]">
                            {file.bytes != null ? formatSize(file.bytes) : t("Size unavailable")}
                          </span>
                        </li>
                      ))}
                    </ul>
                  ) : (activeConfig?.components?.rows || []).length === 0 ? (
                    <div className="text-xs text-[var(--rf-text-dim)]">
                      {t("All components embedded or unavailable offline.")}
                    </div>
                  ) : (
                    // Each slot with its size and the other installed files that fit it;
                    // a choice is saved for this model and the config is read again.
                    <ComponentSlots
                      checkpoint={draft.checkpoint}
                      reused={draft.imageComponentOverrides}
                      onReused={(imageComponentOverrides) =>
                        onUpdateDraft({ imageComponentOverrides })
                      }
                      onChanged={() =>
                        apiFetch<ModelConfigPayload>(
                          `/api/v1/generation/model-config?checkpoint=${encodeURIComponent(draft.checkpoint)}&workflow=${encodeURIComponent(draft.selectedWorkflow)}&performance=${encodeURIComponent(draft.performancePreset)}`,
                        )
                          .then(onConfigUpdated)
                          .catch(() => {})
                      }
                    />
                  )}
                </div>

                {caps.supportsYamlRecipe && (
                  <div className="space-y-2 text-xs">
                    <div className="rf-heading">{t("Local YAML checkpoint recipe")}</div>
                    <div className="flex items-center gap-1.5">
                      <input
                        type="text"
                        value={draft.modelRecipePath}
                        onChange={(e) => onUpdateDraft({ modelRecipePath: e.target.value })}
                        placeholder="/path/to/checkpoint.yaml"
                        className="rf-input flex-1 min-w-0 min-h-8 px-2.5 py-1 text-[0.8125rem]"
                      />
                      <button
                        type="button"
                        onClick={async () => {
                          const chosen = await pickFile(
                            [{ name: "YAML", extensions: ["yaml", "yml"] }],
                            draft.modelRecipePath || undefined,
                          );
                          if (chosen) onUpdateDraft({ modelRecipePath: chosen });
                        }}
                        className="rf-btn-secondary px-2 min-h-8 py-1 text-[0.8125rem] cursor-pointer shrink-0"
                      >
                        {t("Browse")}
                      </button>
                      {draft.modelRecipePath.trim() && (
                        <IconButton
                          icon={X}
                          label={t("Clear")}
                          onClick={() => onUpdateDraft({ modelRecipePath: "" })}
                        />
                      )}
                    </div>
                    {draft.modelRecipePath.trim() && (
                      <RfSelect
                        size="sm"
                        ariaLabel={t("CLIP layer source")}
                        value={draft.clipLayerSource}
                        onChange={(val) =>
                          onUpdateDraft({ clipLayerSource: val as "request" | "recipe" })
                        }
                        options={[
                          { value: "request", label: t("Use request Clip Skip") },
                          { value: "recipe", label: t("Use recipe layer_idx") },
                        ]}
                        className="w-full"
                      />
                    )}
                  </div>
                )}
              </div>
            )}

            {modelsSubTab === "components" && (
              <>
                {caps.supportsRefiner && (
                  <CollapsibleSection
                    title="SDXL Refiner"
                    badgeCount={draft.refinerModel ? 1 : 0}
                    onReset={() => onUpdateDraft({ refinerModel: "", refinerSwitch: 0.8 })}
                  >
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <ToolModelSelect
                          label="SDXL Refiner"
                          value={draft.refinerModel}
                          onChange={(refinerModel) => onUpdateDraft({ refinerModel })}
                          installed={[
                            { value: "", label: "Off" },
                            ...(activeConfig?.refiner_models || []).map((r) => ({
                              value: r,
                              label: r,
                            })),
                          ]}
                          downloads={tools.refiner}
                          onDownloaded={(refinerModel) => onUpdateDraft({ refinerModel })}
                        />
                      </div>
                      <label className="block">
                        <span className="rf-label mb-1.5 block">{t("Switch at")}</span>
                        <input
                          type="number"
                          min={0.1}
                          max={0.99}
                          step={0.05}
                          value={draft.refinerSwitch}
                          onChange={(e) => onUpdateDraft({ refinerSwitch: Number(e.target.value) })}
                          className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem]"
                        />
                      </label>
                    </div>
                  </CollapsibleSection>
                )}

                {/* No SDXL GLIGEN or hypernetwork is published to download: say where a
                file of your own goes instead of hiding the feature. */}
                {caps.supportsGligenHypernetwork &&
                  ((activeConfig?.hypernetwork_models || []).length === 0 ||
                    (activeConfig?.gligen_models || []).length === 0) && (
                    <p className="text-xs text-[var(--rf-text-dim)] px-1">
                      {t(
                        "GLIGEN layouts and hypernetworks need an SDXL file of your own: none is published to download. Put it in models/images/gligen or models/images/hypernetworks and it appears here.",
                      )}
                    </p>
                  )}
                {caps.supportsGligenHypernetwork &&
                  (activeConfig?.hypernetwork_models || []).length > 0 && (
                    <CollapsibleSection
                      title={t("Hypernetwork")}
                      badgeCount={draft.hypernetworkModel ? 1 : 0}
                      onReset={() =>
                        onUpdateDraft({ hypernetworkModel: "", hypernetworkStrength: 1 })
                      }
                    >
                      <RfSelect
                        size="sm"
                        ariaLabel={t("Hypernetwork")}
                        value={draft.hypernetworkModel}
                        onChange={(hypernetworkModel) => onUpdateDraft({ hypernetworkModel })}
                        options={[
                          { value: "", label: "Off" },
                          ...(activeConfig?.hypernetwork_models || []).map((h) => ({
                            value: h,
                            label: h,
                          })),
                        ]}
                        className="w-full"
                      />
                      {draft.hypernetworkModel && (
                        <SliderNumberField
                          label={t("Strength")}
                          value={draft.hypernetworkStrength}
                          min={-2}
                          max={2}
                          step={0.05}
                          defaultValue={1}
                          onChange={(hypernetworkStrength) =>
                            onUpdateDraft({ hypernetworkStrength })
                          }
                        />
                      )}
                    </CollapsibleSection>
                  )}
              </>
            )}
          </div>
        )}

        {tab === "conditioning" && (
          <SettingsList>
            {/* Reference Images */}
            <CollapsibleSection
              title={t("Reference images")}
              badgeCount={draft.referenceImages.length}
              onReset={() => onUpdateDraft({ referenceImages: [] })}
            >
              {canReference && (
                <label className="rf-btn-secondary min-h-8 w-full py-1 text-[0.8125rem] flex items-center justify-center gap-1.5 cursor-pointer">
                  <ImagePlus className="w-3.5 h-3.5" />
                  <span>{t("Add reference image")}</span>
                  <input
                    type="file"
                    accept="image/*"
                    multiple
                    className="hidden"
                    onChange={(e) => {
                      const files = Array.from(e.target.files || []);
                      e.target.value = "";
                      void addReferences(files);
                    }}
                  />
                </label>
              )}
              <p className="rf-hint">
                {canReference
                  ? t(
                      'The model looks at these while it draws. Say what to keep from them, for example "the same girl on a bicycle".',
                    )
                  : t(NO_REFERENCES)}
              </p>
              {draft.referenceImages.length > 0 && (
                <div className="flex flex-wrap gap-2">
                  {draft.referenceImages.map((ref, idx) => (
                    <div key={ref.path} className="relative w-16 h-16">
                      <img
                        src={mediaUrl(ref.url)}
                        alt={`Ref ${idx + 1}`}
                        className="w-full h-full object-cover rounded border border-[var(--rf-border)]"
                      />
                      <button
                        type="button"
                        onClick={() =>
                          onUpdateDraft({
                            referenceImages: draft.referenceImages.filter((_, i) => i !== idx),
                          })
                        }
                        aria-label={`${t("Remove")}: ${idx + 1}`}
                        title={t("Remove")}
                        className="absolute right-0.5 top-0.5 grid h-6 w-6 cursor-pointer place-items-center rounded-md bg-black/70 text-white"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </CollapsibleSection>

            {/* Img2Img & ControlNet */}
            <CollapsibleSection
              title={t("Image to image & ControlNet")}
              fields={["workflowInputs"]}
              badgeCount={draft.img2imgPath || guide ? 1 : 0}
              defaultOpen
              onReset={() => onResetSection("conditioning")}
            >
              {/* AliMama changes a picture of its own, asked for below. */}
              {guide?.kind !== "alimama" && (
                <MediaDropZone
                  kind="image"
                  label={t("Input image")}
                  accept="image/*"
                  value={
                    draft.img2imgPath
                      ? { path: draft.img2imgPath, url: draft.img2imgUrl || draft.img2imgPath }
                      : null
                  }
                  onChange={(next) =>
                    onUpdateDraft({
                      img2imgPath: next?.path || "",
                      img2imgUrl: next?.url || null,
                    })
                  }
                />
              )}

              {guides.length > 0 &&
                (draft.img2imgPath || activeConfig?.control_guides?.alimama) && (
                  <label className="block">
                    <span className="rf-label mb-1.5 block">{t("What to use of the picture")}</span>
                    <RfSelect
                      size="sm"
                      value={chosenGuide(draft, activeConfig) ?? ""}
                      onChange={(kind) => onUpdateDraft((d) => ({ ...d, ...pickGuide(kind, d) }))}
                      options={[
                        { value: "", label: t("The picture itself") },
                        ...guides.map(({ kind, label }) => ({
                          value: kind,
                          label:
                            activeConfig?.is_sdxl && kind !== "control" && !guide?.union
                              ? controlCost(`cn_${kind}`, t(label))
                              : t(label),
                        })),
                      ]}
                      className="w-full"
                    />
                  </label>
                )}

              {guide?.kind === "alimama" && !isGuest && (
                <p className="rf-hint">
                  {t(
                    "Simpler: paint over the place in Edit & Inpaint. This way needs a mask file.",
                  )}
                </p>
              )}

              {guide?.own && (
                <p className="rf-hint">
                  {t(
                    "This model has its own ControlNet. What it lets you set is under Main, in Model options.",
                  )}
                </p>
              )}

              {guide && !guide.own && guide.kind !== "alimama" && controlRecipes.length > 1 && (
                <label className="block">
                  <span className="rf-label mb-1.5 block">{t("Kind of ControlNet")}</span>
                  <RfSelect
                    size="sm"
                    value={guide.union ? "union" : "ordinary"}
                    onChange={(controlRecipe) => onUpdateDraft({ controlRecipe })}
                    options={controlRecipes.map((recipe) => ({
                      value: recipe,
                      label:
                        recipe === "union"
                          ? recipeCost(recipe, t("One for every guide (Union)"))
                          : t("Made for this guide"),
                    }))}
                    className="w-full"
                  />
                </label>
              )}

              {guide && !guide.own && (
                <ToolModelSelect
                  label={t("ControlNet model")}
                  value={listedControlModel(draft.cnModel, activeConfig)}
                  onChange={(cnModel) => onUpdateDraft({ cnModel })}
                  installed={[
                    { value: "", label: guide.needsModel ? t("Select...") : t("Auto") },
                    ...(activeConfig?.controlnet_models || []).map((m) => ({
                      value: m,
                      label: m,
                    })),
                  ]}
                  downloads={controlDownloads}
                  onDownloaded={(cnModel) => onUpdateDraft({ cnModel })}
                />
              )}

              {guide && !(guide.own && guide.kind === "depth") && (
                <ControlOptions
                  config={activeConfig}
                  type={guide.kind}
                  recipe={
                    guide.kind === "alimama"
                      ? "alimama-inpaint"
                      : guide.union
                        ? "union"
                        : "ordinary"
                  }
                  value={draft.controlOpts}
                  onChange={(controlOpts) => onUpdateDraft({ controlOpts })}
                />
              )}

              {guide?.kind === "alimama" && draft.controlOpts.inpaint_mode === "mask" && (
                <label className="flex cursor-pointer items-center gap-2 text-[0.8125rem]">
                  <input
                    type="checkbox"
                    checked={draft.diffDiffusion}
                    onChange={(e) => onUpdateDraft({ diffDiffusion: e.target.checked })}
                  />
                  <span>{t("Gray parts of the mask change less")}</span>
                </label>
              )}

              {!guide && draft.img2imgPath && (
                <>
                  <SliderNumberField
                    label={t("Strength")}
                    value={draft.img2imgStrength}
                    min={0.05}
                    max={1}
                    step={0.05}
                    defaultValue={0.5}
                    onChange={(img2imgStrength) => onUpdateDraft({ img2imgStrength })}
                  />
                  <p className="rf-hint">
                    {t(keptAt(draft.img2imgStrength))}{" "}
                    {!isGuest &&
                      t("To change one thing exactly and keep the rest, use Edit & Inpaint.")}
                  </p>
                  <label className="block">
                    <span className="rf-label mb-1.5 block">{t("Size of the result")}</span>
                    <RfSelect
                      size="sm"
                      value={draft.imageResizeMode}
                      onChange={(imageResizeMode) => onUpdateDraft({ imageResizeMode })}
                      options={[
                        { value: "preserve", label: t("As large as the input image") },
                        { value: "crop", label: t("The size under Main, edges cut") },
                        { value: "pad", label: t("The size under Main, with a border") },
                      ]}
                      className="w-full"
                    />
                  </label>
                </>
              )}

              {guide && !guide.own && (
                <>
                  <SliderNumberField
                    label={t("Strength")}
                    value={draft.cnStrength}
                    min={0.05}
                    max={2}
                    step={0.05}
                    defaultValue={1}
                    onChange={(cnStrength) => onUpdateDraft({ cnStrength })}
                  />
                  <div className="grid grid-cols-2 gap-2">
                    <SliderNumberField
                      label={t("Start")}
                      value={draft.cnStart}
                      min={0}
                      max={1}
                      step={0.05}
                      defaultValue={0}
                      onChange={(cnStart) => onUpdateDraft({ cnStart })}
                    />
                    <SliderNumberField
                      label={t("End")}
                      value={draft.cnStop}
                      min={0}
                      max={1}
                      step={0.05}
                      defaultValue={1}
                      onChange={(cnStop) => onUpdateDraft({ cnStop })}
                    />
                  </div>
                  <p className="rf-hint">
                    {t(
                      "The part of the drawing the guide counts for: 0 is the first step, 1 the last.",
                    )}
                  </p>
                </>
              )}
            </CollapsibleSection>

            {/* Reference Adapter */}
            {(activeConfig?.reference_adapter?.modes?.length || 0) > 1 && (
              <CollapsibleSection
                title={t("Reference adapter")}
                badgeCount={draft.refAdapterMode !== "none" ? 1 : 0}
                onReset={() => onUpdateDraft({ refAdapterMode: "none", refAdapterImg: null })}
              >
                <RfSelect
                  size="sm"
                  ariaLabel={t("Reference adapter")}
                  value={draft.refAdapterMode}
                  onChange={(refAdapterMode) =>
                    onUpdateDraft({
                      refAdapterMode,
                      // Nearly always there is one of each.
                      refAdapterModel:
                        activeConfig?.reference_adapter?.models[refAdapterMode]?.[0] ?? "",
                      refAdapterVision:
                        activeConfig?.reference_adapter?.visions[refAdapterMode]?.[0] ?? "",
                    })
                  }
                  options={activeConfig!.reference_adapter!.modes.map((mode) => ({
                    value: mode,
                    label: t(ADAPTERS[mode] ?? mode),
                  }))}
                  className="w-full"
                />
                {draft.refAdapterMode !== "none" && (
                  <>
                    <MediaDropZone
                      kind="image"
                      label={t("Adapter reference image")}
                      accept="image/*"
                      required
                      value={draft.refAdapterImg}
                      onChange={(refAdapterImg) => onUpdateDraft({ refAdapterImg })}
                    />
                    <ToolModelSelect
                      label={t("Reference adapter")}
                      value={draft.refAdapterModel}
                      onChange={(refAdapterModel) => onUpdateDraft({ refAdapterModel })}
                      installed={[
                        { value: "", label: t("Select adapter model...") },
                        ...(
                          activeConfig!.reference_adapter!.models[draft.refAdapterMode] || []
                        ).map((m) => ({ value: m, label: m })),
                      ]}
                      downloads={tools[`reference-${draft.refAdapterMode}`]}
                      onDownloaded={(refAdapterModel) => onUpdateDraft({ refAdapterModel })}
                    />
                    {draft.refAdapterMode === "photomaker" ? (
                      <p className="rf-hint">
                        {t(
                          "PhotoMaker uses its native identity encoding. Include photomaker in your prompt.",
                        )}
                      </p>
                    ) : (
                      <>
                        <ToolModelSelect
                          label={t("Vision model")}
                          value={draft.refAdapterVision}
                          onChange={(refAdapterVision) => onUpdateDraft({ refAdapterVision })}
                          installed={[
                            { value: "", label: t("Select vision encoder...") },
                            ...(
                              activeConfig!.reference_adapter!.visions[draft.refAdapterMode] || []
                            ).map((v) => ({ value: v, label: v })),
                          ]}
                          downloads={tools[`reference-${draft.refAdapterMode}-vision`]}
                          onDownloaded={(refAdapterVision) => onUpdateDraft({ refAdapterVision })}
                        />
                        <SliderNumberField
                          label={t("Strength")}
                          value={draft.refAdapterStrength}
                          min={0}
                          max={4}
                          step={0.05}
                          defaultValue={0.8}
                          onChange={(refAdapterStrength) => onUpdateDraft({ refAdapterStrength })}
                        />
                      </>
                    )}
                  </>
                )}
              </CollapsibleSection>
            )}

            {caps.supportsGligenHypernetwork && (activeConfig?.gligen_models || []).length > 0 && (
              <CollapsibleSection
                title={t("GLIGEN Grounded Layout")}
                badgeCount={draft.gligenModel ? 1 : 0}
                onReset={() =>
                  onUpdateDraft({
                    gligenModel: "",
                    gligenBoxes: [{ text: "", x: 0, y: 0, width: 512, height: 512 }],
                  })
                }
              >
                <RfSelect
                  size="sm"
                  ariaLabel={t("GLIGEN Grounded Layout")}
                  value={draft.gligenModel}
                  onChange={(gligenModel) => onUpdateDraft({ gligenModel })}
                  options={[
                    { value: "", label: "Off" },
                    ...(activeConfig?.gligen_models || []).map((g) => ({ value: g, label: g })),
                  ]}
                  className="w-full"
                />
                {draft.gligenModel && (
                  <div className="space-y-2">
                    {draft.gligenBoxes.map((box, idx) => (
                      <div
                        key={idx}
                        className="p-2 rounded bg-[var(--rf-bg-input)] border border-[var(--rf-border)] space-y-1.5"
                      >
                        <div className="flex gap-1">
                          <input
                            type="text"
                            value={box.text}
                            placeholder={t("Subject phrase")}
                            onChange={(e) =>
                              onUpdateDraft({
                                gligenBoxes: draft.gligenBoxes.map((b, i) =>
                                  i === idx ? { ...b, text: e.target.value } : b,
                                ),
                              })
                            }
                            className="rf-input flex-1 min-h-8 px-2.5 py-1 text-[0.8125rem]"
                          />
                          <button
                            type="button"
                            onClick={() =>
                              onUpdateDraft({
                                gligenBoxes: draft.gligenBoxes.filter((_, i) => i !== idx),
                              })
                            }
                            aria-label={t("Remove")}
                            title={t("Remove")}
                            className="rf-btn-ghost grid h-8 w-8 shrink-0 cursor-pointer place-items-center"
                          >
                            <X className="w-3 h-3" />
                          </button>
                        </div>
                        <div className="grid grid-cols-4 gap-1 text-xs">
                          {(["x", "y", "width", "height"] as const).map((dim) => (
                            <input
                              key={dim}
                              type="number"
                              value={box[dim]}
                              min={0}
                              max={2048}
                              step={16}
                              onChange={(e) =>
                                onUpdateDraft({
                                  gligenBoxes: draft.gligenBoxes.map((b, i) =>
                                    i === idx ? { ...b, [dim]: Number(e.target.value) } : b,
                                  ),
                                })
                              }
                              className="rf-input min-h-8 px-2 py-1 text-[0.8125rem]"
                              title={dim}
                            />
                          ))}
                        </div>
                      </div>
                    ))}
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateDraft({
                          gligenBoxes: [
                            ...draft.gligenBoxes,
                            { text: "", x: 128, y: 128, width: 384, height: 384 },
                          ],
                        })
                      }
                      className="rf-btn-secondary w-full min-h-8 py-1 text-[0.8125rem] cursor-pointer"
                    >
                      {t("+ Add bounding box")}
                    </button>
                  </div>
                )}
              </CollapsibleSection>
            )}
          </SettingsList>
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
};
