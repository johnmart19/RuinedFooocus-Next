import { LATENT_DENOISE, UPSCALER_DENOISE, hiresStart, withHiresUpscaler } from "@/lib/hiresStart";
import { LORA_KEYWORDS, withLoras } from "@/lib/draftLoras";
import React, { useEffect, useMemo, useState } from "react";
import {
  ArrowLeftRight,
  Boxes,
  Dices,
  ImagePlus,
  Layers,
  LayoutGrid,
  List,
  RotateCcw,
  Save,
  Search,
  X,
  Download,
} from "lucide-react";
import { StarterOffer } from "@/components/workspace/StarterOffer";
import {
  BANNER_SIZE,
  PURPOSES,
  offeredPurposes,
  sizeShape,
  type Purpose,
  type Starters,
} from "@/lib/purposes";
import { apiFetch, mediaUrl, pickFile, uploadMedia } from "@/api/client";
import type { BootstrapPayload, InstalledModelItem, ModelConfigPayload } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { downloadLabel } from "@/lib/toolDownloads";
import { formatSize } from "@/lib/formatSize";
import { ToolModelSelect } from "@/components/editor/ToolModelSelect";
import { ComponentSlots } from "@/components/create/ComponentSlots";
import { useToolDownloads } from "@/hooks/useToolDownloads";
import { ControlOptions } from "@/components/create/ControlOptions";
import { GuidanceFields } from "@/components/create/GuidanceFields";
import { LayeredPanel } from "@/components/create/LayeredPanel";
import { SavedSettingsPanel } from "@/components/create/SavedSettingsPanel";
import { ScheduledLoraPanel } from "@/components/create/ScheduledLoraPanel";
import { OptionGroups } from "@/components/templates/OptionGroups";
import { TemplateOptionField } from "@/components/templates/TemplateOptionField";
import { OptionList } from "@/components/templates/OptionList";
import { RouteStatus } from "@/components/workspace/RouteStatus";
import { useWorkspaceStore } from "@/stores/useWorkspaceStore";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { MediaDropZone } from "@/components/ui/MediaDropZone";
import { SliderNumberField } from "@/components/ui/SliderNumberField";
import { ChosenLoras, STARTING_STRENGTH } from "@/components/workspace/ChosenLoras";
import { SavedSizeRow } from "@/components/workspace/SavedSizeRow";
import { ImagePromptToolsPanel } from "@/components/workspace/ImagePromptToolsPanel";
import { SamplingPanel } from "@/components/workspace/SamplingPanel";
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
} from "@/lib/workspaceCapabilities";
import { useAppStore } from "@/stores/useAppStore";
import { onSegmentedKeyDown } from "@/lib/segmented";
import { REVEAL_FIELD } from "@/lib/revealField";
import { loraMatchesFamily } from "@/lib/resourceHelpers";

const CONDITIONING_FIELDS = ["refAdapterImg", "gligenBoxes", "workflowInputs"];

type InspectorTab = "main" | "models" | "conditioning" | "prompt";
/** The style that adds the chosen LoRAs' trigger words (style_catalog.py). */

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
  const primaryOptions = shownOptions(caps.primaryTemplateOptions, templateRead);
  const advancedOptions = shownOptions(caps.advancedTemplateOptions, templateRead);
  const pushToast = useAppStore((s) => s.pushToast);
  const setTab = useAppStore((s) => s.setTab);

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
      label: cost
        ? downloadLabel({ label: name, bytes: cost.bytes, vram_bytes: cost.vram_bytes }, t)
        : name,
    };
  };
  const cfgModes = activeConfig?.family_flags?.cfg_guidance_modes || ["Off"];
  const cnPresetTypes = activeConfig?.controlnet_preset_types || {};
  const cnType = cnPresetTypes[draft.cnSelection];
  const outputFormats = activeConfig?.output_formats || {
    png: { bit_depths: ["8-bit"], color_spaces: ["sRGB"] },
  };
  const outputFormatOptions = outputFormats[draft.outputFormat];
  const guidanceFieldList = activeConfig?.guidance_fields || [];

  // A style's readable name ("Anime" for "Style: sai-anime") in the UI language.
  const styleName = (style: string) =>
    t(
      styleCatalog[style]?.label ||
        (style.includes(": ") ? style.split(": ").slice(1).join(": ") : style),
    );
  const groupedStyles = useMemo(() => {
    const query = styleSearch.trim().toLowerCase();
    const groups: Record<string, string[]> = {};
    for (const style of bootstrap?.styles || []) {
      // Found by its id or by the name shown for it.
      if (
        query &&
        !style.toLowerCase().includes(query) &&
        !styleName(style).toLowerCase().includes(query)
      )
        continue;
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
    const q = loraSearch.trim().toLowerCase();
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
      .filter(
        (l) =>
          !q ||
          l.toLowerCase().includes(q) ||
          (loraInfo?.[l]?.display_name || "").toLowerCase().includes(q),
      )
      .slice(0, 80);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bootstrap?.loras, loraSearch, loraInfo, matchingLoras, currentFamily, loraFit]);

  const filteredEmbeddings = useMemo(() => {
    const q = embeddingSearch.trim().toLowerCase();
    return (bootstrap?.embeddings || [])
      .filter((e) => !q || e.toLowerCase().includes(q))
      .slice(0, 80);
  }, [bootstrap?.embeddings, embeddingSearch]);

  const applyRecommendedSize = (cfg: ModelConfigPayload | null) => {
    if (!cfg?.recommendedResolution) return;
    onUpdateDraft({
      aspectRatio: cfg.recommendedResolution,
      width: cfg.recommendedSize?.[0] ?? draft.width,
      height: cfg.recommendedSize?.[1] ?? draft.height,
    });
  };

  const handleResolutionPick = (val: string) => {
    const patch: Partial<WorkspaceDraft> = { aspectRatio: val, followSize: false };
    if (val !== "Custom...") {
      const match = val.match(/^(\d+)\s*[×x]\s*(\d+)/i);
      if (match) {
        patch.width = Number(match[1]);
        patch.height = Number(match[2]);
      }
    }
    onUpdateDraft(patch);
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
            image_number: draft.imageNumber,
            seed_random: draft.randomSeed,
            seed: draft.seed,
            auto_negative_prompt: draft.autoNegative,
            output_format: draft.outputFormat,
            output_bit_depth: draft.outputBitDepth || undefined,
            output_color_space: draft.outputColorSpace || undefined,
            style: draft.selectedStyles,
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
                <span className="px-1 rounded-full bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] text-[0.625rem]">
                  {count}
                </span>
              )}
            </button>
          ))}
        </div>
      </div>

      <div className="flex-1 min-h-0 overflow-y-auto p-3.5 space-y-3">
        {tab === "main" && (
          <>
            {/* Model & Workflow */}
            <div className="space-y-2" data-rf-field="checkpoint config">
              <div className="flex items-center justify-between gap-2">
                <label className="text-xs font-semibold text-[var(--rf-text-muted)]">
                  {t("Image model")}
                </label>
                {bootstrap && models.length === 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      setTab("models");
                      setModelsSubTab("models");
                    }}
                    className="text-[0.6875rem] text-[var(--rf-accent)] hover:underline flex items-center gap-1 cursor-pointer"
                  >
                    <Boxes className="w-3 h-3" />
                    {t("Browse models")}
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
                          className={`rounded-lg border px-1.5 py-1.5 text-xs cursor-pointer ${
                            chosen
                              ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent)] font-medium"
                              : "bg-[var(--rf-bg-input)] border-[var(--rf-border)] hover:border-[var(--rf-accent)]"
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
                  <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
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
                <p className="text-[0.6875rem] text-[var(--rf-text-dim)] leading-snug">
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
                    .join(" ")}
                </p>
              )}
              {caps.supportsWorkflowTemplates && activeConfig && (
                <div className="space-y-2 pt-1">
                  <label className="text-xs font-semibold text-[var(--rf-text-muted)] block">
                    {t("Workflow")}
                  </label>
                  <RfSelect
                    value={draft.selectedWorkflow}
                    onChange={(val) => onUpdateDraft({ selectedWorkflow: val })}
                    options={activeConfig.templates.workflows.map((w) => ({
                      value: w.value,
                      // Automatic names the workflow it will run for these inputs.
                      label:
                        !w.value && activeConfig.templates.active_mode
                          ? `${w.label} · ${activeConfig.templates.active_mode}`
                          : w.label,
                    }))}
                    className="w-full"
                  />
                  <RouteStatus
                    state={activeConfig.templates.route_state}
                    error={activeConfig.templates.route_error}
                    onRetry={onRetryRoute}
                  />
                </div>
              )}
            </div>

            {(primaryOptions.length > 0 || advancedOptions.length > 0) && (
              <CollapsibleSection
                title={t("Workflow options")}
                fields={["templateOptions"]}
                badgeCount={counts.template}
                defaultOpen={primaryOptions.length > 0}
                onReset={() => onResetSection("template")}
              >
                {/* While Automatic's workflow is being worked out (or could not
                    be), the last confirmed settings show but cannot be changed. */}
                <div
                  inert={Boolean(activeConfig?.templates.route_state)}
                  className={`space-y-3 ${activeConfig?.templates.route_state ? "opacity-50" : ""}`}
                >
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
                  {advancedOptions.length > 0 && (
                    <CollapsibleSection title={t("Advanced options")}>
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
                    </CollapsibleSection>
                  )}
                </div>
              </CollapsibleSection>
            )}

            {caps.supportsLayered && (
              <div className="rf-panel rounded-xl p-3">
                <LayeredPanel
                  layers={draft.qwenLayerCount}
                  onLayers={(qwenLayerCount) => onUpdateDraft({ qwenLayerCount })}
                  source={draft.layerSource}
                  onSource={(layerSource) => onUpdateDraft({ layerSource })}
                />
              </div>
            )}

            {/* Size & Aspect Ratio */}
            <div className="rf-panel rounded-xl p-3 space-y-2.5">
              <div className="text-xs font-semibold text-[var(--rf-text-muted)]">{t("Size")}</div>
              <RfSelect
                size="sm"
                value={draft.aspectRatio}
                onChange={handleResolutionPick}
                options={resolutions.map((size) => {
                  const shape = sizeShape(size);
                  const plain = size
                    .replace(" · ComfyUI preset", "")
                    .replace(" (ComfyUI preset)", "");
                  return { value: size, label: shape ? `${plain} · ${t(shape)}` : t(plain) };
                })}
                className="w-full"
              />
              <div className="flex items-center gap-2">
                <input
                  type="number"
                  min={64}
                  max={8192}
                  step={8}
                  value={draft.width}
                  onChange={(e) =>
                    onUpdateDraft({
                      aspectRatio: "Custom...",
                      followSize: false,
                      width: Number(e.target.value),
                    })
                  }
                  className="rf-input w-full px-2.5 py-1.5 text-xs"
                  aria-label={t("Width")}
                />
                <button
                  type="button"
                  onClick={() =>
                    onUpdateDraft({
                      aspectRatio: "Custom...",
                      followSize: false,
                      width: draft.height,
                      height: draft.width,
                    })
                  }
                  className="rf-btn-secondary p-1.5 shrink-0 cursor-pointer"
                  title={t("Swap width and height")}
                >
                  <ArrowLeftRight className="w-3.5 h-3.5" />
                </button>
                <input
                  type="number"
                  min={64}
                  max={8192}
                  step={8}
                  value={draft.height}
                  onChange={(e) =>
                    onUpdateDraft({
                      aspectRatio: "Custom...",
                      followSize: false,
                      height: Number(e.target.value),
                    })
                  }
                  className="rf-input w-full px-2.5 py-1.5 text-xs"
                  aria-label={t("Height")}
                />
              </div>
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
              <label className="flex items-center gap-2 text-[0.6875rem] text-[var(--rf-text-muted)] cursor-pointer">
                <input
                  type="checkbox"
                  checked={draft.followSize}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    onUpdateDraft({ followSize: checked });
                    if (checked) applyRecommendedSize(activeConfig);
                  }}
                  className="accent-[var(--rf-accent)]"
                />
                {t("Follow model recommended size")}
              </label>
            </div>

            {/* Image Count & Seed */}
            <div className="rf-panel rounded-xl p-3 space-y-2.5">
              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                    {t("Image number")}
                  </label>
                  <input
                    type="number"
                    aria-label={t("Image number")}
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
                    className="rf-input w-full px-2.5 py-1.5 text-xs"
                  />
                  {draft.imageNumber === 0 && (
                    <span className="block mt-1 text-[0.6875rem] text-[var(--rf-text-muted)]">
                      {t("0 keeps making images until you press Stop.")}
                    </span>
                  )}
                </div>
                <div>
                  <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                    {t("Seed")}
                  </label>
                  <div className="flex items-stretch gap-1">
                    {/* A random seed shows "Random", not a stale number that reads as
                        the seed this run will use. */}
                    <input
                      type="number"
                      aria-label={t("Seed")}
                      value={draft.randomSeed ? "" : draft.seed}
                      placeholder={draft.randomSeed ? t("Random") : undefined}
                      disabled={draft.randomSeed}
                      onChange={(e) => onUpdateDraft({ seed: Number(e.target.value) })}
                      className="rf-input w-full min-w-0 px-2.5 py-1.5 text-xs disabled:opacity-60"
                    />
                    <button
                      type="button"
                      aria-pressed={draft.randomSeed}
                      onClick={() => onUpdateDraft({ randomSeed: !draft.randomSeed })}
                      title={t("Random seed")}
                      className={`px-2 rounded border cursor-pointer shrink-0 ${
                        draft.randomSeed
                          ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent)]"
                          : "rf-btn-secondary"
                      }`}
                    >
                      <Dices className="w-3.5 h-3.5" />
                    </button>
                    {lastSeed !== null && Number.isFinite(lastSeed) && (
                      <button
                        type="button"
                        onClick={() => onUpdateDraft({ seed: lastSeed, randomSeed: false })}
                        title={t("Reuse last seed")}
                        className="px-2 rounded border rf-btn-secondary cursor-pointer shrink-0"
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>
                </div>
              </div>
            </div>

            {/* Sampling */}
            <SamplingPanel
              checkpoint={draft.checkpoint}
              config={activeConfig}
              performancePreset={draft.performancePreset}
              workflow={draft.selectedWorkflow}
              turbo={turboIsOn(
                [...caps.primaryTemplateOptions, ...caps.advancedTemplateOptions],
                draft.templateValues,
              )}
              onPerformanceChange={(performancePreset) => onUpdateDraft({ performancePreset })}
              onConfigUpdated={onConfigUpdated}
            />

            {/* Sampling & Model Guidance (capability-gated) */}
            <CollapsibleSection
              title={t("Sampling & model guidance")}
              badgeCount={counts.guidance}
              onReset={() => onResetSection("guidance")}
            >
              {caps.supportsUsesCfg && cfgModes.length > 1 && (
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                      {t("CFG guidance")}
                    </label>
                    <RfSelect
                      size="sm"
                      value={draft.cfgGuidanceMode}
                      onChange={(cfgGuidanceMode) => onUpdateDraft({ cfgGuidanceMode })}
                      options={cfgModes}
                      className="w-full"
                    />
                  </div>
                  <div>
                    <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                      {t("PAG scale")}
                    </label>
                    <input
                      type="number"
                      placeholder={t("Off")}
                      step={0.5}
                      value={draft.pagScale}
                      onChange={(e) => onUpdateDraft({ pagScale: e.target.value })}
                      className="rf-input w-full px-2 py-1 text-xs"
                    />
                  </div>
                </div>
              )}

              <div className="grid grid-cols-2 gap-2">
                {caps.supportsSamplingShift && (
                  <div>
                    <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                      {t("Sampling shift")}
                    </label>
                    <input
                      type="number"
                      placeholder={t("Auto")}
                      step={0.1}
                      value={draft.samplingShift}
                      onChange={(e) => onUpdateDraft({ samplingShift: e.target.value })}
                      className="rf-input w-full px-2 py-1 text-xs"
                    />
                  </div>
                )}
                <div className={caps.supportsSamplingShift ? "" : "col-span-2"}>
                  <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                    {t("Resize mode")}
                  </label>
                  <RfSelect
                    size="sm"
                    value={draft.imageResizeMode}
                    onChange={(imageResizeMode) => onUpdateDraft({ imageResizeMode })}
                    options={[
                      { value: "preserve", label: "Preserve" },
                      { value: "pad", label: "Pad" },
                      { value: "crop", label: "Crop" },
                    ]}
                    className="w-full"
                  />
                </div>
              </div>

              <div className="flex flex-wrap gap-3 text-xs">
                <label className="flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={draft.freeuV2}
                    onChange={(e) => onUpdateDraft({ freeuV2: e.target.checked })}
                    className="accent-[var(--rf-accent)]"
                  />
                  <span>FreeU v2</span>
                </label>
                <label className="flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={draft.diffDiffusion}
                    onChange={(e) => onUpdateDraft({ diffDiffusion: e.target.checked })}
                    className="accent-[var(--rf-accent)]"
                  />
                  <span>{t("Differential diffusion")}</span>
                </label>
                {caps.supportsTiledVae && (
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={draft.vaeTiled}
                      onChange={(e) => onUpdateDraft({ vaeTiled: e.target.checked })}
                      className="accent-[var(--rf-accent)]"
                    />
                    <span>Tiled VAE</span>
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
                  onUpdateDraft((d) => ({ ...d, guidanceValues: { ...d.guidanceValues, [k]: v } }))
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

            {/* Upscale (with wider non-truncating factor dropdown) */}
            <div className="rf-panel rounded-xl p-3 space-y-2">
              <div className="flex items-center justify-between">
                <label className="text-xs font-semibold text-[var(--rf-text-muted)]">
                  {t("Upscale")}
                </label>
                {counts.upscale > 0 && (
                  <button
                    type="button"
                    onClick={() => onResetSection("upscale")}
                    className="text-[0.6875rem] text-[var(--rf-accent)] hover:underline cursor-pointer"
                  >
                    {t("Reset")}
                  </button>
                )}
              </div>
              <div className="flex gap-2">
                <RfSelect
                  size="sm"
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
                <div className="space-y-1">
                  <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block">
                    {t("Upscale target")}
                  </label>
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
                </div>
              )}
            </div>

            {/* Hires Fix */}
            {caps.supportsHires && (
              <CollapsibleSection
                title={
                  draft.hiresEnabled ? `${t("Hires fix")} (${draft.hiresScale}×)` : t("Hires fix")
                }
                badgeCount={counts.hires}
                onReset={() => onResetSection("hires")}
              >
                <label className="flex items-center gap-2 text-xs cursor-pointer">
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
                    className="accent-[var(--rf-accent)]"
                  />
                  <span>{t("Enable two-pass Hires Fix")}</span>
                </label>
                <label className="flex items-start gap-2 text-xs cursor-pointer">
                  <input
                    type="checkbox"
                    checked={draft.faceDetail}
                    onChange={(e) => onUpdateDraft({ faceDetail: e.target.checked })}
                    className="accent-[var(--rf-accent)] mt-0.5"
                  />
                  <span>
                    {t("Refine faces")}
                    <span className="block text-[0.6875rem] text-[var(--rf-text-dim)]">
                      {t(
                        "Draws each face again on its own for sharper eyes and lines. Works with or without Hires Fix; takes about half a minute per face.",
                      )}
                    </span>
                  </span>
                </label>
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
                  defaultValue={draft.hiresUpscaler === "Latent" ? LATENT_DENOISE : UPSCALER_DENOISE}
                  onChange={(hiresDenoise) => onUpdateDraft({ hiresDenoise })}
                />
                {draft.hiresUpscaler !== "Latent" && (
                  <p className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t("0.3 keeps faces and lines as they are; higher values draw them anew.")}
                  </p>
                )}
                <SliderNumberField
                  label={t("Steps")}
                  value={draft.hiresSteps}
                  min={1}
                  max={200}
                  step={1}
                  defaultValue={20}
                  onChange={(hiresSteps) => onUpdateDraft({ hiresSteps })}
                />
                <div className="space-y-1">
                  <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block">
                    {t("Upscaler")}
                  </label>
                  <RfSelect
                    size="sm"
                    value={draft.hiresUpscaler}
                    onChange={(hiresUpscaler) =>
                      onUpdateDraft((d) => ({ ...d, ...withHiresUpscaler(d, hiresUpscaler) }))
                    }
                    options={hiresChoices.map(upscalerOption)}
                    className="w-full"
                  />
                </div>
                <GuidanceFields
                  fields={guidanceFieldList}
                  group="hires"
                  values={draft.guidanceValues}
                  onChange={(key, val) =>
                    onUpdateDraft((d) => ({
                      ...d,
                      guidanceValues: { ...d.guidanceValues, [key]: val },
                    }))
                  }
                />
              </CollapsibleSection>
            )}

            {/* Styles */}
            <CollapsibleSection
              title={`${t("Styles")} (${draft.selectedStyles.length})`}
              badgeCount={draft.selectedStyles.length}
              defaultOpen
              onReset={() => onUpdateDraft({ selectedStyles: [] })}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="rf-segmented !p-0.5 text-[0.625rem]">
                  {(["cards", "compact"] as const).map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => setStyleViewMode(mode)}
                      data-active={styleViewMode === mode ? "true" : "false"}
                      className="rf-segmented-btn !min-h-[22px] !px-2 !text-[0.625rem] capitalize"
                    >
                      {t(mode === "cards" ? "Cards" : "Compact")}
                    </button>
                  ))}
                </div>
                {draft.selectedStyles.length > 0 && (
                  <button
                    type="button"
                    onClick={async () => {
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
                    }}
                    className="text-[0.6875rem] text-[var(--rf-accent)] hover:underline cursor-pointer"
                  >
                    {t("Bake into prompt")}
                  </button>
                )}
              </div>
              <div className="relative">
                <Search className="w-3.5 h-3.5 absolute left-2.5 top-2 text-[var(--rf-text-dim)]" />
                <input
                  type="text"
                  value={styleSearch}
                  onChange={(e) => setStyleSearch(e.target.value)}
                  placeholder={t("Search styles...")}
                  className="rf-input w-full pl-8 pr-2.5 py-1 text-xs"
                />
              </div>
              <div
                className={`${styleViewMode === "cards" ? "max-h-96" : "max-h-52"} overflow-y-auto space-y-2 pr-1`}
              >
                {Object.entries(groupedStyles).map(([cat, list]) => (
                  <div key={cat}>
                    <div className="text-[0.625rem] uppercase tracking-wider text-[var(--rf-text-dim)] mb-1">
                      {t(cat)}
                    </div>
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
                              <div className="px-1.5 py-1 text-[0.625rem] leading-tight truncate font-medium">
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
                              className={`px-2 py-0.5 rounded text-[0.6875rem] border cursor-pointer ${
                                active
                                  ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent)]"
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
                <label className="flex items-center gap-2 text-xs cursor-pointer">
                  <input
                    type="checkbox"
                    checked={draft.autoNegative}
                    onChange={(e) => onUpdateDraft({ autoNegative: e.target.checked })}
                    className="accent-[var(--rf-accent)]"
                  />
                  <span>{t("Automatic negative prompt")}</span>
                </label>
              )}

              <div>
                <label className="block text-[0.6875rem] text-[var(--rf-text-muted)] mb-1">
                  {t("Output format")}
                </label>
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
              </div>

              {outputFormatOptions && (
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="block text-[0.6875rem] text-[var(--rf-text-muted)] mb-1">
                      {t("Bit depth")}
                    </label>
                    <RfSelect
                      size="sm"
                      value={draft.outputBitDepth || outputFormatOptions.bit_depths[0]}
                      onChange={(outputBitDepth) => onUpdateDraft({ outputBitDepth })}
                      options={outputFormatOptions.bit_depths}
                      className="w-full"
                    />
                  </div>
                  {outputFormatOptions.color_spaces.length > 1 && (
                    <div>
                      <label className="block text-[0.6875rem] text-[var(--rf-text-muted)] mb-1">
                        {t("Colour space")}
                      </label>
                      <RfSelect
                        size="sm"
                        value={draft.outputColorSpace || outputFormatOptions.color_spaces[0]}
                        onChange={(outputColorSpace) => onUpdateDraft({ outputColorSpace })}
                        options={outputFormatOptions.color_spaces}
                        className="w-full"
                      />
                    </div>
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
                className="rf-btn-secondary w-full py-2 text-xs flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Save className="w-3.5 h-3.5" />
                {t("Save current defaults")}
              </button>
            </CollapsibleSection>
          </>
        )}

        {tab === "models" && (
          <div className="space-y-3">
            <div className="flex gap-1 bg-[var(--rf-bg-input)] p-1 rounded-lg border border-[var(--rf-border)] text-xs">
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
                  className={`flex-1 py-1 rounded text-center cursor-pointer ${
                    modelsSubTab === id
                      ? "bg-[var(--rf-surface)] text-[var(--rf-text)] font-medium"
                      : "text-[var(--rf-text-muted)]"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            {modelsSubTab !== "components" && (
              <div className="flex items-center justify-between gap-2">
                {modelsSubTab === "loras" ? (
                  <label className="flex items-center gap-1.5 text-xs text-[var(--rf-text-muted)] cursor-pointer select-none">
                    <input
                      type="checkbox"
                      checked={matchingLoras}
                      onChange={(event) => setMatchingLoras(event.target.checked)}
                    />
                    <span>{t("Only LoRAs that fit this model")}</span>
                  </label>
                ) : (
                  <span />
                )}
                <div className="rf-segmented shrink-0">
                  <button
                    type="button"
                    onClick={() => setViewMode("cards")}
                    data-active={cardView ? "true" : "false"}
                    title={t("Cards")}
                    className="rf-segmented-btn px-2 py-1 text-[0.6875rem] flex items-center gap-1"
                  >
                    <LayoutGrid className="w-3 h-3" />
                    <span>{t("Cards")}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setViewMode("compact")}
                    data-active={!cardView ? "true" : "false"}
                    title={t("Compact")}
                    className="rf-segmented-btn px-2 py-1 text-[0.6875rem] flex items-center gap-1"
                  >
                    <List className="w-3 h-3" />
                    <span>{t("Compact")}</span>
                  </button>
                </div>
              </div>
            )}
            {modelsSubTab === "models" && (
              <div className="space-y-2">
                <div className="relative">
                  <Search className="w-3.5 h-3.5 absolute left-2.5 top-2 text-[var(--rf-text-dim)]" />
                  <input
                    type="text"
                    value={modelSearch}
                    onChange={(e) => setModelSearch(e.target.value)}
                    placeholder={t("Search models...")}
                    className="rf-input w-full pl-8 pr-2.5 py-1.5 text-xs"
                  />
                </div>
                {models.length === 0 && (
                  <div className="text-xs text-[var(--rf-text-dim)]">
                    {t("No image models installed")}
                  </div>
                )}
                <div className={resourceGrid}>
                  {models
                    .filter((m) => {
                      const q = modelSearch.trim().toLowerCase();
                      return (
                        !q ||
                        m.value.toLowerCase().includes(q) ||
                        String(m.label || "")
                          .toLowerCase()
                          .includes(q)
                      );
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
                              <span className="absolute top-1 left-1 px-1 py-0.5 rounded bg-black/70 text-[0.5625rem] text-white">
                                {info.family}
                              </span>
                            )}
                          </span>
                          <span
                            className={`min-w-0 flex-1 ${cardView ? "px-2 py-1.5 flex flex-col justify-between gap-0.5" : ""}`}
                          >
                            <span
                              className={`block text-[0.6875rem] font-medium ${cardView ? "line-clamp-2" : "truncate"}`}
                            >
                              {title}
                            </span>
                            {!cardView && info?.family && (
                              <span className="block truncate text-[0.625rem] text-[var(--rf-text-dim)]">
                                {info.family}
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
                  <label className="flex items-start gap-2 text-xs cursor-pointer">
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
                      className="mt-0.5 accent-[var(--rf-accent)]"
                    />
                    <span>
                      {t("Add trigger words and character looks when generating")}
                      <span className="block text-[0.6875rem] text-[var(--rf-text-dim)]">
                        {t(
                          "Goes in front of your prompt. What you write yourself wins: a red dress replaces the usual clothes.",
                        )}
                      </span>
                    </span>
                  </label>
                )}

                <div className="relative">
                  <Search className="w-3.5 h-3.5 absolute left-2.5 top-2 text-[var(--rf-text-dim)]" />
                  <input
                    type="text"
                    value={loraSearch}
                    onChange={(e) => setLoraSearch(e.target.value)}
                    placeholder={t("Search LoRAs...")}
                    className="rf-input w-full pl-8 pr-2.5 py-1.5 text-xs"
                  />
                </div>

                {activeConfig?.family && filteredLoras.length > 0 && (
                  <button
                    type="button"
                    onClick={() =>
                      useAppStore.getState().openModels("images", true, "Civitai", {
                        category: "LoRAs",
                        base: activeConfig.family,
                      })
                    }
                    className="text-[0.6875rem] text-[var(--rf-accent)] hover:underline cursor-pointer"
                  >
                    {t("More LoRAs for {model} on Civitai", { model: activeConfig.family })}
                  </button>
                )}
                <div className={resourceGrid}>
                  {filteredLoras.length === 0 && (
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
                        className="text-[var(--rf-accent)] hover:underline cursor-pointer"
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
                            ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent)]"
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
                            <span className="absolute top-1 left-1 px-1 py-0.5 rounded bg-black/70 text-[0.5625rem] text-white">
                              {meta.family}
                            </span>
                          )}
                          {matchingLoras && fitFor(name) === "unknown" && (
                            <span
                              className="absolute top-1 right-1 px-1 py-0.5 rounded bg-amber-500/80 text-[0.5625rem] text-black"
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
                            className={`block text-[0.6875rem] font-medium ${cardView ? "line-clamp-2" : "truncate"}`}
                          >
                            {meta?.display_name || name}
                          </span>
                          {(meta?.trigger_words?.length ?? 0) > 0 && (
                            <span className="block truncate text-[0.625rem] text-[var(--rf-text-dim)]">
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
                <div className="relative">
                  <Search className="w-3.5 h-3.5 absolute left-2.5 top-2 text-[var(--rf-text-dim)]" />
                  <input
                    type="text"
                    value={embeddingSearch}
                    onChange={(e) => setEmbeddingSearch(e.target.value)}
                    placeholder={t("Search embeddings...")}
                    className="rf-input w-full pl-8 pr-2.5 py-1.5 text-xs"
                  />
                </div>
                <div className={resourceGrid}>
                  {filteredEmbeddings.length === 0 && (
                    <div className="col-span-full text-xs text-[var(--rf-text-dim)]">
                      {t("No embeddings installed")}{" "}
                      <button
                        type="button"
                        onClick={() =>
                          useAppStore.getState().openModels("images", true, "Civitai", {
                            category: "Embeddings",
                            base: activeConfig?.family || "",
                          })
                        }
                        className="text-[var(--rf-accent)] hover:underline cursor-pointer"
                      >
                        {t("Browse models")}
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
                              <span className="absolute top-1 left-1 px-1.5 py-0.5 rounded bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] text-[0.625rem]">
                                {sessionEntry.target === "negative" ? t("Negative") : t("Positive")}
                              </span>
                            )}
                          </span>
                          <div
                            className={`flex items-center justify-between gap-1 min-w-0 ${cardView ? "px-2 pt-1.5" : "flex-1"}`}
                          >
                            <span
                              className={`min-w-0 font-medium text-[0.6875rem] flex-1 ${cardView ? "line-clamp-2" : "truncate"}`}
                              title={name}
                            >
                              {embInfo?.display_name || name}
                            </span>
                            {!cardView && sessionEntry && (
                              <span className="px-1.5 py-0.5 rounded bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] text-[0.625rem] shrink-0">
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
                            className="flex-1 min-w-[5.5rem]"
                          />
                          <button
                            type="button"
                            onClick={() => activateEmbedding(name)}
                            className="rf-btn-secondary px-2 py-1 text-[0.6875rem] cursor-pointer shrink-0"
                          >
                            {t("Activate")}
                          </button>
                          {sessionEntry && (
                            <button
                              type="button"
                              onClick={() => removeEmbedding(name)}
                              className="rf-btn-secondary px-2 py-1 text-[0.6875rem] cursor-pointer shrink-0"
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
                <div className="rf-panel rounded-xl p-3 space-y-2 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold flex items-center gap-1.5">
                      <Layers className="w-3.5 h-3.5" />
                      {t("Checkpoint components")}
                    </span>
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
                          className="text-[0.6875rem] text-[var(--rf-accent)] hover:underline cursor-pointer"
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
                    <ul className="space-y-1 text-[0.6875rem] text-[var(--rf-text-muted)]">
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
                    <div className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                      {t("All components embedded or unavailable offline.")}
                    </div>
                  ) : (
                    // Each slot with its size and the other installed files that fit it;
                    // a choice is saved for this model and the config is read again.
                    <ComponentSlots
                      checkpoint={draft.checkpoint}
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
                  <div className="rf-panel rounded-xl p-3 space-y-2 text-xs">
                    <div className="font-semibold text-[var(--rf-text-muted)]">
                      {t("Local YAML checkpoint recipe")}
                    </div>
                    <div className="flex items-center gap-1.5">
                      <input
                        type="text"
                        value={draft.modelRecipePath}
                        onChange={(e) => onUpdateDraft({ modelRecipePath: e.target.value })}
                        placeholder="/path/to/checkpoint.yaml"
                        className="rf-input flex-1 min-w-0 px-2.5 py-1.5 text-xs"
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
                        className="rf-btn-secondary px-2 py-1.5 text-[0.6875rem] cursor-pointer shrink-0"
                      >
                        {t("Browse")}
                      </button>
                      {draft.modelRecipePath.trim() && (
                        <button
                          type="button"
                          onClick={() => onUpdateDraft({ modelRecipePath: "" })}
                          className="p-1 text-[var(--rf-danger)] cursor-pointer"
                          title={t("Clear")}
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                    {draft.modelRecipePath.trim() && (
                      <RfSelect
                        size="sm"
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

            {caps.supportsRefiner && (
              <CollapsibleSection
                title="SDXL Refiner"
                badgeCount={draft.refinerModel ? 1 : 0}
                onReset={() => onUpdateDraft({ refinerModel: "", refinerSwitch: 0.8 })}
              >
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                      SDXL Refiner
                    </label>
                    <ToolModelSelect
                      value={draft.refinerModel}
                      onChange={(refinerModel) => onUpdateDraft({ refinerModel })}
                      installed={[
                        { value: "", label: t("Off") },
                        ...(activeConfig?.refiner_models || []).map((r) => ({
                          value: r,
                          label: r,
                        })),
                      ]}
                      downloads={tools.refiner}
                      onDownloaded={(refinerModel) => onUpdateDraft({ refinerModel })}
                    />
                  </div>
                  <div>
                    <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                      {t("Switch at")}
                    </label>
                    <input
                      type="number"
                      min={0.1}
                      max={0.99}
                      step={0.05}
                      value={draft.refinerSwitch}
                      onChange={(e) => onUpdateDraft({ refinerSwitch: Number(e.target.value) })}
                      className="rf-input w-full px-2 py-1 text-xs"
                    />
                  </div>
                </div>
              </CollapsibleSection>
            )}

            {/* No SDXL GLIGEN or hypernetwork is published to download: say where a
                file of your own goes instead of hiding the feature. */}
            {caps.supportsGligenHypernetwork &&
              ((activeConfig?.hypernetwork_models || []).length === 0 ||
                (activeConfig?.gligen_models || []).length === 0) && (
                <p className="text-[0.6875rem] text-[var(--rf-text-dim)] px-1">
                  {t(
                    "GLIGEN layouts and hypernetworks need an SDXL file of your own: none is published to download. Put it in models/gligen or models/hypernetworks and it appears here.",
                  )}
                </p>
              )}
            {caps.supportsGligenHypernetwork &&
              (activeConfig?.hypernetwork_models || []).length > 0 && (
                <CollapsibleSection
                  title={t("Hypernetwork")}
                  badgeCount={draft.hypernetworkModel ? 1 : 0}
                  onReset={() => onUpdateDraft({ hypernetworkModel: "", hypernetworkStrength: 1 })}
                >
                  <RfSelect
                    size="sm"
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
                      onChange={(hypernetworkStrength) => onUpdateDraft({ hypernetworkStrength })}
                    />
                  )}
                </CollapsibleSection>
              )}
          </div>
        )}

        {tab === "conditioning" && (
          <div className="space-y-3 text-xs">
            {/* Reference Images */}
            <CollapsibleSection
              title={t("Reference images")}
              badgeCount={draft.referenceImages.length}
              onReset={() => onUpdateDraft({ referenceImages: [] })}
            >
              <label className="rf-btn-secondary w-full py-1.5 flex items-center justify-center gap-1.5 cursor-pointer">
                <ImagePlus className="w-3.5 h-3.5" />
                <span>{t("Add reference image")}</span>
                <input
                  type="file"
                  accept="image/*"
                  multiple
                  className="hidden"
                  onChange={async (e) => {
                    const files = Array.from(e.target.files || []);
                    for (const file of files) {
                      const up = await uploadMedia(file);
                      onUpdateDraft((d) => ({
                        ...d,
                        referenceImages: [
                          ...d.referenceImages,
                          { path: up.path, url: mediaUrl(up.url) },
                        ],
                      }));
                    }
                  }}
                />
              </label>
              <p className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                {t(
                  'The model looks at these while it draws. Say what to keep from them, for example "the same girl on a bicycle".',
                )}
              </p>
              {draft.referenceImages.length > 0 && (
                <div className="flex flex-wrap gap-2">
                  {draft.referenceImages.map((ref, idx) => (
                    <div key={ref.path} className="relative w-16 h-16">
                      <img
                        src={ref.url}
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
                        className="absolute -top-1 -right-1 w-4 h-4 rounded-full bg-[var(--rf-danger)] text-white flex items-center justify-center text-[0.625rem] cursor-pointer"
                      >
                        ×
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
              badgeCount={draft.img2imgPath || draft.cnSelection !== "None" ? 1 : 0}
              defaultOpen
              onReset={() => onResetSection("conditioning")}
            >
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

              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                    {t("Tool preset")}
                  </label>
                  <RfSelect
                    size="sm"
                    value={draft.cnSelection}
                    onChange={(cnSelection) => onUpdateDraft({ cnSelection })}
                    options={[
                      { value: "None", label: "None" },
                      ...(activeConfig?.controlnet_presets || bootstrap?.controlnet_presets || [])
                        .filter((p) => p !== "None")
                        .map((p) => ({
                          value: p,
                          label: cnPresetTypes[p] ? controlCost(`cn_${cnPresetTypes[p]}`, p) : p,
                        })),
                    ]}
                    className="w-full"
                  />
                </div>
                <div>
                  <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                    {t("Control recipe")}
                  </label>
                  <RfSelect
                    size="sm"
                    value={draft.controlRecipe}
                    onChange={(controlRecipe) => onUpdateDraft({ controlRecipe })}
                    options={[
                      { value: "ordinary", label: "Ordinary" },
                      ...(activeConfig?.control_recipes || [])
                        .filter((r) => r !== "ordinary")
                        .map((r) => ({
                          value: r,
                          label: r === "ordinary" ? r : recipeCost(r, r),
                        })),
                    ]}
                    className="w-full"
                  />
                </div>
              </div>

              {((activeConfig?.controlnet_models || []).length > 0 ||
                (controlDownloads?.length ?? 0) > 0) && (
                <div>
                  <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                    {t("ControlNet model")}
                  </label>
                  <ToolModelSelect
                    value={draft.cnModel}
                    onChange={(cnModel) => onUpdateDraft({ cnModel })}
                    installed={[
                      { value: "", label: t("Auto") },
                      ...(activeConfig?.controlnet_models || []).map((m) => ({
                        value: m,
                        label: m,
                      })),
                    ]}
                    downloads={controlDownloads}
                    onDownloaded={(cnModel) => onUpdateDraft({ cnModel })}
                  />
                </div>
              )}

              <ControlOptions
                config={activeConfig}
                type={cnType}
                recipe={draft.controlRecipe}
                value={draft.controlOpts}
                onChange={(controlOpts) => onUpdateDraft({ controlOpts })}
              />

              <SliderNumberField
                label={t("Strength")}
                value={draft.cnSelection === "None" ? draft.img2imgStrength : draft.cnStrength}
                min={0.05}
                max={draft.cnSelection === "None" ? 1 : 2}
                step={0.05}
                onChange={(val) => onUpdateDraft({ img2imgStrength: val, cnStrength: val })}
              />
              {draft.cnSelection === "None" && draft.img2imgPath && (
                <p className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                  {t(keptAt(draft.img2imgStrength))}{" "}
                  {!isGuest &&
                    t("To change one thing exactly and keep the rest, use Edit & Inpaint.")}
                </p>
              )}

              {draft.cnSelection !== "None" && (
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
                    label={t("Stop")}
                    value={draft.cnStop}
                    min={0}
                    max={1}
                    step={0.05}
                    defaultValue={1}
                    onChange={(cnStop) => onUpdateDraft({ cnStop })}
                  />
                </div>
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
                  value={draft.refAdapterMode}
                  onChange={(refAdapterMode) =>
                    onUpdateDraft({
                      refAdapterMode,
                      refAdapterModel: "",
                      refAdapterVision: "",
                    })
                  }
                  options={activeConfig!.reference_adapter!.modes}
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
                      <p className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                        {t(
                          "PhotoMaker uses its native identity encoding. Include photomaker in your prompt.",
                        )}
                      </p>
                    ) : (
                      <>
                        <ToolModelSelect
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
                            className="rf-input flex-1 px-2 py-1 text-[0.6875rem]"
                          />
                          <button
                            type="button"
                            onClick={() =>
                              onUpdateDraft({
                                gligenBoxes: draft.gligenBoxes.filter((_, i) => i !== idx),
                              })
                            }
                            className="p-1 text-[var(--rf-danger)] cursor-pointer"
                          >
                            <X className="w-3 h-3" />
                          </button>
                        </div>
                        <div className="grid grid-cols-4 gap-1 text-[0.625rem]">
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
                              className="rf-input px-1.5 py-0.5"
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
                      className="rf-btn-secondary w-full py-1 text-[0.6875rem] cursor-pointer"
                    >
                      {t("+ Add bounding box")}
                    </button>
                  </div>
                )}
              </CollapsibleSection>
            )}
          </div>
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
