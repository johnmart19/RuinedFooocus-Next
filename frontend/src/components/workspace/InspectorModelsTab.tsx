import { Boxes, Layers, Search, X } from "lucide-react";
import { apiFetch, mediaUrl, pickFile } from "@/api/client";
import type {
  BootstrapPayload,
  InstalledModelItem,
  ModelConfigPayload,
  ToolDownload,
} from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { ComponentSlots } from "@/components/create/ComponentSlots";
import { ScheduledLoraPanel } from "@/components/create/ScheduledLoraPanel";
import { ToolModelSelect } from "@/components/editor/ToolModelSelect";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { IconButton } from "@/components/ui/IconButton";
import { SliderNumberField } from "@/components/ui/SliderNumberField";
import { ViewToggle } from "@/components/ui/ViewToggle";
import { ChosenLoras, STARTING_STRENGTH } from "@/components/workspace/ChosenLoras";
import { embeddingStem, type EmbeddingTargetChoice } from "@/components/workspace/inspectorHelpers";
import { useI18n } from "@/i18n/useI18n";
import { LORA_KEYWORDS, withLoras } from "@/lib/draftLoras";
import { familyLabel } from "@/lib/familyLabel";
import { formatSize } from "@/lib/formatSize";
import { hasWords } from "@/lib/hasWords";
import { onSegmentedKeyDown } from "@/lib/segmented";
import type { DerivedCapabilities, WorkspaceDraft } from "@/lib/workspaceCapabilities";
import { useAppStore } from "@/stores/useAppStore";

export interface InspectorModelsTabProps {
  bootstrap: BootstrapPayload | null;
  activeConfig: ModelConfigPayload | null;
  /** The workflow's Turbo switch is on. */
  turbo: boolean;
  caps: DerivedCapabilities;
  draft: WorkspaceDraft;
  models: Array<{ value: string; label: string }>;
  modelsSubTab: "models" | "loras" | "embeddings" | "components";
  setModelsSubTab: (tab: "models" | "loras" | "embeddings" | "components") => void;
  modelSearch: string;
  search: { value: string; set: (value: string) => void; hint: string };
  resourceView: "cards" | "compact";
  cardView: boolean;
  resourceGrid: string;
  setViewMode: (next: "cards" | "compact") => void;
  matchingLoras: boolean;
  setMatchingLoras: (value: boolean) => void;
  installedInfo: Record<string, InstalledModelItem> | null;
  loraInfo: Record<string, InstalledModelItem>;
  infoFor: (kind: string, name: string) => InstalledModelItem | undefined;
  fitFor: (name: string) => string | undefined;
  filteredLoras: string[];
  filteredEmbeddings: string[];
  embeddingTargets: Record<string, EmbeddingTargetChoice>;
  setEmbeddingTargets: React.Dispatch<React.SetStateAction<Record<string, EmbeddingTargetChoice>>>;
  sessionEmbeddings: Record<string, { target: "positive" | "negative"; token: string }>;
  activateEmbedding: (name: string) => void;
  removeEmbedding: (name: string) => void;
  componentDownloadPending: boolean;
  setComponentDownloadPending: (value: boolean) => void;
  missingComponentBytes: number;
  tools: Record<string, ToolDownload[] | undefined>;
  onUpdateDraft: (
    patch: Partial<WorkspaceDraft> | ((prev: WorkspaceDraft) => WorkspaceDraft),
  ) => void;
  onSelectCheckpoint: (ckpt: string) => void;
  onConfigUpdated: (cfg: ModelConfigPayload) => void;
}

export function InspectorModelsTab({
  bootstrap,
  activeConfig,
  turbo,
  caps,
  draft,
  models,
  modelsSubTab,
  setModelsSubTab,
  modelSearch,
  search,
  resourceView,
  cardView,
  resourceGrid,
  setViewMode,
  matchingLoras,
  setMatchingLoras,
  installedInfo,
  loraInfo,
  infoFor,
  fitFor,
  filteredLoras,
  filteredEmbeddings,
  embeddingTargets,
  setEmbeddingTargets,
  sessionEmbeddings,
  activateEmbedding,
  removeEmbedding,
  componentDownloadPending,
  setComponentDownloadPending,
  missingComponentBytes,
  tools,
  onUpdateDraft,
  onSelectCheckpoint,
  onConfigUpdated,
}: InspectorModelsTabProps) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);

  return (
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

      {/* What is chosen comes before the search: below a long list nobody finds it. */}
      {modelsSubTab === "loras" && (
        <div className="space-y-2.5">
          {draft.selectedLoras.length === 0 && (
            <p className="rf-hint">
              {t("A LoRA adds a character, a style or a look to your model. Click one to use it.")}
            </p>
          )}
          <ChosenLoras
            loras={draft.selectedLoras}
            info={loraInfo}
            prompt={draft.prompt}
            automatic={draft.selectedStyles.includes(LORA_KEYWORDS)}
            turbo={turbo}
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
        </div>
      )}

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
                  <span className={`min-w-0 flex-1 ${cardView ? "px-2 py-1.5 space-y-0.5" : ""}`}>
                    <span
                      className={`text-[0.8125rem] font-medium leading-snug ${cardView ? "line-clamp-2 wrap-anywhere" : "block truncate"}`}
                    >
                      {meta?.display_name || embeddingStem(name)}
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
                {bootstrap?.embeddings?.length ? t("No results") : t("No embeddings installed")}{" "}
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
                  <div className={`flex gap-2 ${cardView ? "flex-col flex-1" : "items-center"}`}>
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
                        {embInfo?.display_name || embeddingStem(name)}
                      </span>
                      {!cardView && sessionEntry && (
                        <span className="px-1.5 py-0.5 rounded bg-[var(--rf-accent-soft)] text-[var(--rf-accent-text)] text-xs shrink-0">
                          {sessionEntry.target === "negative" ? t("Negative") : t("Positive")}
                        </span>
                      )}
                    </div>
                  </div>
                  <div className={`flex flex-wrap items-center gap-1.5 ${cardView ? "p-2" : ""}`}>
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
                          error instanceof Error ? error.message : t("Download failed to start."),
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
                key={draft.checkpoint}
                checkpoint={draft.checkpoint}
                reused={draft.imageComponentOverrides}
                onReused={(imageComponentOverrides) => onUpdateDraft({ imageComponentOverrides })}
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
                  aria-label={t("Local YAML checkpoint recipe")}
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
                onReset={() => onUpdateDraft({ hypernetworkModel: "", hypernetworkStrength: 1 })}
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
                    onChange={(hypernetworkStrength) => onUpdateDraft({ hypernetworkStrength })}
                  />
                )}
              </CollapsibleSection>
            )}
        </div>
      )}
    </div>
  );
}
