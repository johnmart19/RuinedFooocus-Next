import { Fragment, useState } from "react";
import { Boxes, ChevronRight, Download, RotateCcw, Save, Search } from "lucide-react";
import { mediaUrl } from "@/api/client";
import type { BootstrapPayload, ModelConfigPayload } from "@/api/types";
import { OutputSizeHint } from "@/components/ui/OutputSizeHint";
import { upscaleFactor } from "@/lib/outputSize";
import { RfSelect } from "@/components/RfSelect";
import { GuidanceFields } from "@/components/create/GuidanceFields";
import { LayeredPanel } from "@/components/create/LayeredPanel";
import { SavedSettingsPanel } from "@/components/create/SavedSettingsPanel";
import { OptionGroups } from "@/components/templates/OptionGroups";
import { OptionList } from "@/components/templates/OptionList";
import { TemplateOptionField } from "@/components/templates/TemplateOptionField";
import { Badge } from "@/components/ui/Badge";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { IconButton } from "@/components/ui/IconButton";
import { SliderNumberField } from "@/components/ui/SliderNumberField";
import { ViewToggle } from "@/components/ui/ViewToggle";
import { RouteStatus } from "@/components/workspace/RouteStatus";
import { SamplingPanel } from "@/components/workspace/SamplingPanel";
import { SavedSizeRow } from "@/components/workspace/SavedSizeRow";
import { SeedField } from "@/components/workspace/SeedField";
import { SettingsList } from "@/components/workspace/SettingsList";
import { SizeFields } from "@/components/workspace/SizeFields";
import { StarterOffer } from "@/components/workspace/StarterOffer";
import { WorkflowPicker } from "@/components/workspace/WorkflowPicker";
import { CFG_LABELS, embeddingStem } from "@/components/workspace/inspectorHelpers";
import { useI18n } from "@/i18n/useI18n";
import { familyLabel } from "@/lib/familyLabel";
import { formatSize } from "@/lib/formatSize";
import { LATENT_DENOISE, UPSCALER_DENOISE, hiresStart, withHiresUpscaler } from "@/lib/hiresStart";
import { gigabytes, offered, type Purpose, type startersFor, type Starters } from "@/lib/purposes";
import {
  draftValueOf,
  getTemplateOptionValue,
  optionId,
  type DerivedCapabilities,
  type WorkspaceDraft,
  type setTemplateOptionValue,
} from "@/lib/workspaceCapabilities";
import { useAppStore } from "@/stores/useAppStore";
import { useWorkspaceStore } from "@/stores/useWorkspaceStore";

type TemplateOption = Parameters<typeof setTemplateOptionValue>[1];
type OptionItem = DerivedCapabilities["primaryTemplateOptions"][number];

export interface InspectorMainTabProps {
  bootstrap: BootstrapPayload | null;
  activeConfig: ModelConfigPayload | null;
  caps: DerivedCapabilities;
  draft: WorkspaceDraft;
  lastSeed: number | null;
  isGuest: boolean;
  models: Array<{ value: string; label: string }>;
  purposes: ReturnType<typeof startersFor>;
  /** No image model is installed and the ones to start with are still being read. */
  loadingStarters: boolean;
  starters: Starters | null;
  offer: Purpose | null;
  setOffer: (next: Purpose | null) => void;
  counts: ReturnType<typeof import("@/lib/workspaceCapabilities").countSectionOverrides>;
  resolutions: string[];
  hiresChoices: string[];
  cfgModes: string[];
  guidanceFieldList: NonNullable<ModelConfigPayload["guidance_fields"]>;
  turbo: boolean;
  isUnet: boolean;
  showsCfgModes: boolean;
  hasExpert: boolean;
  outputFormats: Record<string, { bit_depths: string[]; color_spaces: string[] }>;
  outputFormatOptions: { bit_depths: string[]; color_spaces: string[] } | undefined;
  primaryOptions: OptionItem[];
  advancedOptions: OptionItem[];
  styleSearch: string;
  setStyleSearch: (value: string) => void;
  styleViewMode: "cards" | "compact";
  setStyleViewMode: (value: "cards" | "compact") => void;
  styleCatalog: Record<
    string,
    { name: string; label: string; category: string; preview_url: string }
  >;
  styleName: (style: string) => string;
  groupedStyles: Record<string, string[]>;
  upscalerOption: (name: string) => { value: string; label: string };
  onUpdateDraft: (
    patch: Partial<WorkspaceDraft> | ((prev: WorkspaceDraft) => WorkspaceDraft),
  ) => void;
  onSelectCheckpoint: (ckpt: string) => void;
  onConfigUpdated: (cfg: ModelConfigPayload) => void;
  onRetryRoute?: () => void;
  /** Shows the LoRAs under Models. */
  onOpenLoras: () => void;
  onResetSection: (section: string) => void;
  setOption: (opt: TemplateOption, value: unknown) => void;
  setGuidance: (key: string, value: unknown) => void;
  applyRecommendedSize: (cfg: ModelConfigPayload | null) => void;
  bakeStyles: () => Promise<void>;
  handleSaveDefaults: () => Promise<void>;
}

export function InspectorMainTab({
  bootstrap,
  activeConfig,
  caps,
  draft,
  lastSeed,
  isGuest,
  models,
  purposes,
  loadingStarters,
  starters,
  offer,
  setOffer,
  counts,
  resolutions,
  hiresChoices,
  cfgModes,
  guidanceFieldList,
  turbo,
  isUnet,
  showsCfgModes,
  hasExpert,
  outputFormats,
  outputFormatOptions,
  primaryOptions,
  advancedOptions,
  styleSearch,
  setStyleSearch,
  styleViewMode,
  setStyleViewMode,
  styleCatalog,
  styleName,
  groupedStyles,
  upscalerOption,
  onUpdateDraft,
  onSelectCheckpoint,
  onConfigUpdated,
  onRetryRoute,
  onOpenLoras,
  onResetSection,
  setOption,
  setGuidance,
  applyRecommendedSize,
  bakeStyles,
  handleSaveDefaults,
}: InspectorMainTabProps) {
  const { t } = useI18n();
  const toggleOffline = useAppStore((s) => s.toggleOffline);
  // What is typed for the number of images: an emptied field is not 0, which never stops.
  const [typedCount, setTypedCount] = useState<string | null>(null);

  return (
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
        {loadingStarters && <p className="rf-hint">{t("Loading...")}</p>}
        {starters && purposes.length > 0 && (
          <div className="space-y-1.5">
            <p className="rf-hint">
              {t("No image model yet. Each of these is a good start for your PC:")}
            </p>
            {purposes.map((purpose) => (
              <Fragment key={purpose.id}>
                <button
                  type="button"
                  aria-expanded={offer === purpose.id}
                  onClick={() => setOffer(offer === purpose.id ? null : purpose.id)}
                  className="flex min-h-10 w-full cursor-pointer items-center justify-between gap-2 rounded-lg border border-[var(--rf-border-strong)] bg-[var(--rf-bg-input)] px-2.5 py-1 text-left text-[0.8125rem] hover:border-[var(--rf-edge)]"
                >
                  <span className="min-w-0">
                    <span className="block font-medium">{starters.items[purpose.id].name}</span>
                    <span className="block text-xs text-[var(--rf-text-dim)]">
                      {t(purpose.hint)}
                    </span>
                  </span>
                  <span className="flex shrink-0 items-center gap-1 text-xs text-[var(--rf-text-muted)]">
                    <Download className="h-3 w-3" />
                    {gigabytes(offered(starters.items[purpose.id]).bytes)}
                  </span>
                </button>
                {offer === purpose.id && (
                  <StarterOffer
                    key={purpose.id}
                    purpose={purpose.id}
                    starters={starters}
                    onClose={() => setOffer(null)}
                  />
                )}
              </Fragment>
            ))}
          </div>
        )}
        {!bootstrap || models.length > 0 ? (
          <RfSelect
            ariaLabel={t("Image model")}
            value={draft.checkpoint}
            onChange={onSelectCheckpoint}
            searchable
            placeholder={t("Loading...")}
            options={
              bootstrap
                ? models.map((c) => ({ value: c.value, label: c.label }))
                : [{ value: "", label: t("Loading...") }]
            }
            className="w-full"
          />
        ) : (
          // An empty list to open would lead nowhere.
          !loadingStarters &&
          purposes.length === 0 && <p className="rf-hint">{t("No image models installed")}</p>
        )}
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
            // The model's whole settings: the ones shown are cut down to one workflow.
            const whole = useWorkspaceStore.getState().modelConfigs[draft.checkpoint];
            if (whole) onConfigUpdated({ ...whole, ...lists });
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
            value={typedCount ?? draft.imageNumber}
            title={t("0 keeps making images until you press Stop.")}
            onChange={(e) => {
              // "2." on the way to 2.5 is no number yet: leave the field alone.
              if (e.target.validity.badInput) return;
              setTypedCount(e.target.value);
              if (!e.target.value) return;
              onUpdateDraft({
                imageNumber: Math.max(0, Math.round(Number(e.target.value))),
              });
            }}
            onBlur={() => setTypedCount(null)}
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
            onChange={setOption}
            source={draft.img2imgUrl || draft.referenceImages[0]?.url || null}
          />
        </div>
      )}

      <SettingsList>
        {/* LoRAs are chosen under Models, but what they do shows in every picture. */}
        <div className="rf-panel">
          <button
            type="button"
            onClick={onOpenLoras}
            className="flex min-h-10 w-full cursor-pointer items-center gap-2 px-3 text-left text-[0.8125rem] font-semibold"
          >
            <span className="shrink-0">{t("LoRAs")}</span>
            {draft.selectedLoras.length > 0 && (
              <span className="rf-badge shrink-0" data-tone="accent">
                {draft.selectedLoras.length}
              </span>
            )}
            <span className="ml-auto truncate text-xs font-normal text-[var(--rf-text-dim)]">
              {draft.selectedLoras.map((lora) => embeddingStem(lora.name)).join(", ") || t("None")}
            </span>
            <ChevronRight aria-hidden className="h-3.5 w-3.5 shrink-0 text-[var(--rf-text-dim)]" />
          </button>
        </div>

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
            {styleSearch && Object.keys(groupedStyles).length === 0 && (
              <p className="rf-hint">{t("No results")}</p>
            )}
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
                          aria-pressed={active}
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
                                alt=""
                                loading="lazy"
                                onError={(e) => {
                                  e.currentTarget.style.display = "none";
                                }}
                                className="w-full h-full object-cover"
                              />
                            </div>
                          )}
                          <div className="line-clamp-2 hyphens-auto [overflow-wrap:anywhere] px-1.5 py-1 text-xs font-medium leading-tight">
                            {short}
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
                          aria-pressed={active}
                          className={`min-h-7 cursor-pointer rounded-md border px-2 text-xs ${
                            active
                              ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent-text)]"
                              : "bg-[var(--rf-bg-input)] border-[var(--rf-border)] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)]"
                          }`}
                        >
                          {short}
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
          <p className="rf-hint">
            {t("Makes the finished picture larger without drawing anything new.")}
          </p>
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
          {draft.upscaler !== "Off" &&
            !(draft.img2imgPath && draft.upscaleTarget === "Input image only") && (
              <OutputSizeHint
                width={draft.width}
                height={draft.height}
                factor={
                  (upscaleFactor(bootstrap?.upscaler_factors, draft.upscaler) ?? 0) *
                  (caps.supportsHires && draft.hiresEnabled ? draft.hiresScale : 1)
                }
              />
            )}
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
            subtitle={
              [draft.hiresEnabled && `${draft.hiresScale}×`, draft.faceDetail && t("Refine faces")]
                .filter(Boolean)
                .join(" · ") || t("Off")
            }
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
                    {t("0.3 keeps faces and lines as they are; higher values draw them anew.")}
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
                      field.key !== "hires_upscale_method" || draft.hiresUpscaler === "Latent",
                  )}
                  group="hires"
                  values={draft.guidanceValues}
                  onChange={setGuidance}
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
                    onChange={(val) => setOption(opt, val)}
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
                onChange={setGuidance}
              />
            )}

            <GuidanceFields
              fields={guidanceFieldList}
              group="model"
              values={draft.guidanceValues}
              onChange={setGuidance}
            />

            {caps.isLcmSampler && (
              <GuidanceFields
                fields={guidanceFieldList}
                group="lcm"
                values={draft.guidanceValues}
                onChange={setGuidance}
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
          subtitle={draft.outputFormat.toUpperCase()}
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
  );
}
