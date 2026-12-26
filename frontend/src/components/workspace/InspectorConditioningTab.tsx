import { ImagePlus, X } from "lucide-react";
import { mediaUrl } from "@/api/client";
import type { ModelConfigPayload, ToolDownload } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { ControlOptions } from "@/components/create/ControlOptions";
import { ToolModelSelect } from "@/components/editor/ToolModelSelect";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { MediaDropZone } from "@/components/ui/MediaDropZone";
import { SliderNumberField } from "@/components/ui/SliderNumberField";
import { SettingsList } from "@/components/workspace/SettingsList";
import { ADAPTERS } from "@/components/workspace/inspectorHelpers";
import { useI18n } from "@/i18n/useI18n";
import {
  chosenGuide,
  listedControlModel,
  pickGuide,
  type activeGuide,
  type GUIDES,
} from "@/lib/controlGuides";
import {
  NO_REFERENCES,
  keptAt,
  type DerivedCapabilities,
  type WorkspaceDraft,
} from "@/lib/workspaceCapabilities";

export interface InspectorConditioningTabProps {
  activeConfig: ModelConfigPayload | null;
  caps: DerivedCapabilities;
  draft: WorkspaceDraft;
  isGuest: boolean;
  canReference: boolean;
  guides: typeof GUIDES;
  guide: ReturnType<typeof activeGuide>;
  controlRecipes: string[];
  controlDownloads: ToolDownload[] | undefined;
  tools: Record<string, ToolDownload[] | undefined>;
  controlCost: (key: string, name: string) => string;
  recipeCost: (recipe: string, name: string) => string;
  addReferences: (files: File[]) => Promise<void>;
  onUpdateDraft: (
    patch: Partial<WorkspaceDraft> | ((prev: WorkspaceDraft) => WorkspaceDraft),
  ) => void;
  onResetSection: (section: string) => void;
}

export function InspectorConditioningTab({
  activeConfig,
  caps,
  draft,
  isGuest,
  canReference,
  guides,
  guide,
  controlRecipes,
  controlDownloads,
  tools,
  controlCost,
  recipeCost,
  addReferences,
  onUpdateDraft,
  onResetSection,
}: InspectorConditioningTabProps) {
  const { t } = useI18n();
  const boxSides = {
    x: t("From the left (px)"),
    y: t("From the top (px)"),
    width: t("Width"),
    height: t("Height"),
  };

  return (
    <SettingsList>
      {/* Reference Images */}
      <CollapsibleSection
        title={t("Reference images")}
        defaultOpen={canReference}
        badgeCount={draft.referenceImages.length}
        onReset={() => onUpdateDraft({ referenceImages: [] })}
      >
        {canReference && (
          <label className="relative focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[var(--rf-accent)] rf-btn-secondary min-h-8 w-full py-1 text-[0.8125rem] flex items-center justify-center gap-1.5 cursor-pointer">
            <ImagePlus className="w-3.5 h-3.5" />
            <span>{t("Add reference image")}</span>
            <input
              type="file"
              accept="image/*"
              multiple
              className="sr-only"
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

        {guide?.kind !== "alimama" && !draft.img2imgPath && (
          <p className="rf-hint">
            {t("The new picture starts from this one and changes as your prompt says.")}
          </p>
        )}

        {guides.length > 0 && (draft.img2imgPath || activeConfig?.control_guides?.alimama) && (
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
            {t("Simpler: paint over the place in Edit & Inpaint. This way needs a mask file.")}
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
              guide.kind === "alimama" ? "alimama-inpaint" : guide.union ? "union" : "ordinary"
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
              {!isGuest && t("To change one thing exactly and keep the rest, use Edit & Inpaint.")}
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
              {t("The part of the drawing the guide counts for: 0 is the first step, 1 the last.")}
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
                refAdapterModel: activeConfig?.reference_adapter?.models[refAdapterMode]?.[0] ?? "",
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
                  ...(activeConfig!.reference_adapter!.models[draft.refAdapterMode] || []).map(
                    (m) => ({ value: m, label: m }),
                  ),
                ]}
                downloads={tools[`reference-${draft.refAdapterMode}`]}
                onDownloaded={(refAdapterModel) => onUpdateDraft({ refAdapterModel })}
              />
              {draft.refAdapterMode === "photomaker" ? (
                <p className="rf-hint">
                  {t(
                    'Write the word photomaker right after the person in your prompt, for example "a woman photomaker".',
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
                      ...(activeConfig!.reference_adapter!.visions[draft.refAdapterMode] || []).map(
                        (v) => ({ value: v, label: v }),
                      ),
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
                      aria-label={t("Subject phrase")}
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
                        title={boxSides[dim]}
                        aria-label={boxSides[dim]}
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
  );
}
