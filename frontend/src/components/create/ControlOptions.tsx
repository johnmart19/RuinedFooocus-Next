import { useEffect, useRef, useState } from "react";
import { Upload, X } from "lucide-react";
import { apiFetch, mediaUrl, uploadMedia } from "@/api/client";
import type { ModelConfigPayload } from "@/api/types";
import type { ControlOptionsState, MediaRef } from "@/components/create/controlOptionsState";
import { RfSelect } from "@/components/RfSelect";
import { IconButton } from "@/components/ui/IconButton";
import { ToolModelSelect } from "@/components/editor/ToolModelSelect";
import { useToolDownloads } from "@/hooks/useToolDownloads";
import { downloadLabel } from "@/lib/toolDownloads";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

const labelClass = "rf-label mb-1.5 block";

function ImagePick({
  label,
  value,
  onChange,
}: {
  label: string;
  value: MediaRef | null;
  onChange: (value: MediaRef | null) => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  return (
    <div className="space-y-1">
      <div className="flex items-center gap-1.5">
        <label className="relative focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[var(--rf-accent)] rf-btn-secondary flex-1 py-1.5 flex items-center justify-center gap-1.5 cursor-pointer">
          <Upload className="w-3.5 h-3.5" />
          <span>{label}</span>
          <input
            type="file"
            accept="image/*"
            className="sr-only"
            onChange={async (e) => {
              const file = e.target.files?.[0];
              // Cleared, so choosing the same file again counts too.
              e.target.value = "";
              if (!file) return;
              try {
                const up = await uploadMedia(file);
                onChange({ path: up.path, url: mediaUrl(up.url) });
              } catch (err) {
                pushToast("error", err instanceof Error ? err.message : t("Upload failed"));
              }
            }}
          />
        </label>
        {value && (
          <IconButton
            icon={X}
            variant="secondary"
            label={`${t("Clear")}: ${label}`}
            onClick={() => onChange(null)}
          />
        )}
      </div>
      {value && (
        <img
          src={mediaUrl(value.url)}
          alt={label}
          className="w-full h-24 object-contain rounded bg-[var(--rf-bg-input)]"
        />
      )}
    </div>
  );
}

/** Canny thresholds, depth preprocessing, Union type and AliMama inputs. */
export function ControlOptions({
  config,
  type,
  recipe,
  value,
  onChange,
}: {
  config: ModelConfigPayload | null;
  type: string | undefined;
  recipe: string;
  value: ControlOptionsState;
  onChange: (value: ControlOptionsState) => void;
}) {
  const { t } = useI18n();
  const [lotus, setLotus] = useState<{ lotus_models: string[]; lotus_vaes: string[] } | null>(null);
  const wantsLotus = type === "depth" && value.depth_model === "lotus";
  useEffect(() => {
    if (!wantsLotus || lotus) return;
    apiFetch<{ lotus_models: string[]; lotus_vaes: string[] }>("/api/v1/generation/depth-models")
      .then(setLotus)
      .catch(() => setLotus({ lotus_models: [], lotus_vaes: [] }));
  }, [wantsLotus, lotus]);

  // An upload ends later than it began: what was set meanwhile stays.
  const newest = useRef(value);
  useEffect(() => {
    newest.current = value;
  }, [value]);
  const set = <K extends keyof ControlOptionsState>(key: K, v: ControlOptionsState[K]) =>
    onChange({ ...newest.current, [key]: v });
  const depth = config?.depth_options;
  const depthModelLabels: Record<string, string> = {
    auto: t("Auto"),
    small: t("Depth Anything 3 small"),
    base: t("Depth Anything 3 base"),
    lotus: t("Lotus"),
  };
  // A depth model not on disk yet shows what it takes: it downloads on first use.
  const tools = useToolDownloads();
  const depthLabel = (m: string) => {
    const name = depthModelLabels[m] || m;
    const row =
      m === "lotus"
        ? tools["lotus-depth"]?.[0]
        : m === "small" || m === "base"
          ? tools["depth-map"]?.find((r) => r.filename.includes(`_${m}.`))
          : undefined;
    return row ? downloadLabel({ ...row, label: name }, t) : name;
  };

  return (
    <div className="space-y-2" data-control-options>
      {type === "canny" && (
        <div className="grid grid-cols-2 gap-2">
          {(["edge_low", "edge_high"] as const).map((key) => (
            <label key={key} className="block">
              <span className={labelClass}>
                {key === "edge_low" ? t("Canny low threshold") : t("Canny high threshold")} (
                {value[key].toFixed(2)})
              </span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={value[key]}
                onChange={(e) => set(key, Number(e.target.value))}
                className="w-full"
              />
            </label>
          ))}
        </div>
      )}
      {type === "depth" && (
        <div className="grid grid-cols-2 gap-2">
          <label className="col-span-2 block">
            <span className={labelClass}>{t("Depth guide")}</span>
            <RfSelect
              size="sm"
              value={value.depth_preprocess}
              onChange={(v) => set("depth_preprocess", v)}
              options={[
                { value: "auto", label: t("Estimate depth from the image") },
                { value: "none", label: t("The image is a depth map") },
              ]}
              className="w-full"
            />
          </label>
          {value.depth_preprocess === "auto" && (
            <>
              <label className="block">
                <span className={labelClass}>{t("Depth model")}</span>
                <RfSelect
                  size="sm"
                  value={value.depth_model}
                  onChange={(v) => set("depth_model", v)}
                  options={(depth?.choices.depth_model || ["auto", "small", "base", "lotus"]).map(
                    (m) => ({ value: m, label: depthLabel(m) }),
                  )}
                  className="w-full"
                />
              </label>
              <label className="block">
                <span className={labelClass}>{t("Depth resolution")}</span>
                <input
                  type="number"
                  min={depth?.resolution.minimum ?? 140}
                  max={depth?.resolution.maximum ?? 2520}
                  step={depth?.resolution.step ?? 14}
                  value={value.depth_resolution}
                  onChange={(e) => set("depth_resolution", Number(e.target.value))}
                  className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem]"
                />
              </label>
            </>
          )}
          {value.depth_preprocess === "auto" && value.depth_model === "lotus" && (
            <>
              <div>
                <ToolModelSelect
                  label={t("Lotus depth model")}
                  value={value.depth_lotus_model}
                  onChange={(v) => set("depth_lotus_model", v)}
                  installed={[
                    { value: "", label: t("Select...") },
                    ...(lotus?.lotus_models || []).map((m) => ({ value: m, label: m })),
                  ]}
                  downloads={tools["lotus-depth"]}
                  onDownloaded={(name) => {
                    setLotus(null); // Read the list again: the new file is in it.
                    set("depth_lotus_model", name);
                  }}
                />
              </div>
              <label className="block">
                <span className={labelClass}>{t("Lotus VAE")}</span>
                <RfSelect
                  size="sm"
                  value={value.depth_lotus_vae}
                  onChange={(v) => set("depth_lotus_vae", v)}
                  options={[
                    { value: "", label: t("Select...") },
                    ...(lotus?.lotus_vaes || []).map((m) => ({ value: m, label: m })),
                  ]}
                  className="w-full"
                />
              </label>
            </>
          )}
        </div>
      )}
      {recipe === "union" && type === "control" && (
        <label className="block">
          <span className={labelClass}>{t("Union control type")}</span>
          <RfSelect
            size="sm"
            value={value.union_type}
            onChange={(v) => set("union_type", v)}
            options={(config?.union_types || ["auto"]).map((u) => ({
              value: u,
              label: u === "auto" ? t("Auto") : u,
            }))}
            className="w-full"
          />
        </label>
      )}
      {recipe === "alimama-inpaint" && (
        <div className="space-y-2">
          <label className="block">
            <span className={labelClass}>{t("What to change")}</span>
            <RfSelect
              size="sm"
              value={value.inpaint_mode}
              onChange={(v) => set("inpaint_mode", v === "outpaint" ? "outpaint" : "mask")}
              options={[
                { value: "mask", label: t("Inpaint with a mask") },
                { value: "outpaint", label: t("Extend the canvas") },
              ]}
              className="w-full"
            />
          </label>
          <label className="block">
            <span className={labelClass}>{t("Denoise")}</span>
            <input
              type="number"
              min={0.05}
              max={1}
              step={0.05}
              value={value.inpaint_denoise}
              onChange={(e) => set("inpaint_denoise", Number(e.target.value))}
              className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem]"
            />
          </label>
          <ImagePick
            label={t("Picture to change")}
            value={value.inpaint_image}
            onChange={(v) => set("inpaint_image", v)}
          />
          {value.inpaint_mode === "mask" ? (
            <ImagePick
              label={t("Mask (white changes, black keeps)")}
              value={value.inpaint_mask}
              onChange={(v) => set("inpaint_mask", v)}
            />
          ) : (
            <div className="grid grid-cols-5 gap-1.5">
              {(["left", "top", "right", "bottom", "feather"] as const).map((edge) => (
                <label key={edge} className="block">
                  <span className={labelClass}>
                    {
                      {
                        left: t("Left"),
                        top: t("Top"),
                        right: t("Right"),
                        bottom: t("Bottom"),
                        feather: t("Feather"),
                      }[edge]
                    }
                  </span>
                  <input
                    type="number"
                    min={0}
                    step={8}
                    value={value[`outpaint_${edge}`]}
                    onChange={(e) => set(`outpaint_${edge}`, Number(e.target.value))}
                    className="rf-input w-full min-h-8 px-2 py-1 text-[0.8125rem]"
                  />
                </label>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
