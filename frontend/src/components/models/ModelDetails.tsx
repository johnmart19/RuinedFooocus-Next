import { useEffect, useEffectEvent, useState } from "react";
import { Download, Loader2, Play, ShieldCheck, X } from "lucide-react";
import { apiFetch } from "@/api/client";
import type { InstalledModelItem } from "@/api/types";
import { ModelCompare } from "@/components/models/ModelCompare";
import { kindLabel } from "@/components/models/modelKinds";
import { useCloseOnEscape } from "@/components/models/useCloseOnEscape";
import { RfSelect } from "@/components/RfSelect";
import { Badge } from "@/components/ui/Badge";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";
import { familyLabel } from "@/lib/familyLabel";
import { formatSize } from "@/lib/formatSize";
import { canUseModel, createWithModel } from "@/lib/handoff";
import { useAppStore } from "@/stores/useAppStore";

interface ComponentRow {
  key: string;
  label?: string;
  category?: string;
  filename?: string;
  status?: string;
  locked?: boolean;
  selection?: string;
  download_available?: boolean;
  location?: string | null;
  source?: string | null;
}

interface ComponentsPayload {
  checkpoint: string;
  family: string;
  /** Only changes a given picture (Qwen Image Edit). */
  edit_only?: boolean;
  choices: Record<string, string | null>;
  inventory?: { rows?: ComponentRow[] };
  /** Installed files that could fill each slot; incompatible ones are not offered. */
  candidates?: Record<
    string,
    Array<{ name: string; compatibility?: "compatible" | "incompatible" | "unknown" }>
  >;
}

interface QuantizePlanPayload {
  checkpoint: string;
  plan: Record<string, unknown> | null;
  reason?: string;
}

const DTYPES = ["fp16", "bf16", "int8", "fp8"] as const;
const BUTTON =
  "rf-btn-secondary min-h-9 w-full px-3 flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50";

/** An installed model: what it is, the way to use it, and its parts and tools. */
export function ModelDetails({
  model,
  media,
  installed,
  refreshTick,
  onClose,
  onFindLoras,
  onChanged,
}: {
  model: InstalledModelItem;
  media: string;
  installed: InstalledModelItem[];
  /** Bumped when the models on disk may have changed. */
  refreshTick: number;
  onClose: () => void;
  onFindLoras: (family: string) => void;
  /** A copy was made: the list needs loading again. */
  onChanged: () => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const isCheckpoint = model.kind === "checkpoints";
  const address = `/api/v1/models/checkpoints/${encodeURIComponent(model.name)}`;
  const [inspecting, setInspecting] = useState(false);
  const [inspectSummary, setInspectSummary] = useState<string | null>(null);
  const [componentsData, setComponentsData] = useState<ComponentsPayload | null>(null);
  const [overrides, setOverrides] = useState<Record<string, string | null>>({});
  const [quantizePlan, setQuantizePlan] = useState<QuantizePlanPayload | null>(null);
  const [converting, setConverting] = useState<string | null>(null);
  const [downloadPending, setDownloadPending] = useState(false);
  const [reading, setReading] = useState(isCheckpoint);
  useCloseOnEscape(onClose);

  const fail = (err: unknown, text: string) =>
    pushToast("error", err instanceof Error ? err.message : t(text));

  const load = useEffectEvent(async (isLive: () => boolean) => {
    if (!isCheckpoint) return;
    try {
      const [parts, plan] = await Promise.all([
        apiFetch<ComponentsPayload>(`${address}/components`),
        apiFetch<QuantizePlanPayload>(`${address}/quantize-plan`),
      ]);
      if (!isLive()) return;
      setComponentsData(parts);
      setOverrides(parts.choices || {});
      setQuantizePlan(plan);
    } catch {
      if (!isLive()) return;
      setComponentsData(null);
      setQuantizePlan(null);
    } finally {
      if (isLive()) setReading(false);
    }
  });
  useEffect(() => {
    let live = true;
    // oxlint-disable-next-line react/set-state-in-effect -- the loader fetches before it sets state
    void load(() => live);
    return () => {
      live = false;
    };
  }, [refreshTick]);

  const saveOverrides = async (next: Record<string, string | null>) => {
    setOverrides(next);
    try {
      const res = await apiFetch<{
        choices: Record<string, string | null>;
        inventory: { rows?: ComponentRow[] };
      }>(`${address}/components`, { method: "PUT", body: JSON.stringify({ overrides: next }) });
      setComponentsData((prev) =>
        prev ? { ...prev, choices: res.choices, inventory: res.inventory } : prev,
      );
      pushToast("success", t("Saved component selection."));
    } catch (err) {
      fail(err, "Could not update component.");
    }
  };

  const convert = async (target_dtype: (typeof DTYPES)[number]) => {
    if (converting) return;
    setConverting(target_dtype);
    try {
      const res = await apiFetch<{ filename: string }>(`${address}/convert`, {
        method: "POST",
        body: JSON.stringify({ target_dtype }),
      });
      pushToast(
        "success",
        t("Created {dtype} copy: {name}", {
          dtype: target_dtype.toUpperCase(),
          name: res.filename,
        }),
      );
      onChanged();
    } catch (err) {
      fail(err, "Conversion failed.");
    } finally {
      setConverting(null);
    }
  };

  const inspect = async () => {
    setInspecting(true);
    try {
      setInspectSummary(
        (await apiFetch<{ summary: string }>(`${address}/inspect`, { method: "POST" })).summary,
      );
    } catch (err) {
      fail(err, "Failed");
    } finally {
      setInspecting(false);
    }
  };

  const downloadMissing = async () => {
    setDownloadPending(true);
    try {
      const res = await apiFetch<{ started: string[] }>(`${address}/components/download`, {
        method: "POST",
      });
      if (res.started.length) pushToast("info", t("Queued missing components."));
    } catch (err) {
      fail(err, "Download failed to start.");
    } finally {
      setDownloadPending(false);
    }
  };

  const parts = componentsData?.inventory?.rows || [];
  const missing = parts.filter((row) => row.download_available === true && Boolean(row.location));
  const [partsOpen, setPartsOpen] = useState<boolean | null>(null);
  const facts: Array<[string, string]> = [
    [t("Type"), t(kindLabel(model.kind, media))],
    [t(isCheckpoint ? "Model family" : "Made for"), familyLabel(model.family)],
    [t("Size"), formatSize(model.size_bytes)],
    [t("Filename"), model.name],
    // The folder: the name is above.
    [t("Location"), model.path.replace(/[\\/][^\\/]*$/, "")],
  ];

  return (
    <aside
      aria-label={model.display_name}
      className="w-80 shrink-0 space-y-4 overflow-y-auto border-l border-[var(--rf-border)] bg-[var(--rf-bg-elevated)] p-4 text-xs xl:w-96"
    >
      <div className="flex items-start gap-2">
        <h2 className="rf-heading min-w-0 flex-1 pt-1.5 [overflow-wrap:anywhere]">
          {model.display_name}
        </h2>
        <IconButton icon={X} label={t("Close")} onClick={onClose} />
      </div>

      {canUseModel(model, media) && (
        <button
          type="button"
          onClick={() => createWithModel(model, installed)}
          className="rf-btn-primary flex min-h-10 w-full cursor-pointer items-center justify-center gap-1.5 px-3 text-sm"
        >
          <Play className="h-4 w-4" />
          <span>
            {model.kind === "loras" ? t("Create with this LoRA") : t("Create with this model")}
          </span>
        </button>
      )}
      {isCheckpoint && model.family && (media === "images" || media === "video") && (
        // Civitai's LoRAs made for this model's class.
        <button type="button" onClick={() => onFindLoras(String(model.family))} className={BUTTON}>
          <Download className="h-3.5 w-3.5" />
          <span>{t("Find LoRAs for this model")}</span>
        </button>
      )}

      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
        {facts
          .filter(([, value]) => value)
          .map(([label, value]) => (
            <div key={label} className="contents">
              <dt className="whitespace-nowrap text-[var(--rf-text-dim)]">{label}</dt>
              <dd className="min-w-0 [overflow-wrap:anywhere]">{value}</dd>
            </div>
          ))}
      </dl>

      {model.trigger_words.length > 0 && (
        <section className="space-y-1.5">
          <h3 className="rf-label">{t("Trigger words")}</h3>
          <div className="flex flex-wrap gap-1">
            {model.trigger_words.map((word) => (
              <span
                key={word}
                className="rounded-md bg-[var(--rf-bg-input)] px-1.5 py-0.5 [overflow-wrap:anywhere]"
              >
                {word}
              </span>
            ))}
          </div>
        </section>
      )}

      {isCheckpoint && (
        <div className="space-y-2">
          {reading && (
            <p role="status" className="rf-hint flex items-center gap-1.5">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              {t("Reading its files...")}
            </p>
          )}
          {parts.length > 0 && (
            <CollapsibleSection
              title={t("Components")}
              subtitle={missing.length ? t("Download missing") : undefined}
              open={partsOpen ?? missing.length > 0}
              onToggle={setPartsOpen}
            >
              <p className="rf-hint">
                {t("Other files this model works with. Automatic suits most people.")}
              </p>
              {parts.map((row, index) => {
                const candidates = componentsData?.candidates?.[row.key] || [];
                const name = row.label || PART_LABELS[row.category || ""] || row.key;
                return (
                  <div key={`${row.key}-${index}`} className="space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="rf-label truncate">{t(name)}</span>
                      {row.status && (
                        <Badge tone={row.download_available ? "warning" : "neutral"}>
                          {t(row.status)}
                        </Badge>
                      )}
                    </div>
                    {!row.locked && candidates.length > 0 ? (
                      <RfSelect
                        size="sm"
                        ariaLabel={t(name)}
                        value={overrides[row.key] || ""}
                        onChange={(raw) =>
                          void saveOverrides({ ...overrides, [row.key]: raw || null })
                        }
                        options={[
                          { value: "", label: t("Automatic (default)") },
                          ...candidates
                            .filter((item) => item.compatibility !== "incompatible")
                            .map((item) => ({
                              value: item.name,
                              label:
                                item.compatibility === "unknown"
                                  ? `${item.name} (${t("untested")})`
                                  : item.name,
                            })),
                        ]}
                        className="w-full"
                      />
                    ) : (
                      row.filename && (
                        <p className="rf-hint [overflow-wrap:anywhere]">{row.filename}</p>
                      )
                    )}
                  </div>
                );
              })}
              {missing.length > 0 && (
                <button
                  type="button"
                  disabled={downloadPending}
                  onClick={() => void downloadMissing()}
                  className={BUTTON}
                >
                  <Download className="h-3.5 w-3.5" />
                  {t("Download missing")}
                </button>
              )}
            </CollapsibleSection>
          )}

          <CollapsibleSection title={t("Create optimized / quantized copy")}>
            <p className="rf-hint">
              {t("Saves a second file in another number format. The original stays.")}
            </p>
            <div className="grid grid-cols-2 gap-1.5">
              {DTYPES.map((dtype) => {
                const isQuant = dtype === "int8" || dtype === "fp8";
                const unfit = isQuant && !quantizePlan?.plan;
                return (
                  <button
                    key={dtype}
                    type="button"
                    disabled={converting !== null || unfit}
                    onClick={() => void convert(dtype)}
                    title={
                      unfit
                        ? quantizePlan?.reason || t("Not eligible for quantization")
                        : t("Create {dtype} copy", { dtype: dtype.toUpperCase() })
                    }
                    className={BUTTON}
                  >
                    {converting === dtype && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                    <span className="uppercase">{dtype}</span>
                  </button>
                );
              })}
            </div>
            {quantizePlan?.reason && <p className="rf-hint">{quantizePlan.reason}</p>}
          </CollapsibleSection>

          <ModelCompare model={model} models={installed} />

          <button
            type="button"
            disabled={inspecting}
            onClick={() => void inspect()}
            className={BUTTON}
          >
            {inspecting ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <ShieldCheck className="h-3.5 w-3.5" />
            )}
            <span>{t("Inspect & check weights")}</span>
          </button>
          {inspectSummary && (
            <pre className="rounded-lg bg-[var(--rf-bg-input)] p-2.5 font-sans text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">
              {inspectSummary}
            </pre>
          )}
        </div>
      )}
    </aside>
  );
}

/** What a model's part is, by its folder. */
const PART_LABELS: Record<string, string> = {
  clip: "Text encoder",
  text_encoders: "Text encoder",
  vae: "VAE",
  clip_vision: "CLIP vision",
  audio_encoders: "Audio encoder",
};
