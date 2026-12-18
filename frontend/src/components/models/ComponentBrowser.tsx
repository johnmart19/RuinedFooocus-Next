import { useEffect, useState } from "react";
import { Download, Layers } from "lucide-react";
import { apiFetch, mediaUrl } from "@/api/client";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";
import { formatSize } from "@/lib/formatSize";

interface ComponentItem {
  folder: string;
  filename: string;
  template: string;
  installed: boolean;
  bytes: number | null;
  workflows: string[];
  /** The ComfyUI model classes of the workflows that use it; empty = any model. */
  classes: string[];
  preview_url: string | null;
}

const LABELS: Record<string, string> = {
  loras: "LoRAs",
  controlnet: "ControlNet",
  embeddings: "Embeddings",
  vae: "VAE",
  clip: "Text Encoders",
  text_encoders: "Text Encoders",
  clip_vision: "CLIP vision",
  model_patches: "Model patches",
  audio_encoders: "Audio encoders",
  frame_interpolation: "Frame interpolation",
  background_removal: "Background removal",
  upscale_models: "Upscalers",
  upscalers: "Upscalers",
  style_models: "Style models",
  geometry_estimation: "Geometry estimation",
  depth_estimation: "Depth estimation",
  latent_upscale_models: "Latent upscalers",
  diffusion_models: "Diffusion models",
  checkpoints: "Checkpoints",
};

export const SHADER_WORKFLOW = "Color Adjustment";

export function ComponentBrowser({
  media,
  query,
  refreshTick,
  openShaders,
  families,
  base,
  setBase,
}: {
  media: string;
  query: string;
  refreshTick: number;
  openShaders: () => void;
  /** The installed models' classes, for the For model menu (shared with Civitai). */
  families: string[];
  base: string;
  setBase: (value: string) => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((state) => state.pushToast);
  const completed = useAppStore(
    (state) => Object.values(state.downloads).filter((item) => item.status === "completed").length,
  );
  const [items, setItems] = useState<ComponentItem[] | null>(null);
  const [folder, setFolder] = useState("");
  const [failure, setFailure] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const [busy, setBusy] = useState<string | null>(null);

  useEffect(() => {
    const request = new AbortController();
    apiFetch<{ items: ComponentItem[] }>(
      `/api/v1/models/components/catalogue?media=${encodeURIComponent(media)}`,
      {
        signal: request.signal,
      },
    )
      .then(({ items }) => {
        if (request.signal.aborted) return;
        setItems(items);
        setFailure(null);
      })
      .catch((error: unknown) => {
        if (!request.signal.aborted)
          setFailure(error instanceof Error ? error.message : String(error));
      });
    return () => request.abort();
  }, [media, retry, refreshTick, completed]);

  const folders = [...new Set((items ?? []).map((item) => item.folder))];
  const needle = query.trim().toLowerCase();
  const matching = (items ?? []).filter(
    (item) =>
      (!folder || item.folder === folder) &&
      // For a model: what its workflows use, and what serves any model.
      (!base || item.classes.length === 0 || item.classes.includes(base)) &&
      (!needle ||
        [item.filename, ...item.workflows].some((entry) => entry.toLowerCase().includes(needle))),
  );

  const download = async (item: ComponentItem) => {
    setBusy(item.filename);
    try {
      const result = await apiFetch<{ started: string[] }>(
        "/api/v1/models/components/catalogue/download",
        {
          method: "POST",
          body: JSON.stringify({
            filename: item.filename,
            folder: item.folder,
            template: item.template,
          }),
        },
      );
      if (result.started.length) useAppStore.getState().setDownloadsOpen(true);
      else setRetry((n) => n + 1);
    } catch (error) {
      pushToast("error", error instanceof Error ? error.message : t("Download failed to start."));
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-1" role="group">
          {["", ...folders].map((value) => (
            <button
              key={value || "all"}
              type="button"
              aria-pressed={folder === value}
              onClick={() => setFolder(value)}
              className={`px-2.5 py-1 rounded-full cursor-pointer ${
                folder === value
                  ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] font-semibold"
                  : "rf-btn-secondary"
              }`}
            >
              {!value ? t("All") : LABELS[value] ? t(LABELS[value]) : value.replaceAll("_", " ")}
            </button>
          ))}
        </div>
        <RfSelect
          size="sm"
          value={base}
          onChange={setBase}
          options={[
            { value: "", label: t("For any model") },
            ...families.map((family) => ({
              value: family,
              label: t("For {model}", { model: family }),
            })),
          ]}
          className="min-w-[8.5rem]"
        />
        {media === "images" && (
          <button
            type="button"
            onClick={openShaders}
            className="rf-btn-secondary px-3 py-1.5 text-xs"
          >
            {t("Shader workflows")}
          </button>
        )}
      </div>
      {failure ? (
        <div role="alert" className="rf-panel rounded-lg p-3 text-sm space-y-2">
          <p>{failure}</p>
          <button
            type="button"
            onClick={() => {
              setFailure(null);
              setRetry((n) => n + 1);
            }}
            className="rf-btn-secondary px-2 py-1"
          >
            {t("Retry")}
          </button>
        </div>
      ) : items === null ? (
        <p role="status" className="text-sm">
          {t("Loading...")}
        </p>
      ) : matching.length === 0 ? (
        <p role="status" className="text-sm">
          {t("No results")}
        </p>
      ) : (
        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-5 2xl:grid-cols-6 min-[2200px]:grid-cols-7 gap-3">
          {matching.map((item) => {
            const badge =
              base && item.classes.includes(base)
                ? base
                : item.classes.length === 1
                  ? item.classes[0]
                  : item.classes.length === 0
                    ? t("Any model")
                    : t("{count} models", { count: item.classes.length });
            return (
              <div
                key={`${item.folder}/${item.filename}`}
                className="rf-panel rounded-xl overflow-hidden flex flex-col min-w-0"
              >
                <div className="aspect-[4/3] bg-[var(--rf-bg-input)] overflow-hidden relative">
                  <Layers
                    aria-hidden="true"
                    className="absolute inset-0 m-auto w-8 h-8 text-[var(--rf-text-dim)] opacity-40"
                  />
                  {item.preview_url && (
                    <img
                      src={mediaUrl(item.preview_url)}
                      alt=""
                      loading="lazy"
                      onError={(event) => {
                        event.currentTarget.style.display = "none";
                      }}
                      className="relative w-full h-full object-cover"
                    />
                  )}
                  <span
                    className="absolute top-2 left-2 px-1.5 py-0.5 rounded bg-black/70 text-[0.625rem] text-white uppercase"
                    title={item.classes.join(", ")}
                  >
                    {badge}
                  </span>
                  <span className="absolute bottom-2 left-2 px-1.5 py-0.5 rounded bg-black/70 text-[0.625rem] text-white">
                    {LABELS[item.folder]
                      ? t(LABELS[item.folder])
                      : item.folder.replaceAll("_", " ")}
                  </span>
                </div>
                <div className="p-2.5 flex-1 flex flex-col justify-between gap-2">
                  <div className="min-w-0">
                    <div className="text-xs font-medium line-clamp-2 [overflow-wrap:anywhere]">
                      {item.filename}
                    </div>
                    <div
                      className="text-[0.6875rem] text-[var(--rf-text-dim)] truncate"
                      title={item.workflows.join("\n")}
                    >
                      {item.bytes == null ? t("Unknown") : formatSize(item.bytes)} ·{" "}
                      {t("Workflows")}: {item.workflows.length}
                    </div>
                  </div>
                  <button
                    type="button"
                    disabled={item.installed || busy !== null}
                    onClick={() => void download(item)}
                    className={`w-full py-1.5 text-xs flex items-center justify-center gap-1.5 cursor-pointer ${
                      item.installed ? "rf-btn-secondary opacity-60" : "rf-btn-primary"
                    }`}
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>{item.installed ? t("Installed") : t("Download")}</span>
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
