import { useEffect, useState } from "react";
import { Download } from "lucide-react";
import { apiFetch } from "@/api/client";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

interface ComponentItem {
  folder: string;
  filename: string;
  template: string;
  installed: boolean;
  bytes: number | null;
  workflows: string[];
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
};

export const SHADER_WORKFLOW = "Color Adjustment";

export function ComponentBrowser({
  media,
  query,
  refreshTick,
  openShaders,
}: {
  media: string;
  query: string;
  refreshTick: number;
  openShaders: () => void;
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
      <div className="flex flex-wrap items-center gap-2">
        <RfSelect
          size="sm"
          value={folder}
          onChange={setFolder}
          options={[
            { value: "", label: t("All types") },
            ...folders.map((value) => ({
              value,
              label: LABELS[value] ? t(LABELS[value]) : value.replaceAll("_", " "),
            })),
          ]}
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
        <ul className="grid grid-cols-[repeat(auto-fill,minmax(min(100%,20rem),1fr))] gap-2">
          {matching.map((item) => (
            <li key={`${item.folder}/${item.filename}`} className="rf-panel rounded-lg p-3 min-w-0">
              <div className="flex items-start gap-2">
                <div className="min-w-0 flex-1">
                  <div className="text-sm [overflow-wrap:anywhere]">{item.filename}</div>
                  <div className="text-xs text-[var(--rf-text-muted)]">
                    {LABELS[item.folder]
                      ? t(LABELS[item.folder])
                      : item.folder.replaceAll("_", " ")}
                    {" · "}
                    {item.bytes == null
                      ? t("Unknown")
                      : `${(item.bytes / 1024 ** 2).toFixed(1)} MiB`}
                  </div>
                </div>
                {item.installed ? (
                  <span className="text-xs text-[var(--rf-text-muted)]">{t("Installed")}</span>
                ) : (
                  <button
                    type="button"
                    className="rf-btn-secondary shrink-0 flex items-center gap-1 px-2 py-1 text-xs"
                    disabled={busy !== null}
                    onClick={() => void download(item)}
                  >
                    <Download className="size-3.5" /> {t("Download")}
                  </button>
                )}
              </div>
              <details className="mt-2 text-xs text-[var(--rf-text-muted)]">
                <summary className="cursor-pointer">
                  {t("Workflows")} ({item.workflows.length})
                </summary>
                <ul className="pt-1 list-disc ps-4">
                  {item.workflows.map((name, index) => (
                    <li key={`${name}-${index}`}>{name}</li>
                  ))}
                </ul>
              </details>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
