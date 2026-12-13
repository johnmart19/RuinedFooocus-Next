import React, { useEffect, useState } from "react";
import { Search, Download, RefreshCw, ShieldCheck, X, Cpu, Layers } from "lucide-react";
import { apiFetch, mediaUrl } from "@/api/client";
import type { CatalogueModelItem, InstalledModelItem } from "@/api/types";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

export const ModelsPage: React.FC = () => {
  const { t } = useI18n();
  const downloads = useAppStore((s) => s.downloads);
  const pushToast = useAppStore((s) => s.pushToast);

  const [subTab, setSubTab] = useState<"installed" | "download">("installed");
  const [kind, setKind] = useState("all");
  const [query, setQuery] = useState("");
  const [installed, setInstalled] = useState<InstalledModelItem[]>([]);
  const [catalogue, setCatalogue] = useState<CatalogueModelItem[]>([]);
  const [loading, setLoading] = useState(false);

  const [selectedModel, setSelectedModel] = useState<InstalledModelItem | null>(null);
  const [inspectSummary, setInspectSummary] = useState<string | null>(null);
  const [componentsData, setComponentsData] = useState<Record<string, unknown> | null>(null);

  const loadInstalled = async () => {
    setLoading(true);
    try {
      const res = await apiFetch<{ items: InstalledModelItem[] }>(
        `/api/v1/models/installed?kind=${encodeURIComponent(kind)}&q=${encodeURIComponent(query)}`
      );
      setInstalled(res.items);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Failed to load installed models.");
    } finally {
      setLoading(false);
    }
  };

  const loadCatalogue = async () => {
    setLoading(true);
    try {
      const res = await apiFetch<{ items: CatalogueModelItem[] }>(
        `/api/v1/models/catalogue?q=${encodeURIComponent(query)}`
      );
      setCatalogue(res.items);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Failed to load model catalogue.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (subTab === "installed") loadInstalled();
    else loadCatalogue();
  }, [subTab, kind]);

  useEffect(() => {
    if (!selectedModel || selectedModel.kind !== "checkpoints") {
      setComponentsData(null);
      setInspectSummary(null);
      return;
    }
    apiFetch<Record<string, unknown>>(
      `/api/v1/models/checkpoints/${encodeURIComponent(selectedModel.name)}/components`
    )
      .then(setComponentsData)
      .catch(() => setComponentsData(null));
  }, [selectedModel?.name]);

  const activeDownloads = Object.values(downloads).filter((d) => d.status === "downloading");

  const formatBytes = (bytes: number | null) => {
    if (!bytes) return "";
    if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
    return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
  };

  return (
    <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
      <div className="rf-elevated border-b px-4 py-3 flex flex-wrap items-center justify-between gap-3 shrink-0">
        <div className="flex items-center gap-4">
          <div>
            <h1 className="text-base font-semibold">{t("Models")}</h1>
            <p className="text-xs text-[var(--rf-text-muted)]">
              {t("Pick an installed model or download a new one.")}
            </p>
          </div>
          <div className="flex gap-1 bg-[var(--rf-bg-input)] p-1 rounded-lg border border-[var(--rf-border)]">
            <button
              onClick={() => setSubTab("installed")}
              className={`px-3 py-1 rounded text-xs font-medium cursor-pointer ${
                subTab === "installed"
                  ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)]"
                  : "text-[var(--rf-text-muted)]"
              }`}
            >
              {t("Installed")}
            </button>
            <button
              onClick={() => setSubTab("download")}
              className={`px-3 py-1 rounded text-xs font-medium cursor-pointer ${
                subTab === "download"
                  ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)]"
                  : "text-[var(--rf-text-muted)]"
              }`}
            >
              {t("Download")}
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 absolute left-2.5 top-2.5 text-[var(--rf-text-dim)]" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) =>
                e.key === "Enter" && (subTab === "installed" ? loadInstalled() : loadCatalogue())
              }
              placeholder={t("Search models...")}
              className="rf-input pl-8 pr-3 py-1.5 text-xs w-56"
            />
          </div>
          {subTab === "installed" && (
            <select
              value={kind}
              onChange={(e) => setKind(e.target.value)}
              className="rf-input px-2.5 py-1.5 text-xs"
            >
              <option value="all">{t("All types")}</option>
              <option value="checkpoints">{t("Checkpoints")}</option>
              <option value="loras">{t("LoRAs")}</option>
              <option value="embeddings">{t("Embeddings")}</option>
              <option value="upscalers">{t("Upscalers")}</option>
            </select>
          )}
          <button
            onClick={async () => {
              await apiFetch("/api/v1/models/refresh", { method: "POST" });
              await (subTab === "installed" ? loadInstalled() : loadCatalogue());
            }}
            className="rf-btn-secondary px-3 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            <span>{t("Refresh")}</span>
          </button>
        </div>
      </div>

      {/* Active Downloads Bar */}
      {activeDownloads.length > 0 && (
        <div className="bg-[var(--rf-bg-panel)] border-b border-[var(--rf-border)] px-4 py-2 space-y-1.5 shrink-0">
          {activeDownloads.map((dl) => (
            <div key={dl.id} className="flex items-center gap-3 text-xs">
              <Download className="w-3.5 h-3.5 text-[var(--rf-accent)] shrink-0" />
              <span className="font-medium truncate w-48">{dl.filename}</span>
              <div className="flex-1 h-2 rounded-full bg-[var(--rf-bg-input)] overflow-hidden">
                <div
                  className="h-full bg-[var(--rf-accent)]"
                  style={{ width: `${Math.round(dl.progress * 100)}%` }}
                />
              </div>
              <span className="font-mono text-[11px] w-24 text-right">
                {Math.round(dl.progress * 100)}% · {(dl.bytes_per_sec / (1024 * 1024)).toFixed(1)} MB/s
              </span>
              <button
                onClick={() => apiFetch(`/api/v1/models/downloads/${dl.id}`, { method: "DELETE" })}
                className="text-[var(--rf-danger)] hover:underline cursor-pointer"
              >
                {t("Cancel")}
              </button>
            </div>
          ))}
        </div>
      )}

      <div className="flex-1 min-h-0 flex overflow-hidden">
        <div className="flex-1 overflow-y-auto p-4">
          {subTab === "installed" ? (
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-5 gap-3">
              {installed.map((item) => (
                <button
                  key={`${item.kind}-${item.name}`}
                  onClick={() => setSelectedModel(item)}
                  className={`rf-panel rounded-xl overflow-hidden text-left transition-all cursor-pointer ${
                    selectedModel?.name === item.name
                      ? "ring-2 ring-[var(--rf-accent)]"
                      : "hover:border-[var(--rf-border-strong)]"
                  }`}
                >
                  <div className="aspect-[4/3] bg-[var(--rf-bg-input)] overflow-hidden relative">
                    {item.preview_url && (
                      <img
                        src={mediaUrl(item.preview_url)}
                        alt={item.display_name}
                        className="w-full h-full object-cover"
                      />
                    )}
                    <span className="absolute top-2 left-2 px-1.5 py-0.5 rounded bg-black/70 text-[10px] text-white uppercase">
                      {item.family || item.kind}
                    </span>
                  </div>
                  <div className="p-2.5 space-y-0.5">
                    <div className="text-xs font-medium truncate">{item.display_name}</div>
                    <div className="text-[11px] text-[var(--rf-text-dim)] truncate">
                      {formatBytes(item.size_bytes)}
                    </div>
                  </div>
                </button>
              ))}
            </div>
          ) : (
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-5 gap-3">
              {catalogue.map((entry) => (
                <div key={entry.key} className="rf-panel rounded-xl overflow-hidden flex flex-col">
                  <div className="aspect-[4/3] bg-[var(--rf-bg-input)] overflow-hidden relative">
                    {entry.preview_url && (
                      <img
                        src={mediaUrl(entry.preview_url)}
                        alt={entry.name}
                        className="w-full h-full object-cover"
                      />
                    )}
                    <span className="absolute top-2 left-2 px-1.5 py-0.5 rounded bg-black/70 text-[10px] text-white uppercase">
                      {entry.category}
                    </span>
                  </div>
                  <div className="p-2.5 flex-1 flex flex-col justify-between gap-2">
                    <div>
                      <div className="text-xs font-medium line-clamp-2">{entry.name}</div>
                      <div className="text-[11px] text-[var(--rf-text-dim)]">
                        {formatBytes(entry.size_bytes)}
                      </div>
                    </div>
                    <button
                      disabled={entry.installed}
                      onClick={async () => {
                        try {
                          await apiFetch("/api/v1/models/downloads", {
                            method: "POST",
                            body: JSON.stringify({ key: entry.key }),
                          });
                          pushToast("info", `Started download: ${entry.filename}`);
                        } catch (err) {
                          pushToast(
                            "error",
                            err instanceof Error ? err.message : "Download failed to start."
                          );
                        }
                      }}
                      className={`w-full py-1.5 text-xs flex items-center justify-center gap-1.5 cursor-pointer ${
                        entry.installed ? "rf-btn-secondary opacity-60" : "rf-btn-primary"
                      }`}
                    >
                      <Download className="w-3.5 h-3.5" />
                      <span>{entry.installed ? t("Installed") : t("Download")}</span>
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Model Details Drawer */}
        {selectedModel && subTab === "installed" && (
          <aside className="rf-elevated w-80 lg:w-96 border-l p-4 overflow-y-auto shrink-0 space-y-3 text-xs">
            <div className="flex items-center justify-between">
              <h2 className="font-semibold truncate">{selectedModel.display_name}</h2>
              <button
                onClick={() => setSelectedModel(null)}
                className="p-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="text-[11px] text-[var(--rf-text-muted)] break-all">
              {selectedModel.name}
            </div>
            {selectedModel.trigger_words.length > 0 && (
              <div className="rf-panel rounded-lg p-2.5 space-y-1">
                <div className="font-semibold text-[var(--rf-text-muted)]">{t("Trigger words")}</div>
                <div className="flex flex-wrap gap-1">
                  {selectedModel.trigger_words.map((w) => (
                    <span
                      key={w}
                      className="px-1.5 py-0.5 rounded bg-[var(--rf-bg-input)] border border-[var(--rf-border)] text-[11px]"
                    >
                      {w}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {selectedModel.kind === "checkpoints" && (
              <>
                <div className="flex flex-col gap-2">
                  <button
                    onClick={async () => {
                      const res = await apiFetch<{ summary: string }>(
                        `/api/v1/models/checkpoints/${encodeURIComponent(selectedModel.name)}/inspect`,
                        { method: "POST" }
                      );
                      setInspectSummary(res.summary);
                    }}
                    className="rf-btn-secondary py-1.5 px-3 flex items-center justify-center gap-1.5 cursor-pointer"
                  >
                    <ShieldCheck className="w-3.5 h-3.5" />
                    <span>{t("Inspect & check weights")}</span>
                  </button>
                  <button
                    onClick={async () => {
                      try {
                        const res = await apiFetch<{ filename: string }>(
                          `/api/v1/models/checkpoints/${encodeURIComponent(selectedModel.name)}/convert`,
                          { method: "POST", body: JSON.stringify({ target_dtype: "fp16" }) }
                        );
                        pushToast("success", `Created FP16 copy: ${res.filename}`);
                        loadInstalled();
                      } catch (err) {
                        pushToast("error", err instanceof Error ? err.message : "Conversion failed.");
                      }
                    }}
                    className="rf-btn-secondary py-1.5 px-3 flex items-center justify-center gap-1.5 cursor-pointer"
                  >
                    <Cpu className="w-3.5 h-3.5" />
                    <span>{t("Create FP16 copy")}</span>
                  </button>
                </div>

                {inspectSummary && (
                  <pre className="rf-panel rounded-lg p-2.5 text-[11px] whitespace-pre-wrap">
                    {inspectSummary}
                  </pre>
                )}

                {componentsData && (
                  <div className="rf-panel rounded-lg p-2.5 space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold flex items-center gap-1">
                        <Layers className="w-3.5 h-3.5" />
                        {t("Components")}
                      </span>
                      <button
                        onClick={async () => {
                          await apiFetch(
                            `/api/v1/models/checkpoints/${encodeURIComponent(selectedModel.name)}/components/download`,
                            { method: "POST" }
                          );
                          pushToast("info", t("Queued missing components."));
                        }}
                        className="text-[11px] text-[var(--rf-accent)] hover:underline cursor-pointer"
                      >
                        {t("Download missing")}
                      </button>
                    </div>
                    <div className="space-y-1 text-[11px] text-[var(--rf-text-muted)]">
                      {(
                        ((componentsData.inventory as { rows?: Array<Record<string, unknown>> })?.rows ||
                          [])
                      ).map((row, idx) => (
                        <div key={idx} className="flex justify-between gap-2">
                          <span className="truncate">{String(row.label || row.key)}</span>
                          <span className="shrink-0">{String(row.status)}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}
          </aside>
        )}
      </div>
    </div>
  );
};
