import React, { useEffect, useState } from "react";
import { Eye, Loader2, Star } from "lucide-react";
import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { formatSize } from "@/lib/formatSize";
import { useAppStore } from "@/stores/useAppStore";

interface DiscoverItem {
  repository: string;
  name: string;
  author: string;
  curated: boolean;
  downloads: number;
  likes: number;
  updated: string;
  parameters: string | null;
  architecture: string | null;
  context_length: number | null;
  vision: boolean;
  tools: boolean;
  reasoning: boolean;
  license: string | null;
}

interface Quantization {
  quant: string;
  name: string;
  bytes: number;
  memory_bytes: number;
  fit: "full_gpu" | "partial_gpu" | "cpu" | "too_large";
  recommended: boolean;
  installed: boolean;
  files: Array<{ name: string }>;
}

interface RepoFiles {
  repository: string;
  vision: boolean;
  projectors: Array<{ name: string; bytes: number }>;
  quantizations: Quantization[];
  gpu_vram_bytes: number | null;
}

const FEEDS = [
  { id: "curated", label: "Curated" },
  { id: "newest", label: "Newest" },
  { id: "trending", label: "Trending" },
];

const FIT_LABELS: Record<Quantization["fit"], [string, string]> = {
  full_gpu: ["Fits on the GPU", "text-emerald-400"],
  partial_gpu: ["Partly on the GPU (slower)", "text-amber-400"],
  cpu: ["CPU only (slow)", "text-orange-400"],
  too_large: ["Too large for this PC", "text-red-400"],
};

/**
 * Find chat models like LM Studio: curated builds (lmstudio-community), the newest and
 * trending GGUF repositories, or a search; then each quantization with its size, the
 * memory it needs and whether it fits this PC, the best fitting one marked.
 */
export const ChatDiscover: React.FC<{ query: string }> = ({ query }) => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [feed, setFeed] = useState("curated");
  // Chat models talk (and may also see); vision models are made to read pictures.
  const [kind, setKind] = useState<"chat" | "vision">("chat");
  const [items, setItems] = useState<DiscoverItem[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<DiscoverItem | null>(null);
  const [files, setFiles] = useState<RepoFiles | null>(null);
  const [withVision, setWithVision] = useState(true);
  const searching = query.trim().length >= 2;

  useEffect(() => {
    let live = true;
    const params = new URLSearchParams({
      feed: searching ? "search" : feed,
      q: query.trim(),
      kind,
    });
    apiFetch<{ items: DiscoverItem[] }>(`/api/v1/chat/discover?${params.toString()}`)
      .then((res) => {
        if (!live) return;
        setItems(res.items);
        setError(null);
      })
      .catch((err) => {
        if (!live) return;
        setItems([]);
        setError(err instanceof Error ? err.message : t("Failed"));
      });
    return () => {
      live = false;
    };
  }, [feed, kind, query, searching, t]);

  useEffect(() => {
    if (!selected) return;
    let live = true;
    apiFetch<RepoFiles>(
      `/api/v1/chat/discover/files?repo=${encodeURIComponent(selected.repository)}`,
    )
      .then((res) => {
        if (live) setFiles(res);
      })
      .catch((err) => {
        if (live) pushToast("error", err instanceof Error ? err.message : t("Failed"));
      });
    return () => {
      live = false;
    };
  }, [selected, pushToast, t]);

  const download = async (row: Quantization) => {
    if (!files) return;
    try {
      await apiFetch("/api/v1/chat/discover/download", {
        method: "POST",
        body: JSON.stringify({
          repo: files.repository,
          quant: row.quant,
          vision: withVision,
          kind,
        }),
      });
      pushToast("info", t("Downloading {name}. Follow it under Downloads.", { name: row.name }));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  return (
    <div className="flex flex-col lg:flex-row gap-3 min-h-0">
      <div className="flex-1 min-w-0 space-y-2">
        <div
          className="flex flex-wrap items-center gap-1"
          role="group"
          aria-label={t("Model kind")}
        >
          {(
            [
              ["chat", t("Chat models"), t("Talk, write and use tools; some also read pictures")],
              ["vision", t("Vision models"), t("Made to read pictures: describe, caption, review")],
            ] as const
          ).map(([id, label, hint]) => (
            <button
              key={id}
              type="button"
              aria-pressed={kind === id}
              title={hint}
              onClick={() => {
                setKind(id);
                setSelected(null);
                setItems(null);
              }}
              className={`px-3 py-1 rounded-lg text-xs font-medium cursor-pointer ${
                kind === id ? "bg-[var(--rf-accent)] text-white" : "rf-btn-secondary"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
        {!searching && (
          <div className="flex flex-wrap gap-1" role="group" aria-label={t("Chat model feed")}>
            {FEEDS.map((f) => (
              <button
                key={f.id}
                type="button"
                aria-pressed={feed === f.id}
                onClick={() => setFeed(f.id)}
                className={`px-2.5 py-1 rounded-full text-xs cursor-pointer ${
                  feed === f.id
                    ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] font-semibold"
                    : "rf-btn-secondary"
                }`}
              >
                {t(f.label)}
              </button>
            ))}
            <span className="text-[0.6875rem] text-[var(--rf-text-dim)] self-center ml-1">
              {feed === "curated"
                ? t("LM Studio's curated GGUF builds (lmstudio-community)")
                : feed === "newest"
                  ? t("The latest curated builds")
                  : t("Trending GGUF models on Hugging Face")}
            </span>
          </div>
        )}
        {error && <p className="text-xs text-red-400">{error}</p>}
        {items === null ? (
          <p className="text-xs text-[var(--rf-text-muted)] flex items-center gap-1.5">
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
            {t("Loading...")}
          </p>
        ) : (
          <div className="grid sm:grid-cols-2 xl:grid-cols-3 gap-2">
            {items.map((item) => (
              <button
                key={item.repository}
                type="button"
                onClick={() => {
                  setSelected(item);
                  setFiles(null);
                }}
                className={`text-left rf-panel rounded-xl p-3 space-y-1 cursor-pointer border ${
                  selected?.repository === item.repository
                    ? "border-[var(--rf-accent)]"
                    : "border-transparent"
                }`}
              >
                <div className="flex items-center gap-1.5 text-xs font-semibold">
                  <span className="truncate">{item.name}</span>
                  {item.curated && (
                    <Star
                      className="w-3 h-3 shrink-0 text-[var(--rf-accent)]"
                      aria-label={t("Curated")}
                    />
                  )}
                </div>
                {/* What it can do, as LM Studio marks it: tools, pictures, reasoning. */}
                <div className="flex flex-wrap gap-1 text-[0.625rem]">
                  {item.tools && (
                    <span
                      className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-300"
                      title={t("It can call tools: Chat can make images, video and audio with it")}
                    >
                      {t("Tools")}
                    </span>
                  )}
                  {item.vision && (
                    <span
                      className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 inline-flex items-center gap-1"
                      title={t("It reads pictures (with its vision projector)")}
                    >
                      <Eye className="w-3 h-3" />
                      {t("Vision")}
                    </span>
                  )}
                  {item.reasoning && (
                    <span
                      className="px-1.5 py-0.5 rounded bg-violet-500/15 text-violet-300"
                      title={t("It thinks before it answers")}
                    >
                      {t("Reasoning")}
                    </span>
                  )}
                </div>
                <div className="text-[0.6875rem] text-[var(--rf-text-muted)] truncate">
                  {[item.author, item.parameters, item.architecture].filter(Boolean).join(" · ")}
                </div>
                <div className="text-[0.625rem] text-[var(--rf-text-dim)]">
                  {t("{count} downloads", { count: item.downloads.toLocaleString() })} ·{" "}
                  {item.updated}
                  {item.license ? ` · ${item.license}` : ""}
                </div>
              </button>
            ))}
          </div>
        )}
      </div>

      {selected && (
        <aside className="lg:w-[22rem] shrink-0 rf-panel rounded-xl p-3 space-y-2 text-xs self-start">
          <div className="font-semibold break-words">{selected.repository}</div>
          {!files ? (
            <p className="text-[var(--rf-text-muted)] flex items-center gap-1.5">
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              {t("Reading its files...")}
            </p>
          ) : (
            <>
              {files.vision && files.projectors[0] && (
                <label className="flex items-center gap-2 text-[0.6875rem]">
                  <input
                    type="checkbox"
                    checked={withVision}
                    onChange={(e) => setWithVision(e.target.checked)}
                    className="accent-[var(--rf-accent)]"
                  />
                  {t("With its vision projector ({size}): it can read pictures", {
                    size: formatSize(files.projectors[0].bytes),
                  })}
                </label>
              )}
              {files.quantizations.length === 0 && (
                <p className="text-[var(--rf-text-muted)]">
                  {t("No GGUF files in this repository.")}
                </p>
              )}
              {files.quantizations.map((row) => {
                const [fitLabel, fitClass] = FIT_LABELS[row.fit];
                return (
                  <div
                    key={row.name}
                    className={`rounded-lg border p-2 space-y-1 ${
                      row.recommended ? "border-[var(--rf-accent)]" : "border-[var(--rf-border)]"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold">
                        {row.quant}
                        {row.recommended && (
                          <span className="ml-1.5 text-[0.625rem] text-[var(--rf-accent)]">
                            {t("Recommended")}
                          </span>
                        )}
                      </span>
                      <span>{formatSize(row.bytes)}</span>
                    </div>
                    <div className={`text-[0.6875rem] ${fitClass}`}>
                      {t(fitLabel)} · {t("needs ~{size}", { size: formatSize(row.memory_bytes) })}
                      {row.files.length > 1
                        ? ` · ${t("{count} parts", { count: row.files.length })}`
                        : ""}
                    </div>
                    <button
                      type="button"
                      disabled={row.installed || row.fit === "too_large"}
                      onClick={() => download(row)}
                      className="rf-btn-primary px-2.5 py-1 text-[0.6875rem] disabled:opacity-50"
                    >
                      {row.installed ? t("Installed") : t("Download")}
                    </button>
                  </div>
                );
              })}
            </>
          )}
        </aside>
      )}
    </div>
  );
};
