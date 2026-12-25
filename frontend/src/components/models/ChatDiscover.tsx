import React, { useEffect, useState } from "react";
import { Eye, Loader2 } from "lucide-react";
import { apiFetch } from "@/api/client";
import { DetailsPanel } from "@/components/models/DetailsPanel";
import { FilterChips } from "@/components/models/FilterChips";
import { ListState } from "@/components/models/ListState";
import { ModelCard, MODEL_GRID } from "@/components/models/ModelCard";
import { Badge, type Tone } from "@/components/ui/Badge";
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
  {
    id: "curated",
    label: "Curated",
    hint: "LM Studio's curated GGUF builds (lmstudio-community)",
  },
  { id: "newest", label: "Newest", hint: "The latest curated builds" },
  { id: "trending", label: "Trending", hint: "Trending GGUF models on Hugging Face" },
];

const FIT_LABELS: Record<Quantization["fit"], [string, Tone]> = {
  full_gpu: ["Fits on the GPU", "success"],
  partial_gpu: ["Partly on the GPU (slower)", "warning"],
  cpu: ["CPU only (slow)", "warning"],
  too_large: ["Too large for this PC", "danger"],
};

/**
 * Find chat models like LM Studio: curated builds (lmstudio-community), the newest and
 * trending GGUF repositories, or a search; then each quantization with its size, the
 * memory it needs and whether it fits this PC, the best fitting one marked.
 */
export const ChatDiscover: React.FC<{ query: string; refreshTick?: number }> = ({
  query,
  refreshTick = 0,
}) => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const locale = useAppStore((s) => s.locale);
  const [feed, setFeed] = useState("curated");
  // Chat models talk (and may also see); vision models are made to read pictures.
  const [kind, setKind] = useState<"chat" | "vision">("chat");
  const [items, setItems] = useState<DiscoverItem[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<DiscoverItem | null>(null);
  const [files, setFiles] = useState<RepoFiles | null>(null);
  const [filesError, setFilesError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const [withVision, setWithVision] = useState(true);
  const searching = query.trim().length >= 2;

  useEffect(() => {
    let live = true;
    const params = new URLSearchParams({
      feed: searching ? "search" : feed,
      q: query.trim(),
      kind,
    });
    // A search waits for a pause in typing: every request asks Hugging Face.
    const timer = window.setTimeout(
      () => {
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
      },
      searching ? 350 : 0,
    );
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [feed, kind, query, searching, retry, refreshTick, t]);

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
        if (live) setFilesError(err instanceof Error ? err.message : t("Failed"));
      });
    return () => {
      live = false;
    };
  }, [selected, retry, t]);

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

  const open = (item: DiscoverItem | null) => {
    setSelected(item);
    setFiles(null);
    setFilesError(null);
  };

  return (
    <div className="flex min-w-0 flex-col-reverse gap-4 lg:flex-row lg:items-start">
      <div className="min-w-0 flex-1 space-y-4">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <div role="group" aria-label={t("Model kind")} className="rf-segmented">
            {(
              [
                ["chat", t("Chat models"), t("Talk, write and use tools; some also read pictures")],
                [
                  "vision",
                  t("Vision models"),
                  t("Made to read pictures: describe, caption, review"),
                ],
              ] as const
            ).map(([id, label, hint]) => (
              <button
                key={id}
                type="button"
                aria-pressed={kind === id}
                data-active={kind === id}
                title={hint}
                onClick={() => {
                  setKind(id);
                  open(null);
                  setItems(null);
                }}
                className="rf-segmented-btn"
              >
                {label}
              </button>
            ))}
          </div>
          {!searching && (
            <FilterChips
              label={t("Chat model feed")}
              value={feed}
              onChange={(id) => {
                setFeed(id);
                setItems(null);
              }}
              chips={FEEDS.map((item) => ({
                value: item.id,
                label: t(item.label),
                title: t(item.hint),
              }))}
            />
          )}
        </div>
        {!searching && !error && (
          <p className="rf-hint">{t(FEEDS.find((item) => item.id === feed)?.hint ?? "")}</p>
        )}
        {!items?.length ? (
          <ListState
            loading={items === null}
            error={error}
            needsOnline
            onRetry={() => {
              setItems(null);
              setError(null);
              setRetry((n) => n + 1);
            }}
          />
        ) : (
          <div className={MODEL_GRID}>
            {items.map((item) => (
              <ModelCard
                key={item.repository}
                media="chat"
                picture={false}
                label={item.author}
                title={item.name}
                selected={selected?.repository === item.repository}
                onOpen={() => open(item)}
                facts={
                  <>
                    <div>{[item.parameters, item.architecture].filter(Boolean).join(" · ")}</div>
                    <div>
                      {t("{count} downloads", { count: item.downloads.toLocaleString(locale) })} ·{" "}
                      {item.updated}
                    </div>
                    {item.license && <div className="truncate">{item.license}</div>}
                  </>
                }
                // What it can do, as LM Studio marks it: tools, pictures, reasoning.
                badges={
                  <>
                    {item.tools && (
                      <Badge
                        title={t(
                          "It can call tools: Chat can make images, video and audio with it",
                        )}
                      >
                        {t("Tools")}
                      </Badge>
                    )}
                    {item.vision && (
                      <Badge title={t("It reads pictures (with its vision projector)")}>
                        <Eye aria-hidden className="h-3 w-3" />
                        {t("Vision")}
                      </Badge>
                    )}
                    {item.reasoning && (
                      <Badge title={t("It thinks before it answers")}>{t("Reasoning")}</Badge>
                    )}
                    {item.curated && feed !== "curated" && (
                      <Badge tone="accent">{t("Curated")}</Badge>
                    )}
                  </>
                }
              />
            ))}
          </div>
        )}
      </div>

      {selected && (
        <DetailsPanel
          id={selected.repository}
          title={selected.name}
          subtitle={selected.repository}
          onClose={() => open(null)}
        >
          {filesError ? (
            <div role="alert" className="space-y-2">
              <p>{t(filesError)}</p>
              <button
                type="button"
                onClick={() => {
                  setFilesError(null);
                  setRetry((n) => n + 1);
                }}
                className="rf-btn-secondary min-h-8 cursor-pointer px-3"
              >
                {t("Try again")}
              </button>
            </div>
          ) : !files ? (
            <p role="status" className="flex items-center gap-1.5 text-[var(--rf-text-muted)]">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              {t("Reading its files...")}
            </p>
          ) : (
            <>
              {files.vision && files.projectors[0] && (
                <label className="flex cursor-pointer items-start gap-2">
                  <input
                    type="checkbox"
                    checked={withVision}
                    onChange={(e) => setWithVision(e.target.checked)}
                    className="mt-0.5"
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
              <ul className="space-y-3">
                {files.quantizations.map((row) => {
                  const [fitLabel, tone] = FIT_LABELS[row.fit];
                  return (
                    <li
                      key={row.name}
                      className="space-y-1.5 border-b border-[var(--rf-border)] pb-3 last:border-0 last:pb-0"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="flex min-w-0 flex-wrap items-center gap-1.5 text-sm font-medium">
                          {row.quant}
                          {row.recommended && <Badge tone="accent">{t("Recommended")}</Badge>}
                        </span>
                        <button
                          type="button"
                          disabled={row.installed || row.fit === "too_large"}
                          onClick={() => void download(row)}
                          className={`${
                            row.recommended && !row.installed
                              ? "rf-btn-primary"
                              : "rf-btn-secondary"
                          } min-h-8 shrink-0 cursor-pointer px-3 text-xs`}
                        >
                          {row.installed ? t("Installed") : t("Download")}
                        </button>
                      </div>
                      <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                        <Badge tone={tone}>{t(fitLabel)}</Badge>
                        <span className="rf-hint tabular-nums">
                          {[
                            formatSize(row.bytes),
                            t("needs ~{size}", { size: formatSize(row.memory_bytes) }),
                            row.files.length > 1
                              ? t("{count} parts", { count: row.files.length })
                              : "",
                          ]
                            .filter(Boolean)
                            .join(" · ")}
                        </span>
                      </div>
                    </li>
                  );
                })}
              </ul>
            </>
          )}
        </DetailsPanel>
      )}
    </div>
  );
};
