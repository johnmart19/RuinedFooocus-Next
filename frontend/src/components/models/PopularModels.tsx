import { Download, ExternalLink } from "lucide-react";
import { apiFetch } from "@/api/client";
import { MODEL_GRID, ModelCard } from "@/components/models/ModelCard";
import { Badge } from "@/components/ui/Badge";
import { useI18n } from "@/i18n/useI18n";
import { familyLabel } from "@/lib/familyLabel";
import { formatSize } from "@/lib/formatSize";
import { useAppStore } from "@/stores/useAppStore";

export interface PopularPayload {
  source: string;
  category: string;
  sort: string;
  status: string;
  sources: string[];
  categories: Record<string, string[]>;
  sorts: Record<string, string[]>;
  periods: string[];
  /** Civitai: the installed models' classes it lists something for. */
  made_for?: string[];
  items: Array<Record<string, unknown>>;
}

const OFFLINE_LIST = "You are offline: this is the list from last time.";

/** Models of a website's list, as cards: what each is, its size, how liked it is. */
export function PopularModels({
  payload,
  media,
  includePaid,
  partsByBase,
  artworkTick,
  busy,
  onRetry,
}: {
  payload: PopularPayload;
  media: string;
  includePaid: boolean;
  /** What a base model's text encoder and VAE add to the download. */
  partsByBase: Record<string, number | null>;
  artworkTick: number;
  /** A newer list is on its way. */
  busy: boolean;
  /** Load the list again, once online. */
  onRetry: () => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const locale = useAppStore((s) => s.locale);
  const offline = useAppStore((s) => Boolean(s.bootstrap?.health?.offline));
  const toggleOffline = useAppStore((s) => s.toggleOffline);

  const download = async (entry: Record<string, unknown>, name: string) => {
    try {
      const res = await apiFetch<{ started?: string[] }>("/api/v1/models/popular/download", {
        method: "POST",
        body: JSON.stringify({ source: payload.source, entry }),
      });
      pushToast(
        "info",
        t("Queued {count} download(s) for {name}", { count: res.started?.length ?? 1, name }),
      );
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Download failed to start."));
    }
  };

  const hidesAll =
    !includePaid && payload.items.length > 0 && payload.items.every((entry) => entry.paid);

  return (
    <div className="space-y-3" aria-busy={busy}>
      {hidesAll && (
        <p role="status" className="rf-hint">
          {t("Everything found here is paid. Turn on Paid above to see it.")}
        </p>
      )}
      {payload.status && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <p className="rf-hint">{offline ? t(OFFLINE_LIST) : payload.status}</p>
          {offline && (
            <button
              type="button"
              onClick={async () => {
                await toggleOffline();
                onRetry();
              }}
              className="rf-btn-secondary min-h-8 cursor-pointer px-3 text-xs"
            >
              {t("Go online")}
            </button>
          )}
        </div>
      )}
      <div className={`${MODEL_GRID} ${busy ? "opacity-60" : ""}`}>
        {payload.items
          // Paid models stay hidden unless the Paid switch is on.
          .filter((entry) => includePaid || !entry.paid)
          .map((entry, index) => {
            // A ComfyUI template's title in the UI language (others stay as named).
            const title = t(String(entry.name || entry.title || entry.filename || `Item ${index}`));
            const family = String(entry.family || entry.base || entry.category || "");
            const preview = typeof entry.preview_url === "string" ? entry.preview_url : "";
            const installed = Boolean(entry.installed);
            // Civitai serves some files only to signed-in users; RF cannot download them.
            const needsLogin = Boolean(entry.needs_login);
            // Sold on Civitai: it downloads once the account has bought access.
            const paid = Boolean(entry.paid);
            const bytes = [entry.bytes, entry.size].find((value) => typeof value === "number");
            const partBytes = partsByBase[String(entry.base || "")];
            const page = typeof entry.page === "string" ? entry.page : "";
            const downloads = typeof entry.downloads === "number" ? entry.downloads : 0;
            return (
              <ModelCard
                key={String(entry.key || `${title}-${index}`)}
                media={media}
                preview={preview && `${preview}${artworkTick > 0 ? `&v=${artworkTick}` : ""}`}
                mature={Boolean(entry.mature)}
                label={familyLabel(family)}
                title={title}
                description={typeof entry.description === "string" ? entry.description : ""}
                facts={
                  <>
                    <div
                      title={
                        partBytes
                          ? t(
                              "Its workflow also loads a text encoder and VAE; they download with it unless the file carries them.",
                            )
                          : undefined
                      }
                    >
                      {[
                        formatSize(bytes as number | undefined),
                        partBytes
                          ? t("up to {size} of parts", { size: formatSize(partBytes) })
                          : "",
                      ]
                        .filter(Boolean)
                        .join(" + ")}
                    </div>
                    {downloads > 0 && (
                      <div>
                        {t("{count} downloads", { count: downloads.toLocaleString(locale) })}
                      </div>
                    )}
                  </>
                }
                badges={paid && <Badge tone="warning">{t("Paid")}</Badge>}
              >
                <div className="flex gap-1.5">
                  <button
                    type="button"
                    disabled={installed || needsLogin}
                    title={
                      needsLogin
                        ? t("Civitai only serves this file to signed-in users.")
                        : paid
                          ? t("A paid file: buy access on its Civitai page first.")
                          : undefined
                    }
                    onClick={() => void download(entry, title)}
                    className="rf-btn-secondary flex min-h-8 min-w-0 flex-1 cursor-pointer items-center justify-center gap-1.5 px-2 text-xs"
                  >
                    {!installed && !needsLogin && <Download className="h-3.5 w-3.5 shrink-0" />}
                    <span className="truncate">
                      {installed
                        ? t("Installed")
                        : needsLogin
                          ? t("Needs a Civitai login")
                          : paid
                            ? t("Paid on Civitai · Download")
                            : t("Download")}
                    </span>
                  </button>
                  {page && (
                    <a
                      href={page}
                      target="_blank"
                      rel="noreferrer"
                      aria-label={`${t("Info")}: ${title}`}
                      title={t("Info")}
                      className="rf-btn-ghost grid h-8 w-8 shrink-0 place-items-center"
                    >
                      <ExternalLink className="h-4 w-4" />
                    </a>
                  )}
                </div>
              </ModelCard>
            );
          })}
      </div>
    </div>
  );
}
