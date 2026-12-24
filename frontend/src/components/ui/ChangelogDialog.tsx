import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeSanitize from "rehype-sanitize";
import remarkGfm from "remark-gfm";
import { X } from "lucide-react";
import { IconButton } from "@/components/ui/IconButton";
import { useDialogFocus } from "@/hooks/useDialogFocus";
import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";

/** What changed in each release (update_log.md), opened from the version number. */
export function ChangelogDialog({ version, onClose }: { version?: string; onClose: () => void }) {
  const { t } = useI18n();
  const [text, setText] = useState<string | null>(null);
  const box = useRef<HTMLDivElement>(null);
  useDialogFocus(box);

  useEffect(() => {
    let cancelled = false;
    apiFetch<{ markdown: string }>("/api/v1/changelog")
      .then((res) => !cancelled && setText(res.markdown || ""))
      .catch(() => !cancelled && setText(""));
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div
      className="fixed inset-0 z-50 bg-black/60 flex items-center justify-center p-4"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        ref={box}
        role="dialog"
        aria-modal="true"
        aria-labelledby="rf-changelog-title"
        tabIndex={-1}
        className="rf-elevated rounded-2xl outline-none border border-[var(--rf-border-strong)] shadow-2xl w-full max-w-3xl max-h-[85vh] flex flex-col"
      >
        <div className="flex items-center justify-between gap-3 px-5 py-3 border-b border-[var(--rf-border)]">
          <h2 id="rf-changelog-title" className="text-sm font-semibold">
            {t("What's new")}
            {version && (
              <span className="ml-2 font-normal text-[var(--rf-text-muted)]">v{version}</span>
            )}
          </h2>
          <IconButton icon={X} label={t("Close")} onClick={onClose} />
        </div>
        <div className="overflow-y-auto px-5 py-4 text-xs leading-relaxed rf-changelog">
          {text === null ? (
            <div className="text-[var(--rf-text-muted)]">{t("Loading...")}</div>
          ) : text ? (
            <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[rehypeSanitize]}>
              {text}
            </ReactMarkdown>
          ) : (
            <div className="text-[var(--rf-text-muted)]">{t("No changelog is available.")}</div>
          )}
        </div>
        <div className="flex justify-end px-5 py-3 border-t border-[var(--rf-border)]">
          <button
            type="button"
            onClick={onClose}
            className="rf-btn-secondary px-4 py-1.5 text-xs cursor-pointer"
          >
            {t("Close")}
          </button>
        </div>
      </div>
    </div>
  );
}
