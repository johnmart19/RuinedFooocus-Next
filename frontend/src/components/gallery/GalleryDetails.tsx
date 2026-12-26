import {
  Copy,
  Download,
  FolderOpen,
  Loader2,
  Maximize2,
  Minimize2,
  PenTool,
  RotateCcw,
  Trash2,
  X,
} from "lucide-react";
import type { GalleryItem } from "@/api/types";
import { ItemView } from "@/components/gallery/ItemView";
import { itemTitle, madeText } from "@/components/gallery/itemText";
import { SettingsList } from "@/components/gallery/SettingsList";
import { ConvertSave } from "@/components/media/ConvertSave";
import { HandoffActions } from "@/components/media/HandoffActions";
import { IconButton } from "@/components/ui/IconButton";
import { SIDE_PANEL } from "@/components/ui/sidePanel";
import { useResultActions } from "@/hooks/useResultActions";
import { useI18n } from "@/i18n/useI18n";
import { toolResult } from "@/lib/editorTools";
import { useAppStore } from "@/stores/useAppStore";

const ACTION =
  "rf-btn-secondary min-h-9 px-2.5 flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50";

/** Everything about the selected result: what to do with it, what it was made from,
 * and where its file is. */
export function GalleryDetails({
  item,
  meta,
  loading,
  missing,
  focused,
  onToggleFocus,
  onClose,
  onReplay,
  onDelete,
  onGone,
}: {
  item: GalleryItem;
  meta: Record<string, unknown> | null;
  loading: boolean;
  missing: boolean;
  focused: boolean;
  onToggleFocus: () => void;
  onClose: () => void;
  onReplay: () => void;
  onDelete: () => void;
  onGone: () => void;
}) {
  const { t } = useI18n();
  const locale = useAppStore((s) => s.locale);
  const openInEditor = useAppStore((s) => s.openInEditor);
  const actions = useResultActions();
  const file = { path: item.path, url: item.image_url, filename: item.filename };
  const title = itemTitle(item, t, locale);
  const made = madeText(item, locale);

  const hasSetup = Boolean(item.prompt || item.model) || (item.seed ?? null) !== null;
  return (
    <aside
      aria-label={t("Details")}
      // The large view needs a narrow window for itself.
      className={`space-y-4 overflow-y-auto p-4 lg:w-80 xl:w-96 ${focused ? "max-lg:hidden" : ""} ${SIDE_PANEL}`}
    >
      <div className="flex items-center gap-1">
        <h2 className="rf-heading min-w-0 flex-1 truncate">{t("Details")}</h2>
        <IconButton
          icon={focused ? Minimize2 : Maximize2}
          label={focused ? t("Back to the grid") : t("Open large (double-click)")}
          onClick={onToggleFocus}
        />
        <IconButton icon={X} label={t("Close")} onClick={onClose} />
      </div>

      {!focused && <ItemView item={item} place="drawer" alt={title} />}

      <div className="grid grid-cols-2 gap-2 text-xs">
        {/* A MIDI file is a result to download or open in a DAW; nothing in
            Create or the Editor takes MIDI as an input. */}
        {/* A tool's result was not made from a prompt, and a file from elsewhere carries
            no settings: nothing to set up again. */}
        {item.kind !== "midi" && hasSetup && !toolResult(String(item.model ?? "")) && (
          <button
            type="button"
            onClick={onReplay}
            className="rf-btn-primary col-span-2 flex min-h-10 cursor-pointer items-center justify-center gap-1.5 px-3 text-sm"
          >
            <RotateCcw className="h-4 w-4" />
            <span>{t("Reuse setup")}</span>
          </button>
        )}
        {item.kind !== "midi" && (
          <button type="button" onClick={() => openInEditor(item.path)} className={ACTION}>
            <PenTool className="h-3.5 w-3.5" />
            <span>{t("Open in Editor")}</span>
          </button>
        )}
        <button type="button" onClick={() => void actions.save(file)} className={ACTION}>
          <Download className="h-3.5 w-3.5" />
          <span>{t("Save a copy")}</span>
        </button>
        <HandoffActions file={file} kind={item.kind || "image"} buttonClassName={ACTION} />
        {actions.canReveal && (
          <button type="button" onClick={() => void actions.reveal(file)} className={ACTION}>
            <FolderOpen className="h-3.5 w-3.5" />
            <span>{t("Show in folder")}</span>
          </button>
        )}
        {(item.kind === "video" || item.kind === "audio") && (
          <ConvertSave file={file} actions={actions} className="w-full" />
        )}
        <button type="button" onClick={onDelete} className={`${ACTION} text-[var(--rf-danger)]!`}>
          <Trash2 className="h-3.5 w-3.5" />
          <span>{t("Delete")}</span>
        </button>
      </div>

      {missing && (
        <div className="space-y-2 rounded-lg bg-[var(--rf-bg-input)] p-3 text-xs" role="status">
          <p>{t("This file is no longer in the library.")}</p>
          <button
            type="button"
            onClick={onGone}
            className="rf-btn-secondary min-h-8 cursor-pointer px-2.5"
          >
            {t("Close and refresh")}
          </button>
        </div>
      )}

      {Boolean(meta?.Prompt) && (
        <PromptText
          label={t("Prompt")}
          text={String(meta?.Prompt)}
          onCopy={() => void actions.copy(String(meta?.Prompt), "Copied prompt")}
        />
      )}
      {Boolean(meta?.["Negative Prompt"]) && (
        <PromptText label={t("Negative prompt")} text={String(meta?.["Negative Prompt"])} />
      )}

      {loading ? (
        <p className="rf-hint flex items-center gap-1.5" role="status">
          <Loader2 className="h-3.5 w-3.5 animate-spin" />
          {t("Reading settings...")}
        </p>
      ) : (
        meta && (
          <section className="space-y-1.5">
            <h3 className="rf-label">{t("Settings")}</h3>
            <SettingsList meta={meta} kind={item.kind} />
          </section>
        )
      )}

      <section className="space-y-1.5">
        <h3 className="rf-label">{t("File")}</h3>
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
          <dt className="text-[var(--rf-text-dim)]">{t("Filename")}</dt>
          <dd className="min-w-0 [overflow-wrap:anywhere]">{item.filename}</dd>
          {made && (
            <>
              <dt className="text-[var(--rf-text-dim)]">{t("Made on")}</dt>
              <dd>{made}</dd>
            </>
          )}
          <dt className="text-[var(--rf-text-dim)]">{t("Location")}</dt>
          <dd className="min-w-0 [overflow-wrap:anywhere]">
            {item.path.slice(0, -item.filename.length).replace(/[\\/]$/, "")}
          </dd>
        </dl>
      </section>
    </aside>
  );
}

function PromptText({ label, text, onCopy }: { label: string; text: string; onCopy?: () => void }) {
  const { t } = useI18n();
  return (
    <section className="space-y-1">
      <div className="flex min-h-6 items-center justify-between gap-2">
        <h3 className="rf-label">{label}</h3>
        {onCopy && (
          <button
            type="button"
            onClick={onCopy}
            aria-label={t("Copy prompt")}
            className="rf-btn-ghost flex min-h-6 cursor-pointer items-center gap-1 px-1.5 text-xs"
          >
            <Copy className="h-3.5 w-3.5" />
            <span>{t("Copy")}</span>
          </button>
        )}
      </div>
      <p className="max-h-60 overflow-y-auto text-sm whitespace-pre-wrap [overflow-wrap:anywhere]">
        {text}
      </p>
    </section>
  );
}
