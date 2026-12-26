import type { ReactNode } from "react";
import { Loader2, Paperclip, X } from "lucide-react";
import { mediaUrl } from "@/api/client";
import type { useChatFiles } from "@/components/chat/useChatFiles";
import { useI18n } from "@/i18n/useI18n";

/** The files that go with the next message, above its text. */
export function AttachedFiles({ files }: { files: ReturnType<typeof useChatFiles> }) {
  const { t } = useI18n();
  const { pictures, documents, attaching } = files;
  if (!pictures.length && !documents.length && !attaching) return null;
  return (
    <div className="flex flex-wrap gap-2 px-3 pt-3 text-xs">
      {pictures.map((path) => {
        const name = files.pictureNames[path] ?? path.split(/[\\/]/).pop() ?? "";
        return (
          <AttachmentChip
            key={path}
            name={name}
            title={name}
            onRemove={() => files.removePicture(path)}
          >
            <img src={mediaUrl(path)} alt="" className="h-8 w-8 rounded object-cover" />
          </AttachmentChip>
        );
      })}
      {documents.map((doc) => (
        <AttachmentChip
          key={doc.path}
          name={doc.name}
          title={`${doc.name}\n${t("Stays for your next questions, until you remove it.")}`}
          onRemove={() => files.removeDocument(doc.path)}
        >
          <Paperclip className="ml-1 h-4 w-4 shrink-0" />
        </AttachmentChip>
      ))}
      {attaching && (
        <span
          role="status"
          className="flex min-h-8 items-center gap-2 rounded-lg border border-dashed border-[var(--rf-border-strong)] px-2 text-[var(--rf-text-muted)]"
        >
          <Loader2 className="h-4 w-4 shrink-0 animate-spin" />
          <span className="max-w-48 truncate">{attaching}</span>
        </span>
      )}
    </div>
  );
}

/** A file that goes with the next message, and the way to take it off. */
function AttachmentChip({
  name,
  title,
  onRemove,
  children,
}: {
  name: string;
  title: string;
  onRemove: () => void;
  children: ReactNode;
}) {
  const { t } = useI18n();
  return (
    <span className="flex items-center gap-2 rounded-lg border border-[var(--rf-border-strong)] bg-[var(--rf-bg-panel)] p-1">
      {children}
      <span className="max-w-48 truncate" title={title}>
        {name}
      </span>
      <button
        type="button"
        aria-label={t("Remove {name}", { name })}
        title={t("Remove {name}", { name })}
        onClick={onRemove}
        className="rf-btn-ghost grid h-6 w-6 cursor-pointer place-items-center"
      >
        <X className="h-3.5 w-3.5" />
      </button>
    </span>
  );
}
