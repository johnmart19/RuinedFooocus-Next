import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Bot,
  Copy,
  FileText,
  Loader2,
  Pencil,
  RotateCcw,
  Volume2,
  Wand2,
} from "lucide-react";
import { mediaUrl } from "@/api/client";
import type { GenerationJob } from "@/api/types";
import { ChatJobCard } from "@/components/chat/ChatJobCard";
import { ChatMarkdown } from "@/components/chat/ChatMarkdown";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";
import { withThoughtOpened } from "@/lib/chatHistory";
import { errorWords } from "@/lib/errorWords";

export interface AttachmentSourceRef {
  id?: string;
  name?: string;
  start?: number;
  end?: number;
  page?: number;
}

export interface ChatMsg {
  role: "user" | "assistant";
  content: string;
  images?: string[];
  reasoning?: string;
  sources?: AttachmentSourceRef[];
  promptProposal?: { prompt: string };
  /** Why this reply stopped or never started; shown in the reply, not sent back. */
  failed?: string;
  /** The compacted older messages: sent as part of the system prompt. */
  summary?: boolean;
  /** Summarized by a compaction: still shown, no longer sent to the model. */
  compacted?: boolean;
  /** Sent by the page itself, see sentByPage. */
  auto?: boolean;
}

/** The parts of a reply: its thoughts (also one still being written) and its text. */
function replyParts(content: string, reasoning?: string) {
  const parts: Array<{ kind: "text" | "think"; body: string }> = [];
  if (reasoning && reasoning.trim()) parts.push({ kind: "think", body: reasoning });
  let rest = withThoughtOpened(content);
  while (rest.length > 0) {
    const start = rest.indexOf("<think>");
    if (start === -1) {
      parts.push({ kind: "text", body: rest });
      break;
    }
    if (start > 0) parts.push({ kind: "text", body: rest.slice(0, start) });
    const after = rest.slice(start + 7);
    const end = after.indexOf("</think>");
    if (end === -1) {
      parts.push({ kind: "think", body: after });
      break;
    }
    parts.push({ kind: "think", body: after.slice(0, end) });
    rest = after.slice(end + 8);
  }
  return parts;
}

function Reply({
  content,
  reasoning,
  writing,
  onOpenEditor,
  onJobDone,
}: {
  content: string;
  reasoning?: string;
  /** Still being written: an open thought says so. */
  writing: boolean;
  onOpenEditor: (pathOrUrl: string) => void;
  onJobDone?: (job: GenerationJob) => void;
}) {
  const { t } = useI18n();
  const parts = replyParts(content, reasoning);
  return parts.map((part, idx) => {
    if (part.kind === "think") {
      const thinking = writing && idx === parts.length - 1;
      return (
        <details key={idx} className="my-2 text-[0.8125rem] text-[var(--rf-text-muted)] first:mt-0">
          <summary className="inline-flex min-h-7 cursor-pointer items-center select-none hover:text-[var(--rf-text)]">
            {thinking ? t("Thinking...") : t("Thinking process")}
            {thinking && <Loader2 className="ml-2 h-3.5 w-3.5 animate-spin" />}
          </summary>
          <div className="mt-1 border-l-2 border-[var(--rf-border-strong)] pl-3 leading-relaxed whitespace-pre-wrap">
            {part.body.trim()}
          </div>
        </details>
      );
    }
    // A media tool's job ([[rf-job:12]]) shows live, then as its player or viewer.
    const pieces = part.body.split(/\[\[rf-job:(-?\d+)\]\]/);
    return (
      <React.Fragment key={idx}>
        {pieces.map((piece, i) =>
          i % 2 === 1 ? (
            <ChatJobCard
              key={i}
              jobId={Number(piece)}
              onOpenEditor={onOpenEditor}
              onDone={onJobDone}
            />
          ) : piece.trim() ? (
            <ChatMarkdown key={i} text={piece} onOpenEditor={onOpenEditor} />
          ) : null,
        )}
      </React.Fragment>
    );
  });
}

/** The user's own message as a text box, to ask it differently. */
function MessageEditor({
  text,
  blocked,
  onCancel,
  onSend,
}: {
  text: string;
  /** A reply is being written: nothing can be sent now. */
  blocked: boolean;
  onCancel: () => void;
  onSend: (text: string) => void;
}) {
  const { t } = useI18n();
  const [draft, setDraft] = useState(text);
  const box = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    box.current?.focus();
    box.current?.setSelectionRange(text.length, text.length);
  }, [text]);
  const ready = Boolean(draft.trim()) && !blocked;
  const send = () => ready && onSend(draft.trim());
  return (
    <div className="space-y-2">
      <textarea
        ref={box}
        value={draft}
        rows={3}
        aria-label={t("Message")}
        onChange={(event) => setDraft(event.target.value)}
        onKeyDown={(event) => {
          // Both keys also belong to Japanese, Chinese and Korean input.
          if (event.nativeEvent.isComposing) return;
          if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            send();
          } else if (event.key === "Escape") {
            event.preventDefault();
            onCancel();
          }
        }}
        className="rf-input field-sizing-content max-h-80 min-h-20 w-full resize-none px-3 py-2 text-sm leading-relaxed"
      />
      <div className="flex flex-wrap justify-end gap-2">
        <button
          type="button"
          onClick={onCancel}
          className="rf-btn-secondary min-h-8 cursor-pointer px-3 text-[0.8125rem]"
        >
          {t("Cancel")}
        </button>
        <button
          type="button"
          disabled={!ready}
          onClick={send}
          className="rf-btn-primary min-h-8 cursor-pointer px-3 text-[0.8125rem]"
        >
          {t("Send again")}
        </button>
      </div>
    </div>
  );
}

/** One message: the user's in a bubble on the right, the reply as plain text beside the
 * assistant's picture, with its sources, its actions and what went wrong. */
export function ChatMessage({
  message: m,
  shownContent,
  last,
  streaming,
  waitingFor,
  assistantName,
  assistantPicture,
  onOpenEditor,
  onJobDone,
  onCopy,
  onReadAloud,
  onRegenerate,
  onEdit,
  onApplyPrompt,
}: {
  message: ChatMsg;
  /** The reply's text as shown (a check's verdict is put into words). */
  shownContent: string;
  last: boolean;
  streaming: boolean;
  /** What a reply still being made is waiting for, if anything. */
  waitingFor: string;
  assistantName: string;
  assistantPicture: string;
  onOpenEditor: (pathOrUrl: string) => void;
  onJobDone?: (job: GenerationJob) => void;
  onCopy: () => void;
  onReadAloud?: () => void;
  onRegenerate: () => void;
  /** Sends the user's message again with this text, in place of the old one. */
  onEdit: (text: string) => void;
  onApplyPrompt: (prompt: string) => void;
}) {
  const { t } = useI18n();
  const mine = m.role === "user";
  const [editing, setEditing] = useState(false);
  const bubble = useRef<HTMLDivElement>(null);
  const cancelEdit = () => {
    setEditing(false);
    // The pencil is back once the box is gone.
    requestAnimationFrame(() =>
      bubble.current?.querySelector<HTMLElement>("[data-edit]")?.focus({ preventScroll: true }),
    );
  };
  const writing = streaming && last;
  // Chats saved before kept the words of the language they were written in.
  const stopped = m.failed === "Stopped." || m.failed === t("Stopped.");
  const reason = errorWords(t, m.failed ?? "");
  // Kept in place while a reply is written, so nothing moves when it ends.
  const actions = m.content && (
    <div
      className={`flex items-center transition-opacity group-focus-within:opacity-100 group-hover:opacity-100 ${
        last && !mine ? "" : "opacity-0"
      } ${streaming ? "invisible" : ""} ${mine ? "justify-end" : "-ml-2"}`}
    >
      <IconButton icon={Copy} label={t("Copy")} onClick={onCopy} />
      {mine && (
        <IconButton icon={Pencil} label={t("Edit")} data-edit onClick={() => setEditing(true)} />
      )}
      {onReadAloud && <IconButton icon={Volume2} label={t("Read aloud")} onClick={onReadAloud} />}
      {!mine && last && !m.failed && (
        <IconButton icon={RotateCcw} label={t("Regenerate")} onClick={onRegenerate} />
      )}
    </div>
  );

  if (mine) {
    return (
      <div
        ref={bubble}
        className={`group ml-auto max-w-[85%] ${editing ? "w-full" : "w-fit"} ${
          m.compacted && !editing ? "opacity-60" : ""
        }`}
      >
        <div className="rounded-2xl rounded-br-md bg-[var(--rf-bg-selected)] px-4 py-2.5 text-sm leading-relaxed break-words whitespace-pre-wrap">
          {m.images && m.images.length > 0 && (
            <div className="mb-2 flex flex-wrap gap-2">
              {m.images.map((picture) => (
                <button
                  key={picture}
                  type="button"
                  title={t("Open in Editor")}
                  aria-label={t("Open in Editor")}
                  onClick={() => onOpenEditor(picture)}
                  className="cursor-pointer rounded-lg"
                >
                  <img
                    src={mediaUrl(picture)}
                    alt=""
                    className="h-24 w-24 rounded-lg border border-[var(--rf-border-strong)] object-cover"
                  />
                </button>
              ))}
            </div>
          )}
          {editing ? (
            <MessageEditor
              text={m.content}
              blocked={streaming}
              onCancel={cancelEdit}
              onSend={(text) => {
                setEditing(false);
                onEdit(text);
              }}
            />
          ) : (
            m.content
          )}
        </div>
        {!editing && actions}
      </div>
    );
  }

  return (
    <div className={`group flex gap-3 ${m.compacted ? "opacity-60" : ""}`}>
      <div className="mt-0.5 grid h-8 w-8 shrink-0 place-items-center overflow-hidden rounded-lg bg-[var(--rf-accent-soft)]">
        {assistantPicture ? (
          <img src={assistantPicture} alt={assistantName} className="size-full object-cover" />
        ) : (
          <Bot className="h-4 w-4 text-[var(--rf-accent-text)]" />
        )}
      </div>
      <div className="min-w-0 flex-1 space-y-2 pt-1.5 text-sm break-words">
        {(m.content || m.reasoning) && (
          <div>
            <Reply
              content={shownContent}
              reasoning={m.reasoning}
              writing={writing}
              onOpenEditor={onOpenEditor}
              onJobDone={onJobDone}
            />
          </div>
        )}
        {writing && waitingFor && (
          <div
            role="status"
            className="flex items-center gap-2 text-[0.8125rem] text-[var(--rf-text-muted)]"
          >
            <Loader2 className="h-4 w-4 shrink-0 animate-spin" />
            <span className="min-w-0 [overflow-wrap:anywhere]">{waitingFor}</span>
          </div>
        )}
        {m.failed && (
          <div
            className={`flex flex-wrap items-center gap-x-3 gap-y-2 text-[0.8125rem] ${
              stopped
                ? "text-[var(--rf-text-muted)]"
                : "rounded-xl border border-[color-mix(in_srgb,var(--rf-danger)_40%,transparent)] px-3 py-2.5"
            }`}
          >
            {!stopped && <AlertTriangle className="h-4 w-4 shrink-0 text-[var(--rf-danger)]" />}
            <span role="alert" className="min-w-40 flex-1 whitespace-pre-wrap">
              {stopped
                ? t("Stopped.")
                : m.content
                  ? t("The reply stopped: {reason}", { reason })
                  : t("No reply: {reason}", { reason })}
            </span>
            {last && !streaming && (
              <button
                type="button"
                onClick={onRegenerate}
                className="rf-btn-secondary flex h-8 cursor-pointer items-center gap-1.5 px-3 text-[0.8125rem]"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                {t("Try again")}
              </button>
            )}
          </div>
        )}
        {m.promptProposal && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--rf-border)] bg-[var(--rf-bg-panel)] p-3 text-[0.8125rem]">
            <p className="min-w-40 flex-1 text-[var(--rf-text-muted)]">{m.promptProposal.prompt}</p>
            <button
              type="button"
              onClick={() => onApplyPrompt(m.promptProposal!.prompt)}
              className="rf-btn-secondary flex h-8 shrink-0 cursor-pointer items-center gap-1.5 px-3"
            >
              <Wand2 className="h-4 w-4" />
              {t("Apply prompt to Images")}
            </button>
          </div>
        )}
        {m.sources && m.sources.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {m.sources
              // Two excerpts of one page are one source.
              .filter(
                (source, index, all) =>
                  all.findIndex((s) => s.id === source.id && s.page === source.page) === index,
              )
              .map((source, index) => (
                <span
                  key={index}
                  className="inline-flex max-w-full items-center gap-1.5 rounded-lg border border-[var(--rf-border)] px-2 py-1 text-xs text-[var(--rf-text-muted)]"
                >
                  <FileText className="h-3.5 w-3.5 shrink-0" />
                  <span className="truncate">
                    [{source.id || index + 1}] {source.name}
                    {source.page ? ` p.${source.page}` : ""}
                  </span>
                </span>
              ))}
          </div>
        )}
        {actions}
      </div>
    </div>
  );
}
