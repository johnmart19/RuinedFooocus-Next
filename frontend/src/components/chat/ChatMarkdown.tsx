import { Check, Copy, ExternalLink } from "lucide-react";
import { createContext, isValidElement, useContext, useRef, useState, type ReactNode } from "react";
import Markdown, { defaultUrlTransform, type Components } from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import rehypeRaw from "rehype-raw";
import rehypeSanitize from "rehype-sanitize";
import remarkGfm from "remark-gfm";
import { mediaUrl } from "@/api/client";
import { HandoffActions } from "@/components/media/HandoffActions";
import { useI18n } from "@/i18n/useI18n";
import { writeClipboard } from "@/lib/clipboard";
import { pathFromMediaUrl } from "@/lib/handoff";
import { useAppStore } from "@/stores/useAppStore";

const IMAGE = /!\[([^\]]*)\]\(([^)\s]+)\)/g;

/** A fenced code block: its language and a Copy button above the highlighted code. */
function CodeBlock({ children }: { children?: ReactNode }) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const ref = useRef<HTMLPreElement>(null);
  const [copied, setCopied] = useState(false);
  const code = Array.isArray(children) ? children[0] : children;
  const className = isValidElement<{ className?: string }>(code) ? code.props.className : "";
  const language = /language-([\w+#.-]+)/.exec(className || "")?.[1];
  const copy = () => {
    const text = ref.current?.innerText ?? "";
    writeClipboard(text).then(
      () => {
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1500);
      },
      () => pushToast("error", t("Could not copy to the clipboard.")),
    );
  };
  return (
    <div className="rf-code-block">
      <div className="rf-code-head">
        <span>{language || "text"}</span>
        <button type="button" onClick={copy} aria-label={t("Copy code")} title={t("Copy code")}>
          {copied ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
          <span>{copied ? t("Copied") : t("Copy")}</span>
        </button>
      </div>
      <pre ref={ref}>{children}</pre>
    </div>
  );
}

/** What an image in one reply needs: its original paths and the Editor handoff. */
const ReplyImages = createContext<{
  originals: Map<string, string>;
  onOpenEditor: (pathOrUrl: string) => void;
}>({ originals: new Map(), onOpenEditor: () => {} });

function ChatImage({ src, alt }: { src?: unknown; alt?: string }) {
  const { t } = useI18n();
  const { originals, onOpenEditor } = useContext(ReplyImages);
  const url = typeof src === "string" ? src : "";
  const path = pathFromMediaUrl(originals.get(url) || url);
  return (
    <span className="my-2 block space-y-1">
      <img
        src={url}
        alt={alt || t("Image")}
        className="max-w-sm max-h-72 rounded-lg border border-[var(--rf-border)] object-contain"
      />
      <span className="flex flex-wrap items-center gap-1.5">
        <button
          type="button"
          onClick={() => onOpenEditor(originals.get(url) || url)}
          className="rf-btn-secondary px-2 py-0.5 text-[0.6875rem] inline-flex items-center gap-1 cursor-pointer"
        >
          <ExternalLink className="w-3 h-3" />
          <span>{t("Open in Editor")}</span>
        </button>
        {path && (
          <HandoffActions
            file={{ path, url }}
            kind="image"
            buttonClassName="rf-btn-secondary px-2 py-0.5 text-[0.6875rem] inline-flex items-center gap-1 cursor-pointer"
            iconClassName="w-3 h-3"
          />
        )}
      </span>
    </span>
  );
}

// Defined once: renderers made during render would remount every code block and
// image on each streamed token (resetting "Copied" and reloading pictures).
const COMPONENTS: Components = {
  pre: ({ children }) => <CodeBlock>{children}</CodeBlock>,
  a: ({ href, children }) => (
    <a href={href} target="_blank" rel="noreferrer noopener">
      {children}
    </a>
  ),
  img: ({ src, alt }) => <ChatImage src={src} alt={alt} />,
};
const REMARK = [remarkGfm];
// Highlighting runs on the sanitised tree: it only adds spans to code text.
const REHYPE = [rehypeRaw, rehypeSanitize, [rehypeHighlight, { detect: false }]] as NonNullable<
  Parameters<typeof Markdown>[0]["rehypePlugins"]
>;

/**
 * A chat reply as Markdown: GitHub tables, lists, code and the inline HTML models
 * emit (`<br>` in table cells). Raw HTML is sanitised, so a reply cannot run script
 * or load arbitrary URLs. Images point at RF's media route and keep "Open in Editor".
 */
export function ChatMarkdown({
  text,
  onOpenEditor,
}: {
  text: string;
  onOpenEditor: (pathOrUrl: string) => void;
}) {
  // Local paths are not URLs the sanitiser allows; map them to RF's media route first.
  const originals = new Map<string, string>();
  const source = text.replace(IMAGE, (_, alt: string, src: string) => {
    const resolved = mediaUrl(src);
    originals.set(resolved, src);
    return `![${alt}](${resolved})`;
  });

  return (
    <div className="rf-markdown">
      <ReplyImages.Provider value={{ originals, onOpenEditor }}>
        <Markdown
          remarkPlugins={REMARK}
          rehypePlugins={REHYPE}
          urlTransform={defaultUrlTransform}
          components={COMPONENTS}
        >
          {source}
        </Markdown>
      </ReplyImages.Provider>
    </div>
  );
}
