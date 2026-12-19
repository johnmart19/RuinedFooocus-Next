import { Check, Copy, ExternalLink } from "lucide-react";
import { isValidElement, useRef, useState, type ReactNode } from "react";
import Markdown, { defaultUrlTransform, type Components } from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import rehypeRaw from "rehype-raw";
import rehypeSanitize from "rehype-sanitize";
import remarkGfm from "remark-gfm";
import { mediaUrl } from "@/api/client";
import { HandoffActions } from "@/components/media/HandoffActions";
import { useI18n } from "@/i18n/useI18n";
import { pathFromMediaUrl } from "@/lib/handoff";

const IMAGE = /!\[([^\]]*)\]\(([^)\s]+)\)/g;

/** A fenced code block: its language and a Copy button above the highlighted code. */
function CodeBlock({ children }: { children?: ReactNode }) {
  const { t } = useI18n();
  const ref = useRef<HTMLPreElement>(null);
  const [copied, setCopied] = useState(false);
  const code = Array.isArray(children) ? children[0] : children;
  const className = isValidElement<{ className?: string }>(code) ? code.props.className : "";
  const language = /language-([\w+#.-]+)/.exec(className || "")?.[1];
  const copy = () => {
    const text = ref.current?.innerText ?? "";
    void navigator.clipboard?.writeText(text).then(() => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    });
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
  const { t } = useI18n();
  // Local paths are not URLs the sanitiser allows; map them to RF's media route first.
  const originals = new Map<string, string>();
  const source = text.replace(IMAGE, (_, alt: string, src: string) => {
    const resolved = mediaUrl(src);
    originals.set(resolved, src);
    return `![${alt}](${resolved})`;
  });

  const components: Components = {
    pre: ({ children }) => <CodeBlock>{children}</CodeBlock>,
    a: ({ href, children }) => (
      <a href={href} target="_blank" rel="noreferrer noopener">
        {children}
      </a>
    ),
    img: ({ src, alt }) => {
      const url = typeof src === "string" ? src : "";
      const path = pathFromMediaUrl(originals.get(url) || url);
      return (
        <span className="my-2 block space-y-1">
          <img
            src={url}
            alt={alt || "Image"}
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
    },
  };

  return (
    <div className="rf-markdown">
      <Markdown
        remarkPlugins={[remarkGfm]}
        // Highlighting runs on the sanitised tree: it only adds spans to code text.
        rehypePlugins={[rehypeRaw, rehypeSanitize, [rehypeHighlight, { detect: false }]]}
        urlTransform={defaultUrlTransform}
        components={components}
      >
        {source}
      </Markdown>
    </div>
  );
}
