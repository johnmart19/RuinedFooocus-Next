import { ExternalLink } from "lucide-react";
import Markdown, { defaultUrlTransform, type Components } from "react-markdown";
import rehypeRaw from "rehype-raw";
import rehypeSanitize from "rehype-sanitize";
import remarkGfm from "remark-gfm";
import { mediaUrl } from "@/api/client";
import { HandoffActions } from "@/components/media/HandoffActions";
import { pathFromMediaUrl } from "@/lib/handoff";

const IMAGE = /!\[([^\]]*)\]\(([^)\s]+)\)/g;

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

  const components: Components = {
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
              <span>Open in Editor</span>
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
        rehypePlugins={[rehypeRaw, rehypeSanitize]}
        urlTransform={defaultUrlTransform}
        components={components}
      >
        {source}
      </Markdown>
    </div>
  );
}
