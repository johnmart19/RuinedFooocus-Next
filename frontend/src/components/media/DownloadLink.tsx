import type { ReactNode } from "react";
import { isTauri, mediaUrl } from "@/api/client";
import { useResultActions } from "@/hooks/useResultActions";
import { pathFromMediaUrl } from "@/lib/handoff";

/** A file to keep: a download in a browser, "Save as" in the desktop app, whose window
 * would leave the app and show the file instead. */
export function DownloadLink({
  url,
  filename,
  path,
  className,
  label,
  children,
}: {
  url: string;
  filename: string;
  path?: string;
  className?: string;
  /** For a link that shows only an icon. */
  label?: string;
  children: ReactNode;
}) {
  const actions = useResultActions();
  return (
    <a
      href={url.startsWith("blob:") ? url : mediaUrl(url)}
      download={filename}
      aria-label={label}
      title={label}
      className={className}
      onClick={(event) => {
        if (!isTauri()) return;
        event.preventDefault();
        void actions.save({ url, filename, path: path || pathFromMediaUrl(url) || "" });
      }}
    >
      {children}
    </a>
  );
}
