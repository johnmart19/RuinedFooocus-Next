import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { apiFetch } from "@/api/client";
import { useDismiss } from "@/hooks/useDismiss";
import { usePopoverPlace } from "@/hooks/usePopoverPlace";
import { useI18n } from "@/i18n/useI18n";

interface Usage {
  total: number | null;
  rf: number | null;
  rf_by_role?: Record<string, number>;
  others?: number | null;
  free?: number | null;
  available?: number;
  /** An integrated GPU: the total is the system memory Windows shares with it. */
  shared?: boolean;
}

interface Resources {
  ram: Usage | null;
  vram: Usage | null;
  busy: boolean;
  unload_idle_minutes: number;
  /** A game RF gives way to, and RF's part of the card's time beside it (1: all). */
  game?: string | null;
  game_share?: number;
}

const GB = 1024 ** 3;
const gb = (bytes: number | null | undefined) =>
  bytes == null ? "?" : (bytes / GB).toFixed(bytes >= 10 * GB ? 0 : 1);

const ROLES: Record<string, string> = {
  app: "Image, video, 3D (ComfyUI)",
  chat: "Chat (llama.cpp)",
  audio: "Audio (audio.cpp)",
  helper: "Helpers",
};

/** GPU memory: RF's share (by runtime) and other programs', polled while visible.
 * A click shows what holds it. */
export function MemoryMeter() {
  const { t } = useI18n();
  const [data, setData] = useState<Resources | null>(null);
  const [open, setOpen] = useState(false);
  const panel = useRef<HTMLDivElement>(null);
  const place = usePopoverPlace(open, panel, "[data-memory-trigger]");
  useDismiss(open, panel, () => setOpen(false), "[data-memory-trigger]");

  useEffect(() => {
    let alive = true;
    let asking = false;
    const load = () => {
      // While the backend restarts a request waits for it: more would all go out at once.
      if (document.hidden || asking) return;
      asking = true;
      apiFetch<Resources>("/api/v1/system/resources")
        .then((value) => alive && setData(value))
        .catch(() => {})
        .finally(() => {
          asking = false;
        });
    };
    load();
    const timer = window.setInterval(load, 5000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, []);

  const vram = data?.vram;
  if (!vram || !vram.total) return null;
  const rf = vram.rf ?? 0;
  const others = vram.others ?? 0;
  const rfShare = Math.min(100, (rf / vram.total) * 100);
  const otherShare = Math.min(100 - rfShare, (others / vram.total) * 100);
  const label = vram.shared ? t("Shared GPU memory") : t("GPU memory");
  const lines = [
    `${label}: ${gb(rf + others)} / ${gb(vram.total)} GB`,
    ...Object.entries(vram.rf_by_role ?? {})
      .filter(([, bytes]) => bytes > 64 * 1024 ** 2)
      .map(([role, bytes]) => `  ${t(ROLES[role] ?? role)}: ${gb(bytes)} GB`),
    `  ${t("Other programs")}: ${gb(others)} GB`,
  ];
  if (data?.ram?.total) {
    lines.push(
      `${t("RAM")}: RF ${gb(data.ram.rf)} GB · ${t("free")} ${gb(data.ram.available)} / ${gb(data.ram.total)} GB`,
    );
  }
  // Beside a game they go sooner (GAME_IDLE_SECONDS in resource_monitor.py).
  if (data && !data.game && data.unload_idle_minutes > 0) {
    lines.push(t("Idle models are freed after {n} minutes.", { n: data.unload_idle_minutes }));
  }

  const game = (data?.game_share ?? 1) < 1 ? data?.game?.replace(/\.exe$/i, "") : null;
  if (game) {
    lines.push(
      t(
        "{name} is running. RF pauses often to leave it the graphics card, so results take longer.",
        {
          name: game,
        },
      ),
    );
  }

  return (
    <>
      <button
        type="button"
        data-memory-trigger
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        aria-haspopup="dialog"
        className="hidden md:block w-full cursor-pointer rounded-md px-1.5 py-2 text-left hover:bg-[var(--rf-bg-hover)]"
        title={open ? undefined : lines.join("\n")}
        aria-label={lines[0]}
        data-section="memory-meter"
      >
        <span className="hidden nav-wide:flex justify-between text-xs text-[var(--rf-text-dim)] mb-0.5">
          <span>{label}</span>
          <span className="font-mono">
            {gb(rf + others)}/{gb(vram.total)} GB
          </span>
        </span>
        <span className="flex h-1.5 w-full rounded-full overflow-hidden bg-[var(--rf-bg-input)]">
          <span className="h-full bg-[var(--rf-accent)]" style={{ width: `${rfShare}%` }} />
          <span className="h-full bg-[var(--rf-text-dim)]" style={{ width: `${otherShare}%` }} />
        </span>
        {game && (
          <span className="hidden nav-wide:block mt-1 truncate text-xs text-[var(--rf-text-dim)]">
            {t("Slower: {name} is running", { name: game })}
          </span>
        )}
      </button>
      {open &&
        createPortal(
          <div
            ref={panel}
            role="dialog"
            aria-label={label}
            style={place}
            className="fixed z-[70] w-80 max-w-[calc(100vw-1rem)] space-y-1 whitespace-pre-wrap rf-panel rounded-xl border border-[var(--rf-border-strong)] p-3.5 text-xs shadow-2xl"
          >
            {lines.map((line, index) => (
              <p key={line} className={index ? "text-[var(--rf-text-muted)]" : "font-semibold"}>
                {line}
              </p>
            ))}
          </div>,
          document.body,
        )}
    </>
  );
}
