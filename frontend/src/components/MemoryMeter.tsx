import { useEffect, useState } from "react";
import { apiFetch } from "@/api/client";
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

/** GPU memory: RF's share (by runtime) and other programs', polled while visible. */
export function MemoryMeter() {
  const { t } = useI18n();
  const [data, setData] = useState<Resources | null>(null);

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
    <div
      className="hidden md:block px-1.5"
      title={lines.join("\n")}
      role="img"
      aria-label={lines.join(". ")}
      data-section="memory-meter"
    >
      <div className="hidden nav-wide:flex justify-between text-xs text-[var(--rf-text-dim)] mb-0.5">
        <span>{label}</span>
        <span className="font-mono">
          {gb(rf + others)}/{gb(vram.total)} GB
        </span>
      </div>
      <div className="flex h-1.5 w-full rounded-full overflow-hidden bg-[var(--rf-bg-input)]">
        <div className="h-full bg-[var(--rf-accent)]" style={{ width: `${rfShare}%` }} />
        <div className="h-full bg-[var(--rf-text-dim)]" style={{ width: `${otherShare}%` }} />
      </div>
      {game && (
        <div className="hidden nav-wide:block mt-1 truncate text-xs text-[var(--rf-text-dim)]">
          {t("Slower: {name} is running", { name: game })}
        </div>
      )}
    </div>
  );
}
