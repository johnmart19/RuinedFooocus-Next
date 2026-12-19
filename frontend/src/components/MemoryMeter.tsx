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
  idle_seconds: number | null;
  unload_idle_minutes: number;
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
    const load = () => {
      if (document.hidden) return;
      apiFetch<Resources>("/api/v1/system/resources")
        .then((value) => alive && setData(value))
        .catch(() => {});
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
  if (data && data.unload_idle_minutes > 0) {
    lines.push(t("Idle models are freed after {n} minutes.", { n: data.unload_idle_minutes }));
  }

  return (
    <div
      className="hidden md:block px-1.5"
      title={lines.join("\n")}
      aria-label={lines.join(". ")}
      data-section="memory-meter"
    >
      <div className="hidden nav-wide:flex justify-between text-[0.625rem] text-[var(--rf-text-dim)] mb-0.5">
        <span>{label}</span>
        <span className="font-mono">
          {gb(rf + others)}/{gb(vram.total)} GB
        </span>
      </div>
      <div className="flex h-1.5 w-full rounded-full overflow-hidden bg-[var(--rf-bg-input)]">
        <div className="h-full bg-[var(--rf-accent)]" style={{ width: `${rfShare}%` }} />
        <div className="h-full bg-[var(--rf-text-dim)]" style={{ width: `${otherShare}%` }} />
      </div>
    </div>
  );
}
