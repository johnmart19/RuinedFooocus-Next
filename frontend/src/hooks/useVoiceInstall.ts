import { useEffect, useEffectEvent, useState } from "react";
import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";
import type { VoiceModel, VoiceStatus } from "@/lib/voicePrefs";

/** Downloads a speech model picked in the voice settings, and says when it is ready, also
 * after the settings were closed. */
export function useVoiceInstall(refresh: () => Promise<VoiceStatus | null>) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [downloading, setDownloading] = useState<{
    id: string;
    name: string;
    download?: string;
  } | null>(null);
  // Downloads tells the reason itself; the settings only stop saying "Downloading".
  const ended = useAppStore((s) => {
    const status = s.downloads[downloading?.download ?? ""]?.status;
    return status === "failed" || status === "cancelled";
  });

  const check = useEffectEvent(async () => {
    const fresh = await refresh();
    const models = fresh ? [...fresh.models.asr, ...fresh.models.tts] : [];
    if (!downloading || !models.some((m) => m.id === downloading.id && m.installed)) return;
    setDownloading(null);
    pushToast("success", t("{name} is ready.", { name: downloading.name }));
  });
  useEffect(() => {
    if (!downloading || ended) return;
    const timer = window.setInterval(() => void check(), 4000);
    return () => window.clearInterval(timer);
  }, [downloading, ended]);

  /** Whether the download started. */
  const install = async (model: VoiceModel, name: string) => {
    let started: { download_id?: string };
    try {
      started = await apiFetch(
        `/api/v1/audio-cpp/packages/${encodeURIComponent(model.id)}/install`,
        {
          method: "POST",
        },
      );
    } catch (error) {
      pushToast("error", error instanceof Error ? error.message : t("Failed"));
      return false;
    }
    setDownloading({ id: model.id, name, download: started.download_id });
    pushToast("info", t("Downloading {name}. Follow it under Downloads.", { name }));
    return true;
  };
  return { downloading: ended ? "" : (downloading?.name ?? ""), install };
}
