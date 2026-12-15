import { useEffect, useState } from "react";
import { KeyRound } from "lucide-react";
import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

/** Civitai API key: lets RF download files Civitai serves only to signed-in users. */
export function CivitaiKeyPanel() {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [saved, setSaved] = useState<boolean | null>(null);
  const [key, setKey] = useState("");

  useEffect(() => {
    let cancelled = false;
    apiFetch<{ saved: boolean }>("/api/v1/settings/civitai-key")
      .then((res) => {
        if (!cancelled) setSaved(res.saved);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const save = async (value: string) => {
    try {
      const res = await apiFetch<{ saved: boolean }>("/api/v1/settings/civitai-key", {
        method: "PUT",
        body: JSON.stringify({ key: value }),
      });
      setSaved(res.saved);
      setKey("");
      pushToast("success", res.saved ? t("Civitai API key saved.") : t("Civitai API key removed."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  return (
    <div className="rf-panel rounded-xl p-5 space-y-3">
      <h2 className="text-sm font-semibold flex items-center gap-2">
        <KeyRound className="w-4 h-4" />
        {t("Civitai API key")}
      </h2>
      <p className="text-[var(--rf-text-muted)]">
        {t(
          "Civitai serves many models only to signed-in users. Create a key in your Civitai account settings and paste it here. It is stored on this PC and sent only to civitai.com.",
        )}
      </p>
      <div className="text-[var(--rf-text-muted)]">
        {saved === null ? "" : saved ? t("A key is saved.") : t("No key saved.")}
      </div>
      <div className="flex gap-2">
        <input
          type="password"
          autoComplete="off"
          value={key}
          onChange={(e) => setKey(e.target.value)}
          placeholder={t("Paste your Civitai API key")}
          className="rf-input flex-1 px-3 py-2"
        />
        <button
          disabled={!key.trim()}
          onClick={() => void save(key)}
          className="rf-btn-primary px-3 py-2 cursor-pointer disabled:opacity-50"
        >
          {t("Save")}
        </button>
        {saved && (
          <button
            onClick={() => void save("")}
            className="rf-btn-secondary px-3 py-2 cursor-pointer"
          >
            {t("Remove")}
          </button>
        )}
      </div>
    </div>
  );
}
