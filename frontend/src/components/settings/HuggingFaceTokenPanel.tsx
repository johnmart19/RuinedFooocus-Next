import { useEffect, useState } from "react";
import { KeyRound } from "lucide-react";
import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

/** Hugging Face token: lets RF download licence-gated files from huggingface.co. */
export function HuggingFaceTokenPanel() {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [saved, setSaved] = useState<boolean | null>(null);
  const [token, setToken] = useState("");

  useEffect(() => {
    let cancelled = false;
    apiFetch<{ saved: boolean }>("/api/v1/settings/huggingface-token")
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
      const res = await apiFetch<{ saved: boolean }>("/api/v1/settings/huggingface-token", {
        method: "PUT",
        body: JSON.stringify({ key: value }),
      });
      setSaved(res.saved);
      setToken("");
      pushToast(
        "success",
        res.saved ? t("Hugging Face token saved.") : t("Hugging Face token removed."),
      );
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  return (
    <div className="rf-panel rounded-xl p-5 space-y-3" data-section="huggingface-token">
      <h2 className="text-sm font-semibold flex items-center gap-2">
        <KeyRound className="w-4 h-4" />
        {t("Hugging Face token")}
      </h2>
      <p className="text-[var(--rf-text-muted)]">
        {t(
          "Gated models such as FLUX.2 Klein 9B require a Hugging Face token after you accept the model licence on huggingface.co. It is stored on this PC and sent only to huggingface.co.",
        )}
      </p>
      <div className="text-[var(--rf-text-muted)]">
        {saved === null ? "" : saved ? t("A token is saved.") : t("No token saved.")}
      </div>
      <div className="flex gap-2">
        <input
          type="password"
          autoComplete="off"
          value={token}
          onChange={(e) => setToken(e.target.value)}
          placeholder={t("Paste your Hugging Face token")}
          className="rf-input flex-1 px-3 py-2"
        />
        <button
          disabled={!token.trim()}
          onClick={() => void save(token)}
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
