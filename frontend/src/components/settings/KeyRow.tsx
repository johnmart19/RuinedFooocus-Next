import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import { apiFetch } from "@/api/client";
import { SettingRow } from "@/components/settings/SettingRow";
import { Badge } from "@/components/ui/Badge";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

/** A secret for a download site: saved or not, a field for a new one, and Remove. The
 * saved key itself never comes back from the server. */
export function KeyRow({
  path,
  field,
  label,
  hint,
  placeholder,
  savedText,
  removedText,
}: {
  path: string;
  field: string;
  label: string;
  hint: ReactNode;
  placeholder: string;
  savedText: string;
  removedText: string;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [saved, setSaved] = useState<boolean | null>(null);
  const [key, setKey] = useState("");

  useEffect(() => {
    let cancelled = false;
    apiFetch<{ saved: boolean }>(path)
      .then((res) => {
        if (!cancelled) setSaved(res.saved);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [path]);

  const save = async (value: string) => {
    try {
      const res = await apiFetch<{ saved: boolean }>(path, {
        method: "PUT",
        body: JSON.stringify({ key: value }),
      });
      setSaved(res.saved);
      setKey("");
      pushToast("success", res.saved ? savedText : removedText);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  return (
    <SettingRow
      wide
      label={label}
      hint={hint}
      field={field}
      aside={
        saved === null ? null : saved ? (
          <Badge tone="success">{t("Saved")}</Badge>
        ) : (
          <Badge>{t("Not set")}</Badge>
        )
      }
    >
      <form
        className="flex max-w-xl gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          if (key.trim()) void save(key);
        }}
      >
        <input
          type="password"
          autoComplete="off"
          aria-label={label}
          value={key}
          onChange={(event) => setKey(event.target.value)}
          placeholder={placeholder}
          className="rf-input h-8 min-w-0 flex-1 px-2.5 text-[0.8125rem]"
        />
        <button
          type="submit"
          disabled={!key.trim()}
          className="rf-btn-secondary h-8 cursor-pointer px-3 text-[0.8125rem]"
        >
          {t("Save")}
        </button>
        {saved && (
          <button
            type="button"
            onClick={() => void save("")}
            className="rf-btn-ghost h-8 cursor-pointer px-3 text-[0.8125rem]"
          >
            {t("Remove")}
          </button>
        )}
      </form>
    </SettingRow>
  );
}
