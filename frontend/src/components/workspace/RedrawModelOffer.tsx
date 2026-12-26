import { useEffect, useState } from "react";
import { apiFetch } from "@/api/client";
import { StarterOffer } from "@/components/workspace/StarterOffer";
import { useI18n } from "@/i18n/useI18n";
import type { Starters } from "@/lib/purposes";

/** The 3D page without a model that redraws pictures: what is missed, and one to download. */
export function RedrawModelOffer() {
  const { t } = useI18n();
  const [starters, setStarters] = useState<Starters | null>(null);
  useEffect(() => {
    const request = new AbortController();
    apiFetch<Starters>("/api/v1/models/starters", { signal: request.signal })
      .then(setStarters)
      .catch(() => {}); // Only an offer: the 3D model works without it.
    return () => request.abort();
  }, []);
  if (!starters?.items.quick) return null;
  return (
    <div className="space-y-1.5">
      <p className="rf-hint">
        {t("Without a model that edits pictures, a drawing is used as it is, with its lines.")}
      </p>
      <StarterOffer purpose="quick" starters={starters} />
    </div>
  );
}
