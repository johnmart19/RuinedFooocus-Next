import { FilterChips } from "@/components/models/FilterChips";
import type { PopularPayload } from "@/components/models/PopularModels";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { familyLabel } from "@/lib/familyLabel";

/** Civitai categories by the type names civitai.com uses. */
const TYPE_LABELS: Record<string, string> = {
  "Image models": "Checkpoint",
  LoRAs: "LoRA",
  Embeddings: "Embedding",
  VAE: "VAE",
  ControlNet: "ControlNet",
  Upscalers: "Upscaler",
};

/** What to list from Civitai: the type (LoRA includes LyCORIS and DoRA), the model it
 * is made for, the order, and two switches. */
export function CivitaiFilters({
  payload,
  category,
  base,
  sort,
  period,
  mature,
  paid,
  searching,
  onCategory,
  onBase,
  onSort,
  onPeriod,
  onMature,
  onPaid,
}: {
  payload: PopularPayload;
  category: string;
  base: string;
  sort: string;
  period: string;
  mature: boolean;
  paid: boolean;
  /** Words are searched for: over all time, whatever the period says. */
  searching: boolean;
  onCategory: (value: string) => void;
  onBase: (value: string) => void;
  onSort: (value: string) => void;
  onPeriod: (value: string) => void;
  onMature: (value: boolean) => void;
  onPaid: (value: boolean) => void;
}) {
  const { t } = useI18n();
  // A family asked for by a link (Settings > Model Library) is listed even when no
  // model of it is installed yet.
  const listed = payload.made_for ?? [];
  const bases = base && !listed.includes(base) ? [...listed, base] : listed;
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
      <FilterChips
        label={t("Type")}
        value={category}
        onChange={onCategory}
        chips={(payload.categories[payload.source] || []).map((value) => ({
          value,
          label: t(TYPE_LABELS[value] || value),
        }))}
      />
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <RfSelect
          size="sm"
          ariaLabel={t("Made for")}
          value={base}
          onChange={onBase}
          options={[
            { value: "", label: t("For any model") },
            ...bases.map((family) => ({
              value: family,
              label: t("For {model}", { model: familyLabel(family) }),
            })),
          ]}
          className="min-w-[8.5rem]"
        />
        <RfSelect
          size="sm"
          ariaLabel={t("Sort by")}
          value={sort}
          onChange={onSort}
          options={payload.sorts[payload.source] || []}
          className="min-w-[7.5rem]"
        />
        <RfSelect
          size="sm"
          ariaLabel={t("Period")}
          value={searching ? "All time" : period}
          disabled={searching}
          onChange={onPeriod}
          options={payload.periods || []}
          className="min-w-[6.875rem]"
        />
        <label
          className="flex min-h-8 cursor-pointer items-center gap-1.5 px-1 select-none"
          title={t("Lists mature models and shows mature previews without blur.")}
        >
          <input type="checkbox" checked={mature} onChange={(e) => onMature(e.target.checked)} />
          <span>{t("Mature")}</span>
        </label>
        <label
          className="flex min-h-8 cursor-pointer items-center gap-1.5 px-1 select-none"
          title={t("Models Civitai sells or keeps in early access")}
        >
          <input type="checkbox" checked={paid} onChange={(e) => onPaid(e.target.checked)} />
          <span>{t("Paid")}</span>
        </label>
      </div>
    </div>
  );
}
