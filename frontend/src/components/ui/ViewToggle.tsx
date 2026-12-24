import { LayoutGrid, List } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";

export type ListView = "cards" | "compact";

const VIEWS = [
  { id: "cards", label: "Cards", icon: LayoutGrid },
  { id: "compact", label: "Compact", icon: List },
] as const;

/** Cards with pictures, or a short list. */
export function ViewToggle({
  value,
  onChange,
}: {
  value: ListView;
  onChange: (view: ListView) => void;
}) {
  const { t } = useI18n();
  return (
    <div role="group" aria-label={t("View")} className="flex shrink-0">
      {VIEWS.map(({ id, label, icon: Icon }) => (
        <button
          key={id}
          type="button"
          onClick={() => onChange(id)}
          aria-pressed={value === id}
          aria-label={t(label)}
          title={t(label)}
          className="rf-btn-ghost grid h-8 w-8 cursor-pointer place-items-center"
        >
          <Icon className="h-4 w-4" />
        </button>
      ))}
    </div>
  );
}
