import { useState } from "react";
import { Search } from "lucide-react";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { ViewToggle } from "@/components/ui/ViewToggle";
import { useI18n } from "@/i18n/useI18n";
import {
  chosenPose,
  chosenView,
  posePicture,
  posesFor,
  swapPose,
  VIEWS,
  type Pose,
} from "@/lib/poses";

/** Writes a pose and a camera view into the prompt, where they can be read and changed.
 * It stands below Styles and works like it: both add ready words to the prompt. */
export function PoseSection({
  workspace,
  prompt,
  onChange,
}: {
  workspace: string;
  prompt: string;
  onChange: (prompt: string) => void;
}) {
  const { t } = useI18n();
  const [search, setSearch] = useState("");
  const [viewMode, setViewMode] = useState<"cards" | "compact">("cards");

  const pose = chosenPose(prompt);
  const view = chosenView(prompt);
  const chosen = [pose, view].filter((one) => one !== null);
  const wanted = search.trim().toLowerCase();
  const found = [
    ...posesFor(workspace).map((group) => ({ ...group, chosen: pose })),
    { title: "Camera view", poses: VIEWS, chosen: view },
  ]
    .map((group) => ({
      ...group,
      poses: group.poses.filter((one) =>
        `${t(one.label)} ${one.label} ${one.text}`.toLowerCase().includes(wanted),
      ),
    }))
    .filter((group) => group.poses.length > 0);

  const choice = (one: Pose, current: Pose | null) => {
    const active = current === one;
    const button = {
      type: "button" as const,
      "aria-pressed": active,
      title: one.text,
      onClick: () => onChange(swapPose(prompt, current, one)),
    };
    if (viewMode === "compact") {
      return (
        <button
          key={one.label}
          {...button}
          className={`min-h-7 cursor-pointer rounded-md border px-2 text-xs ${
            active
              ? "border-[var(--rf-accent)] bg-[var(--rf-accent-soft)] text-[var(--rf-accent-text)]"
              : "border-[var(--rf-border)] bg-[var(--rf-bg-input)] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)]"
          }`}
        >
          {t(one.label)}
        </button>
      );
    }
    return (
      <button
        key={one.label}
        {...button}
        className={`flex cursor-pointer flex-col overflow-hidden rounded-lg border text-left transition-colors ${
          active
            ? "border-[var(--rf-accent)] bg-[var(--rf-accent-soft)] text-[var(--rf-text)]"
            : "border-[var(--rf-border)] bg-[var(--rf-bg-input)] text-[var(--rf-text-muted)] hover:border-[var(--rf-border-strong)]"
        }`}
      >
        <img
          src={posePicture(one)}
          alt=""
          loading="lazy"
          className="aspect-[4/5] w-full bg-[var(--rf-bg-sidebar)] object-cover"
        />
        <span className="line-clamp-2 block hyphens-auto px-1.5 py-1 text-xs font-medium leading-tight [overflow-wrap:anywhere]">
          {t(one.label)}
        </span>
      </button>
    );
  };

  return (
    <CollapsibleSection
      title={t("Poses")}
      subtitle={chosen.map((one) => t(one.label)).join(", ") || t("None")}
      badgeCount={chosen.length}
      onReset={() => onChange(chosen.reduce((text, one) => swapPose(text, one, one), prompt))}
    >
      <div className="flex items-center gap-2">
        <div className="relative min-w-0 flex-1">
          <Search className="absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--rf-text-dim)]" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder={t("Search poses...")}
            aria-label={t("Search poses...")}
            className="rf-input h-8 w-full pl-8 pr-2.5 text-[0.8125rem]"
          />
        </div>
        <ViewToggle value={viewMode} onChange={setViewMode} />
      </div>
      <p className="rf-hint">
        {t("A click writes the pose into the prompt, another click takes it out.")}
      </p>
      <div
        className={`${viewMode === "cards" ? "max-h-96" : "max-h-52"} space-y-2 overflow-y-auto pr-1`}
      >
        {found.length === 0 && <p className="rf-hint">{t("No results")}</p>}
        {found.map((group) => (
          <div key={group.title}>
            <div className="rf-label mb-1.5">{t(group.title)}</div>
            <div
              className={viewMode === "cards" ? "grid grid-cols-3 gap-1.5" : "flex flex-wrap gap-1"}
            >
              {group.poses.map((one) => choice(one, group.chosen))}
            </div>
          </div>
        ))}
      </div>
    </CollapsibleSection>
  );
}
