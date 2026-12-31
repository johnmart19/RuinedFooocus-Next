import { useLayoutEffect, useRef, useState, type CSSProperties } from "react";
import { createPortal } from "react-dom";
import { PersonStanding, X } from "lucide-react";
import { IconButton } from "@/components/ui/IconButton";
import { useDismiss } from "@/hooks/useDismiss";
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

const TRIGGER = "[data-pose-trigger]";
const GAP = 8;

/** Above the prompt box, so that the prompt stays in sight; on a low screen over it. */
function placeAbove(button: HTMLElement, width: number): CSSProperties {
  const fit = window.innerWidth - width - GAP;
  const left = Math.max(GAP, Math.min(button.getBoundingClientRect().left, fit));
  const top = (button.closest(".rf-panel") ?? button).getBoundingClientRect().top;
  const room = top - 2 * GAP;
  return room < 240
    ? { left: GAP, top: GAP, maxHeight: window.innerHeight - 2 * GAP }
    : { left, bottom: window.innerHeight - top + GAP, maxHeight: Math.min(room, 480) };
}

/** Writes a pose and a camera view into the prompt, where they can be read and changed. */
export function PosePicker({
  workspace,
  prompt,
  onChange,
}: {
  workspace: string;
  prompt: string;
  onChange: (prompt: string) => void;
}) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [search, setSearch] = useState("");
  const panel = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const [place, setPlace] = useState<CSSProperties>({ visibility: "hidden" });
  // The prompt box grows with its text, so the place follows the prompt.
  useLayoutEffect(() => {
    if (!open) return;
    const put = () =>
      trigger.current && setPlace(placeAbove(trigger.current, panel.current?.offsetWidth ?? 0));
    put();
    window.addEventListener("resize", put);
    return () => window.removeEventListener("resize", put);
  }, [open, prompt]);
  useDismiss(open, panel, () => setOpen(false), TRIGGER);

  const pose = chosenPose(prompt);
  const view = chosenView(prompt);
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

  const card = (one: Pose, chosen: Pose | null) => {
    const active = chosen === one;
    return (
      <button
        key={one.label}
        type="button"
        aria-pressed={active}
        title={one.text}
        onClick={() => onChange(swapPose(prompt, chosen, one))}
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
    <>
      <button
        ref={trigger}
        type="button"
        data-pose-trigger
        aria-haspopup="dialog"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className="rf-btn-ghost flex min-h-8 cursor-pointer items-center gap-1.5 px-2 text-[0.8125rem]"
      >
        <PersonStanding aria-hidden className="h-3.5 w-3.5" />
        {t("Pose")}
      </button>
      {open &&
        createPortal(
          <div
            ref={panel}
            role="dialog"
            aria-label={t("Pose")}
            style={place}
            className="rf-panel fixed z-[70] flex w-[36rem] max-w-[calc(100vw-1rem)] flex-col overflow-hidden rounded-xl border border-[var(--rf-border-strong)] shadow-2xl"
          >
            <div className="space-y-2 border-b border-[var(--rf-border)] bg-[var(--rf-bg-elevated)] px-3.5 py-2.5">
              <div className="flex items-center gap-2">
                <input
                  type="search"
                  autoFocus
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder={t("Search poses...")}
                  aria-label={t("Search poses...")}
                  className="rf-input min-h-8 min-w-0 flex-1 px-2.5 text-[0.8125rem]"
                />
                <IconButton icon={X} label={t("Close")} onClick={() => setOpen(false)} />
              </div>
              <p className="rf-hint">
                {t("A click writes the pose into the prompt, another click takes it out.")}
              </p>
            </div>
            <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-3.5">
              {found.map((group) => (
                <section key={group.title} className="space-y-1.5">
                  <h3 className="text-xs font-semibold text-[var(--rf-text-muted)]">
                    {t(group.title)}
                  </h3>
                  <div className="grid grid-cols-3 gap-1.5 sm:grid-cols-5">
                    {group.poses.map((one) => card(one, group.chosen))}
                  </div>
                </section>
              ))}
              {found.length === 0 && (
                <p className="text-xs text-[var(--rf-text-dim)]">{t("No results")}</p>
              )}
            </div>
          </div>,
          document.body,
        )}
    </>
  );
}
