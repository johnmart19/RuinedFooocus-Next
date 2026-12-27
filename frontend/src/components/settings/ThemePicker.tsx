import { useMemo, useRef } from "react";
import type { CSSProperties } from "react";
import { Check, Pipette } from "lucide-react";
import { SettingGroup, SettingRow, SettingToggle } from "@/components/settings/SettingRow";
import { useI18n } from "@/i18n/useI18n";
import {
  ACCENTS,
  chooseTheme,
  CORNERS,
  DEFAULT_LOOK,
  GLOWS,
  shownTheme,
  SPACINGS,
  THEMES,
  themeTokens,
  type Look,
  type ThemeId,
} from "@/lib/themes";
import { useAppStore } from "@/stores/useAppStore";

const RADIUS = { sharp: "1px", soft: "4px", round: "8px" } as const;

/** A small picture of the app in one theme, with the user's accent, glow and corners. */
function ThemeSample({ id, look }: { id: ThemeId; look: Look }) {
  const style = useMemo(() => {
    const { colors } = themeTokens(id, look);
    return {
      ...Object.fromEntries(Object.entries(colors).map(([name, value]) => [`--rf-${name}`, value])),
      backgroundImage:
        "radial-gradient(120% 110% at 95% -10%, var(--rf-glow-one), transparent 75%), radial-gradient(100% 110% at 0% 110%, var(--rf-glow-two), transparent 72%)",
      "--r": RADIUS[look.corners],
    } as CSSProperties;
  }, [id, look]);
  const panel =
    "rounded-[var(--r)] border border-[var(--rf-border)] bg-[color-mix(in_srgb,var(--rf-bg-panel)_var(--rf-through),transparent)]";
  const line = "h-1 rounded-full";
  return (
    <span
      aria-hidden
      style={style}
      className="flex h-24 w-full overflow-hidden rounded-lg bg-[var(--rf-bg)]"
    >
      <span className="flex w-[24%] flex-col gap-1.5 border-r border-[var(--rf-border)] bg-[color-mix(in_srgb,var(--rf-bg-sidebar)_var(--rf-through),transparent)] p-2">
        <span className="mb-0.5 size-2.5 rounded-[var(--r)] bg-[var(--rf-accent-fill)]" />
        <span className={`${line} w-full bg-[var(--rf-accent-text)]`} />
        <span className={`${line} w-3/4 bg-[var(--rf-text-dim)]`} />
        <span className={`${line} w-3/4 bg-[var(--rf-text-dim)]`} />
      </span>
      <span className="grid flex-1 grid-cols-[3fr_2fr] gap-1.5 p-2">
        <span className={`${panel} flex flex-col justify-between p-1.5`}>
          <span className="flex flex-col gap-1.5">
            <span className={`${line} w-2/3 bg-[var(--rf-text)]`} />
            <span className={`${line} w-full bg-[var(--rf-text-muted)]`} />
            <span className={`${line} w-4/5 bg-[var(--rf-text-muted)]`} />
          </span>
          <span className="h-3.5 w-1/2 self-end rounded-[var(--r)] bg-linear-to-r from-[var(--rf-accent-fill)] to-[var(--rf-accent-fill-end)]" />
        </span>
        <span className={`${panel} flex flex-col gap-1.5 p-1.5`}>
          <span className="h-2.5 rounded-[var(--r)] border border-[var(--rf-border-strong)] bg-[var(--rf-bg-input)]" />
          <span className="h-2.5 rounded-[var(--r)] bg-[var(--rf-bg-selected)]" />
          <span className={`${line} mt-0.5 w-2/3 bg-[var(--rf-accent)]`} />
        </span>
      </span>
    </span>
  );
}

/** Arrow keys move inside a group of choices, as in any set of radio buttons. */
function moveWithArrows(event: React.KeyboardEvent<HTMLElement>) {
  const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
  if (!step) return;
  const group = event.currentTarget.closest('[role="radiogroup"]');
  const all = [...(group?.querySelectorAll<HTMLElement>('[role="radio"]') ?? [])];
  const next = all[(all.indexOf(event.currentTarget) + step + all.length) % all.length];
  event.preventDefault();
  next?.focus();
  next?.click();
}

function ThemeGroup({ scheme, title }: { scheme: "dark" | "light"; title: string }) {
  const { t } = useI18n();
  const look = useAppStore((s) => s.look);
  const setLook = useAppStore((s) => s.setLook);
  const themes = THEMES.filter((item) => item.scheme === scheme);
  const current = look.auto ? look[scheme] : look.theme;
  const known = themes.some((item) => item.id === current);
  return (
    <div className="pb-4">
      <h4 className="rf-label pb-2">{title}</h4>
      <div
        role="radiogroup"
        aria-label={title}
        className="grid grid-cols-2 gap-3 md:grid-cols-3 2xl:grid-cols-5"
      >
        {themes.map((item, index) => {
          const selected = item.id === current;
          return (
            <button
              key={item.id}
              type="button"
              role="radio"
              aria-checked={selected}
              tabIndex={selected || (!known && index === 0) ? 0 : -1}
              onClick={() => setLook(chooseTheme(look, item.id))}
              onKeyDown={moveWithArrows}
              className={`cursor-pointer space-y-2 rounded-xl border p-1.5 text-left transition-colors ${
                selected
                  ? "border-[var(--rf-accent)] bg-[var(--rf-accent-soft)]"
                  : "border-[var(--rf-border)] hover:border-[var(--rf-text-dim)]"
              }`}
            >
              <ThemeSample id={item.id} look={look} />
              <span className="flex min-h-5 items-center justify-between gap-2 px-1.5 text-[0.8125rem] font-medium">
                {t(item.name)}
                {selected && <Check className="h-4 w-4 text-[var(--rf-accent-text)]" />}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

const SWATCH =
  "grid size-7 cursor-pointer place-items-center rounded-full border border-[var(--rf-border-strong)] transition-transform hover:scale-110";
const CHOSEN = "outline-2 outline-offset-2 outline-[var(--rf-accent)]";

function AccentRow() {
  const { t } = useI18n();
  const look = useAppStore((s) => s.look);
  const setLook = useAppStore((s) => s.setLook);
  const pending = useRef(0);
  const own = look.accent !== "" && !(ACCENTS as readonly string[]).includes(look.accent);
  const systemDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  const shown = shownTheme(look, systemDark);
  const theme = THEMES.find((item) => item.id === shown) ?? THEMES[0];
  const choices = [
    { value: "", color: theme.accent, label: t("The theme's own color") },
    ...ACCENTS.map((color) => ({ value: color as string, color: color as string, label: color })),
  ];
  return (
    <SettingRow
      label={t("Accent color")}
      hint={t("For buttons, sliders and what is selected. Kept readable in every theme.")}
      field="accent"
      wide
    >
      <div className="flex flex-wrap items-center gap-2.5 pl-1">
        <div
          role="radiogroup"
          aria-label={t("Accent color")}
          className="flex flex-wrap items-center gap-2.5"
        >
          {choices.map(({ value, color, label }) => (
            <button
              key={value || "theme"}
              type="button"
              role="radio"
              aria-checked={look.accent === value}
              aria-label={label}
              title={label}
              tabIndex={look.accent === value || (own && value === "") ? 0 : -1}
              onClick={() => setLook({ accent: value })}
              onKeyDown={moveWithArrows}
              style={{ backgroundColor: color }}
              className={`${SWATCH} ${look.accent === value ? CHOSEN : ""} ${value ? "" : "mr-1.5 rounded-lg"}`}
            />
          ))}
        </div>
        <label
          title={t("Your own color")}
          style={own ? { backgroundColor: look.accent } : undefined}
          className={`${SWATCH} relative ${own ? CHOSEN : "text-[var(--rf-text-muted)]"}`}
        >
          {!own && <Pipette className="h-3.5 w-3.5" />}
          <input
            type="color"
            aria-label={t("Your own color")}
            value={look.accent || theme.accent}
            onChange={(event) => {
              // The picker reports every pixel it is dragged over.
              const accent = event.target.value;
              cancelAnimationFrame(pending.current);
              pending.current = requestAnimationFrame(() => setLook({ accent }));
            }}
            className="absolute inset-0 h-full w-full min-w-0 cursor-pointer opacity-0"
          />
        </label>
      </div>
    </SettingRow>
  );
}

function ChoiceRow<K extends "glow" | "corners" | "spacing">({
  name,
  label,
  hint,
  options,
}: {
  name: K;
  label: string;
  hint?: string;
  options: readonly { value: Look[K]; label: string }[];
}) {
  const look = useAppStore((s) => s.look);
  const setLook = useAppStore((s) => s.setLook);
  return (
    <SettingRow label={label} hint={hint} field={name}>
      <div role="radiogroup" aria-label={label} className="rf-segmented rf-segmented-fill">
        {options.map((option) => (
          <button
            key={option.value}
            type="button"
            role="radio"
            aria-checked={look[name] === option.value}
            data-active={look[name] === option.value}
            tabIndex={look[name] === option.value ? 0 : -1}
            onClick={() => setLook({ [name]: option.value })}
            onKeyDown={moveWithArrows}
            className="rf-segmented-btn"
          >
            {option.label}
          </button>
        ))}
      </div>
    </SettingRow>
  );
}

/** Settings > Appearance: the themes, then how they are drawn. */
export function ThemePicker() {
  const { t } = useI18n();
  const look = useAppStore((s) => s.look);
  const setLook = useAppStore((s) => s.setLook);
  const styled = (["accent", "glow", "corners", "spacing"] as const).some(
    (name) => look[name] !== DEFAULT_LOOK[name],
  );
  const named = <T extends string>(values: readonly T[], names: string[]) =>
    values.map((value, index) => ({ value, label: names[index] }));
  return (
    <>
      <SettingGroup title={t("Theme")}>
        <div data-rf-field="theme" className="pt-2">
          <ThemeGroup scheme="dark" title={t("Dark")} />
          <ThemeGroup scheme="light" title={t("Light")} />
        </div>
        <SettingToggle
          label={t("Follow the system's light and dark mode")}
          hint={t("Choose one dark and one light theme above; the app switches between them.")}
          field="theme_auto"
          checked={look.auto}
          onChange={(auto) => setLook({ auto })}
        />
      </SettingGroup>
      <SettingGroup
        title={t("Style")}
        action={
          styled ? (
            <button
              type="button"
              onClick={() => {
                const { accent, glow, corners, spacing } = DEFAULT_LOOK;
                setLook({ accent, glow, corners, spacing });
              }}
              className="rf-btn-ghost min-h-7 cursor-pointer px-2 text-xs"
            >
              {t("Reset to default")}
            </button>
          ) : undefined
        }
      >
        <AccentRow />
        <ChoiceRow
          name="glow"
          label={t("Background glow")}
          options={named(GLOWS, [t("Off"), t("Soft"), t("Strong")])}
        />
        <ChoiceRow
          name="corners"
          label={t("Corners")}
          options={named(CORNERS, [t("Not rounded"), t("Slightly round"), t("Round")])}
        />
        <ChoiceRow
          name="spacing"
          label={t("Spacing")}
          hint={t("Compact shows more at once.")}
          options={named(SPACINGS, [t("Compact"), t("Normal"), t("Roomy")])}
        />
      </SettingGroup>
    </>
  );
}
