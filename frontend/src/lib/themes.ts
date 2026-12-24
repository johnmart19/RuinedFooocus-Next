import { contrast, over, readable, toHex, toLch, type Lch } from "./color.ts";

/** One theme is a few choices; every other color follows from them (`themeTokens`). */
type Theme = {
  id: string;
  name: string;
  scheme: "dark" | "light";
  /** Tint of the surfaces: hue, strength, and how light the page is. */
  hue: number;
  tint: number;
  base: number;
  accent: string;
  /** Second color of the background glow. */
  glow: string;
};

export const THEMES = [
  {
    id: "dark",
    name: "Ember",
    scheme: "dark",
    hue: 45,
    tint: 0.0035,
    base: 0.175,
    accent: "#f2641c",
    glow: "#a3283a",
  },
  {
    id: "soft",
    name: "Midnight",
    scheme: "dark",
    hue: 268,
    tint: 0.028,
    base: 0.18,
    accent: "#7d8cff",
    glow: "#2d7dd2",
  },
  {
    id: "aurora",
    name: "Aurora",
    scheme: "dark",
    hue: 215,
    tint: 0.024,
    base: 0.175,
    accent: "#2dd4bf",
    glow: "#7c4dff",
  },
  {
    id: "neon",
    name: "Neon",
    scheme: "dark",
    hue: 295,
    tint: 0.04,
    base: 0.155,
    accent: "#f24be0",
    glow: "#12c8f0",
  },
  {
    id: "plum",
    name: "Plum",
    scheme: "dark",
    hue: 335,
    tint: 0.026,
    base: 0.185,
    accent: "#f77fb0",
    glow: "#8d4bd6",
  },
  {
    id: "forest",
    name: "Forest",
    scheme: "dark",
    hue: 155,
    tint: 0.018,
    base: 0.175,
    accent: "#62cf84",
    glow: "#c9a227",
  },
  {
    id: "honey",
    name: "Honey",
    scheme: "dark",
    hue: 75,
    tint: 0.014,
    base: 0.18,
    accent: "#efb540",
    glow: "#b0522a",
  },
  {
    id: "monochrome",
    name: "Graphite",
    scheme: "dark",
    hue: 0,
    tint: 0,
    base: 0.17,
    accent: "#e8e8e8",
    glow: "#7a7a7a",
  },
  {
    id: "black",
    name: "Pure black",
    scheme: "dark",
    hue: 45,
    tint: 0,
    base: 0,
    accent: "#f2641c",
    glow: "#5a2410",
  },
  {
    id: "light",
    name: "Paper",
    scheme: "light",
    hue: 80,
    tint: 0.004,
    base: 0.965,
    accent: "#c8480e",
    glow: "#f2b544",
  },
  {
    id: "daylight",
    name: "Daylight",
    scheme: "light",
    hue: 250,
    tint: 0.009,
    base: 0.963,
    accent: "#2563eb",
    glow: "#38c6e8",
  },
  {
    id: "blossom",
    name: "Blossom",
    scheme: "light",
    hue: 350,
    tint: 0.014,
    base: 0.962,
    accent: "#d42a78",
    glow: "#a77bf3",
  },
  {
    id: "mint",
    name: "Mint",
    scheme: "light",
    hue: 168,
    tint: 0.012,
    base: 0.963,
    accent: "#0e7c6b",
    glow: "#7cc84a",
  },
  {
    id: "latte",
    name: "Latte",
    scheme: "light",
    hue: 70,
    tint: 0.022,
    base: 0.935,
    accent: "#94541f",
    glow: "#d98c5f",
  },
] as const satisfies readonly Theme[];

export type ThemeId = (typeof THEMES)[number]["id"];

export const ACCENTS = [
  "#f2641c",
  "#ef4444",
  "#ec4899",
  "#a855f7",
  "#6366f1",
  "#3b82f6",
  "#06b6d4",
  "#14b8a6",
  "#22c55e",
  "#eab308",
] as const;

export const GLOWS = ["off", "soft", "strong"] as const;
export const CORNERS = ["sharp", "soft", "round"] as const;
export const SPACINGS = ["compact", "normal", "roomy"] as const;

/** Everything the user chose under Settings > Appearance. */
export type Look = {
  theme: ThemeId;
  /** Follow the system: `dark` and `light` are the themes for its two modes. */
  auto: boolean;
  dark: ThemeId;
  light: ThemeId;
  /** The user's own accent; empty keeps the theme's. */
  accent: string;
  glow: (typeof GLOWS)[number];
  corners: (typeof CORNERS)[number];
  spacing: (typeof SPACINGS)[number];
};

export const DEFAULT_LOOK: Look = {
  theme: "dark",
  auto: false,
  dark: "dark",
  light: "light",
  accent: "",
  glow: "soft",
  corners: "soft",
  spacing: "normal",
};

const themeOf = (id: string): Theme => THEMES.find((item) => item.id === id) ?? THEMES[0];

/** The theme on screen, given the system's mode. */
export const shownTheme = (look: Look, systemDark: boolean): ThemeId =>
  look.auto ? (systemDark ? look.dark : look.light) : look.theme;

/** Choosing a theme: with `auto` on, it becomes the one for its own mode. */
export function chooseTheme(look: Look, id: ThemeId): Look {
  return { ...look, theme: id, [themeOf(id).scheme]: id };
}

/** What was saved, with anything unknown or damaged replaced by the default. */
export function readLook(saved: string | null, oldTheme: string | null): Look {
  let raw: Record<string, unknown> = {};
  try {
    const parsed: unknown = JSON.parse(saved || "{}");
    if (parsed && typeof parsed === "object") raw = parsed as Record<string, unknown>;
  } catch {
    // Damaged: start from the defaults.
  }
  const one = <T extends string>(value: unknown, known: readonly T[], fallback: T): T =>
    known.includes(value as T) ? (value as T) : fallback;
  const ids = (scheme?: string) =>
    THEMES.filter((item) => !scheme || item.scheme === scheme).map((item) => item.id);
  const theme = one<ThemeId>(raw.theme ?? oldTheme, ids(), DEFAULT_LOOK.theme);
  const slots = chooseTheme(DEFAULT_LOOK, theme);
  return {
    theme,
    auto: raw.auto === true,
    dark: one<ThemeId>(raw.dark, ids("dark"), slots.dark),
    light: one<ThemeId>(raw.light, ids("light"), slots.light),
    accent: /^#[0-9a-f]{6}$/i.test(String(raw.accent)) ? String(raw.accent) : "",
    glow: one(raw.glow, GLOWS, DEFAULT_LOOK.glow),
    corners: one(raw.corners, CORNERS, DEFAULT_LOOK.corners),
    spacing: one(raw.spacing, SPACINGS, DEFAULT_LOOK.spacing),
  };
}

/** How strongly the glow colors the page, and how much of it a panel lets through. */
const GLOW = { off: [0, 0], soft: [0.12, 0.2], strong: [0.32, 0.38] } as const;

/** Every color variable of a theme (styles/index.css uses them). */
export function themeTokens(id: string, look: Pick<Look, "accent" | "glow">) {
  const theme = themeOf(id);
  const dark = theme.scheme === "dark";
  const at = (l: number, strength = 1) =>
    toHex({ l: Math.min(1, l), c: theme.tint * strength, h: theme.hue });
  // Pure black keeps the page black; its panels start where other dark themes do.
  const up = theme.base === 0 ? 0.13 : theme.base;
  const surfaces = dark
    ? {
        bg: at(theme.base),
        "bg-sidebar": at(theme.base === 0 ? 0 : up + 0.022),
        "bg-elevated": at(up + 0.03),
        "bg-panel": at(up + 0.05),
        "bg-input": at(up + 0.085),
        "bg-input-focus": at(up + 0.105),
        "bg-hover": at(up + 0.092),
        "bg-selected": at(up + 0.132, 1.15),
        border: at(up + 0.122, 1.1),
        "border-strong": at(up + 0.182, 1.1),
      }
    : {
        bg: at(theme.base),
        "bg-sidebar": at(theme.base + 0.014),
        "bg-elevated": at(theme.base + 0.02, 0.7),
        "bg-panel": at(theme.base + 0.033, 0.4),
        "bg-input": at(theme.base + 0.012, 0.8),
        "bg-input-focus": at(1, 0),
        "bg-hover": at(theme.base - 0.022, 1.2),
        "bg-selected": at(theme.base - 0.045, 1.4),
        border: at(theme.base - 0.055, 1.3),
        "border-strong": at(theme.base - 0.09, 1.4),
      };

  const accent = toLch(look.accent || theme.accent);
  const accentHex = look.accent || theme.accent;
  const [strength, through] = GLOW[look.glow];
  // The surfaces as they look with the glow behind them, where it is strongest.
  const glowing = [accentHex, theme.glow].flatMap((light) => {
    const page = over(light, surfaces.bg, strength);
    return [
      page,
      ...["bg-sidebar", "bg-panel"].map((name) =>
        over(surfaces[name as keyof typeof surfaces], page, 1 - through),
      ),
    ];
  });
  const plain = [
    surfaces["bg-panel"],
    surfaces["bg-elevated"],
    surfaces["bg-input"],
    surfaces["bg-hover"],
    surfaces["bg-selected"],
    surfaces["bg-sidebar"],
    surfaces.bg,
  ];
  const grounds = [...plain, ...glowing];
  const text = (color: Lch, ratio: number, on = grounds) => readable(color, on, ratio, dark);

  const accentShown = text(accent, 3, plain);
  const soft = dark ? 0.16 : 0.11;
  const chosen = plain.map((ground) => over(accentShown, ground, soft));

  // The main button: white words where they can be read on this color, else dark ones.
  const white = contrast("#ffffff", toHex(accent)) >= 2.6;
  const ink = white ? "#ffffff" : toHex({ l: 0.19, c: Math.min(0.04, accent.c), h: accent.h });
  const fill = readable(accent, [ink], 4.6, !white);
  const f = toLch(fill);
  const further = (by: number, turn = 0) =>
    toHex({ l: f.l + (white ? -by : by), c: f.c, h: f.h + turn });

  const tone = (hex: string) => text(toLch(hex), 4.5);
  return {
    scheme: theme.scheme,
    colors: {
      ...surfaces,
      text: at(dark ? 0.95 : 0.235, dark ? 0.35 : 1.5),
      "text-muted": text({ l: dark ? 0.76 : 0.45, c: theme.tint * 0.9, h: theme.hue }, 4.5),
      "text-dim": text({ l: dark ? 0.68 : 0.52, c: theme.tint * 0.9, h: theme.hue }, 4.5),
      edge: text({ l: dark ? 0.5 : 0.64, c: theme.tint * 1.2, h: theme.hue }, 3, [
        surfaces["bg-input"],
        surfaces["bg-panel"],
      ]),
      accent: accentShown,
      "accent-hover": toHex({
        ...toLch(accentShown),
        l: toLch(accentShown).l + (dark ? 0.06 : -0.05),
      }),
      "accent-soft": `color-mix(in srgb, ${accentShown} ${soft * 100}%, transparent)`,
      "accent-text": text(accent, 4.5, [...grounds, ...chosen]),
      "accent-fill": fill,
      "accent-fill-end": further(0.035, white ? -8 : 8),
      "accent-fill-hover": further(0.06),
      "on-accent": ink,
      success: tone(dark ? "#4ade80" : "#15803d"),
      warning: tone(dark ? "#facc15" : "#a16207"),
      danger: tone(dark ? "#fca5a5" : "#b91c1c"),
      "glow-one": `color-mix(in srgb, ${accentHex} ${strength * 100}%, transparent)`,
      "glow-two": `color-mix(in srgb, ${theme.glow} ${strength * 100}%, transparent)`,
      through: `${100 - through * 100}%`,
    } as Record<string, string>,
  };
}

/** Puts the look on the page. */
export function applyLook(look: Look, systemDark: boolean) {
  const root = document.documentElement;
  const id = shownTheme(look, systemDark);
  const { scheme, colors } = themeTokens(id, look);
  root.dataset.theme = id;
  root.dataset.scheme = scheme;
  root.dataset.glow = look.glow;
  root.dataset.corners = look.corners;
  root.dataset.spacing = look.spacing;
  for (const [name, value] of Object.entries(colors)) root.style.setProperty(`--rf-${name}`, value);
}
