/** Colors in OKLCH: equal steps in lightness look equal in every hue. */
export type Lch = { l: number; c: number; h: number };
type Rgb = [number, number, number];

const toLinear = (v: number) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
const toGamma = (v: number) => (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055);

function linearRgb({ l, c, h }: Lch): Rgb {
  const angle = (h * Math.PI) / 180;
  const a = c * Math.cos(angle);
  const b = c * Math.sin(angle);
  const L = (l + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const M = (l - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const S = (l - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [
    4.0767416621 * L - 3.3077115913 * M + 0.2309699292 * S,
    -1.2684380046 * L + 2.6097574011 * M - 0.3413193965 * S,
    -0.0041960863 * L - 0.7034186147 * M + 1.707614701 * S,
  ];
}

/** The color as hex; one no screen can show loses strength, not its lightness or hue. */
export function toHex(color: Lch): string {
  const l = Math.min(1, Math.max(0, color.l));
  let c = color.c;
  let rgb = linearRgb({ ...color, l, c });
  while (c > 0 && rgb.some((v) => v < -0.0005 || v > 1.0005)) {
    c = Math.max(0, c - 0.004);
    rgb = linearRgb({ ...color, l, c });
  }
  return `#${rgb
    .map((v) =>
      Math.round(255 * toGamma(Math.min(1, Math.max(0, v))))
        .toString(16)
        .padStart(2, "0"),
    )
    .join("")}`;
}

const parse = (hex: string): Rgb =>
  [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16) / 255) as Rgb;

export function toLch(hex: string): Lch {
  const [r, g, b] = parse(hex).map(toLinear);
  const L = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const M = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const S = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  const a = 1.9779984951 * L - 2.428592205 * M + 0.4505937099 * S;
  const bb = 0.0259040371 * L + 0.7827717662 * M - 0.808675766 * S;
  return {
    l: 0.2104542553 * L + 0.793617785 * M - 0.0040720468 * S,
    c: Math.hypot(a, bb),
    h: ((Math.atan2(bb, a) * 180) / Math.PI + 360) % 360,
  };
}

const luminance = (hex: string) => {
  const [r, g, b] = parse(hex).map(toLinear);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};

/** WCAG contrast of two colors, 1 to 21. */
export function contrast(one: string, two: string): number {
  const [low, high] = [luminance(one), luminance(two)].sort((a, b) => a - b);
  return (high + 0.05) / (low + 0.05);
}

/** `share` of `top` over `base`, as the browser mixes them. */
export function over(top: string, base: string, share: number): string {
  const under = parse(base);
  return `#${parse(top)
    .map((v, i) =>
      Math.round(255 * (v * share + under[i] * (1 - share)))
        .toString(16)
        .padStart(2, "0"),
    )
    .join("")}`;
}

/** The color, made lighter or darker only as far as needed to stand out from all `grounds`. */
export function readable(color: Lch, grounds: string[], ratio: number, lighter: boolean): string {
  let hex = toHex(color);
  for (let l = color.l; l >= 0 && l <= 1; l += lighter ? 0.01 : -0.01) {
    hex = toHex({ ...color, l });
    if (grounds.every((ground) => contrast(hex, ground) >= ratio)) return hex;
  }
  return lighter ? "#ffffff" : "#000000";
}
