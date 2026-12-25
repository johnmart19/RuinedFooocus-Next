import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, it } from "node:test";
import { contrast, over, toHex, toLch } from "../color.ts";
import {
  ACCENTS,
  chooseTheme,
  DEFAULT_LOOK,
  GLOWS,
  readLook,
  shownTheme,
  THEMES,
  themeTokens,
} from "../themes.ts";

const SURFACES = [
  "bg",
  "bg-sidebar",
  "bg-elevated",
  "bg-panel",
  "bg-input",
  "bg-hover",
  "bg-selected",
];

describe("themes", () => {
  it("keep every text readable with any accent and glow", () => {
    const low: string[] = [];
    for (const theme of THEMES)
      for (const accent of ["", ...ACCENTS, "#000000", "#ffffff", "#ffff00", "#0000ff"])
        for (const glow of GLOWS) {
          const { colors } = themeTokens(theme.id, { accent, glow });
          const check = (name: string, ground: string, least: number) => {
            const found = contrast(colors[name], ground);
            if (found < least)
              low.push(`${theme.id} ${accent} ${glow} ${name} ${found.toFixed(2)}`);
          };
          for (const surface of SURFACES) {
            for (const name of [
              "text",
              "text-muted",
              "text-dim",
              "accent-text",
              "success",
              "warning",
              "danger",
            ])
              check(name, colors[surface], 4.5);
            check("accent", colors[surface], 3);
          }
          check("edge", colors["bg-input"], 3);
          for (const fill of ["accent-fill", "accent-fill-end", "accent-fill-hover"])
            check("on-accent", colors[fill], 4.5);
          check(
            "accent-text",
            over(colors.accent, colors["bg-panel"], theme.scheme === "dark" ? 0.16 : 0.11),
            4.5,
          );
        }
    assert.deepEqual([...new Set(low)].slice(0, 12), []);
  });

  it("keep the colors of code in Chat readable", () => {
    const css = readFileSync(new URL("../../styles/index.css", import.meta.url), "utf8");
    const [dark, light] = [...css.matchAll(/\{((?:\s*--code-[a-z]+: #[0-9a-f]{6};)+)\s*\}/g)].map(
      (block) => block[1].match(/#[0-9a-f]{6}/g) ?? [],
    );
    assert.equal(dark.length, 6);
    assert.equal(light.length, 6);
    for (const { id, scheme } of THEMES) {
      const ground = themeTokens(id, DEFAULT_LOOK).colors["bg-input"];
      for (const color of scheme === "dark" ? dark : light)
        assert.ok(contrast(color, ground) >= 4.5, `${color} on ${id}`);
    }
  });

  it("have surfaces that can be told apart", () => {
    for (const { id } of THEMES) {
      const { colors } = themeTokens(id, DEFAULT_LOOK);
      const step = (a: string, b: string) => Math.abs(toLch(colors[a]).l - toLch(colors[b]).l);
      assert.ok(step("bg", "bg-panel") > 0.02, id);
      assert.ok(step("bg-panel", "bg-selected") > 0.04, id);
    }
  });

  it("read a damaged or old choice without failing", () => {
    assert.equal(readLook(null, "monochrome").theme, "monochrome");
    assert.equal(readLook("{", null).theme, "dark");
    assert.deepEqual(readLook('{"theme":"gone","accent":"red","glow":3}', null), DEFAULT_LOOK);
    const look = {
      ...DEFAULT_LOOK,
      theme: "mint" as const,
      light: "mint" as const,
      accent: "#123abc",
    };
    assert.deepEqual(readLook(JSON.stringify(look), "dark"), look);
  });

  it("follow the system with one theme for each mode", () => {
    const look = chooseTheme(chooseTheme({ ...DEFAULT_LOOK, auto: true }, "aurora"), "mint");
    assert.equal(shownTheme(look, true), "aurora");
    assert.equal(shownTheme(look, false), "mint");
    assert.equal(shownTheme({ ...look, auto: false }, true), "mint");
  });

  it("convert colors there and back", () => {
    for (const hex of [...ACCENTS, "#000000", "#ffffff", "#808080"])
      assert.equal(toHex(toLch(hex)), hex);
  });
});
