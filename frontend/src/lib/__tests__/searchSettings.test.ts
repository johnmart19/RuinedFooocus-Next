import { test } from "node:test";
import assert from "node:assert/strict";

import { searchSettings } from "../../components/settings/searchIndex.ts";

const fields = (query: string, t = (text: string) => text) =>
  searchSettings(query, t).map((item) => item.field);

test("finds settings by everyday words", () => {
  for (const [query, field] of [
    ["dark mode", "theme"],
    ["update", "startup_source_updates"],
    ["out of memory", "unload_models"],
    ["graphics card", "matrix-image"],
    ["save location", "path_checkpoints"],
    ["disk space", undefined],
    ["phone", "startup_listen"],
    ["n-gram", "llm_speculation"],
  ] as const)
    assert.ok(fields(query).includes(field), query);
});

test("finds a setting by its translated explanation", () => {
  const german = (text: string) =>
    text.startsWith("Calculates one step more exactly") ? "Hilft, wenn Bilder schwarz sind." : text;
  assert.deepEqual(fields("schwarz", german), ["image_attention_upcast"]);
});

test("puts matches in the name first and finds nothing for nonsense", () => {
  assert.equal(fields("language")[0], "locale");
  assert.deepEqual(fields("qwxyz"), []);
  assert.deepEqual(fields("  "), []);
});
