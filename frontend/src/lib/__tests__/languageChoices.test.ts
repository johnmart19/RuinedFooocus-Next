import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { languageChoices, languageValue } from "../languages.ts";

const values = (option: Parameters<typeof languageChoices>[0]) =>
  languageChoices(option, "Auto", (code) => code).map((choice) => choice.value);

describe("a model's language menu", () => {
  it("offers no Auto where the model needs the language named", () => {
    const whisper = { default: "en", suggestions: ["en", "ru"], finds_language: false };
    assert.deepEqual(values(whisper), ["en", "ru"]);
    assert.equal(languageValue(whisper, undefined), "en");
    assert.equal(languageValue(whisper, "ru"), "ru");
  });

  it("sends the model's own word for Auto", () => {
    const sense = { default: "auto", suggestions: ["zh", "en"] };
    assert.deepEqual(values(sense), ["auto", "zh", "en"]);
    assert.equal(languageValue(sense, undefined), "auto");
  });

  it("names a default that is not in the list instead of promising Auto", () => {
    for (const own of ["en-us", "en_us"]) {
      const voice = { default: own, suggestions: ["fr", "ja"] };
      assert.deepEqual(
        languageChoices(voice, "Auto", (code) => code),
        [
          { value: "", label: "en-us" },
          { value: "fr", label: "fr" },
          { value: "ja", label: "ja" },
        ],
      );
    }
    const none = languageChoices({ suggestions: ["fr"] }, "Auto", (code) => code);
    assert.equal(none[0].label, "Auto");
  });

  it("sends nothing for Auto where the model has no word for it", () => {
    const voice = { default: "en", suggestions: ["en", "ja"] };
    assert.deepEqual(values(voice), ["", "en", "ja"]);
    assert.equal(languageValue(voice, undefined), "");
  });
});
