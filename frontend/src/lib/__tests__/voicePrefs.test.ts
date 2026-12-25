import { test } from "node:test";
import assert from "node:assert/strict";
import {
  autoRecognizer,
  DEFAULT_PREFS,
  describeVoice,
  hasGenders,
  sampleLanguage,
  voiceModelTitles,
  VOICE_SAMPLES,
  withVoiceModel,
  type VoiceModel,
} from "../voicePrefs.ts";

const model = (values: Partial<VoiceModel>): VoiceModel => ({
  id: "m",
  name: "M",
  family: "supertonic",
  description: "",
  languages: [],
  app_languages: ["en", "de"],
  installed: true,
  size_bytes: 0,
  vram_bytes: 0,
  auto_language: false,
  light: false,
  voices: [],
  ...values,
});

test("speech models are named without the file format", () => {
  assert.deepEqual(
    voiceModelTitles([
      model({ id: "k", name: "Kokoro 82M Q8_0 GGUF" }),
      model({ id: "s", name: "Supertonic 3 F16 GGUF" }),
      model({ id: "m", name: "MOSS-Transcribe-Diarize GGUF Q8_0" }),
      model({ id: "a", name: "Same Q8_0" }),
      model({ id: "b", name: "Same F16" }),
    ]),
    {
      k: "Kokoro 82M",
      s: "Supertonic 3",
      m: "MOSS Transcribe Diarize",
      a: "Same Q8_0",
      b: "Same F16",
    },
  );
});

test("Auto names the installed model it takes for the language", () => {
  const models = [
    model({ id: "best", app_languages: ["en"] }),
    model({ id: "polish", app_languages: ["en", "pl"] }),
    model({ id: "missing", app_languages: ["sv"], installed: false }),
  ];
  assert.equal(autoRecognizer(models, "auto")?.id, "best");
  assert.equal(autoRecognizer(models, "pl")?.id, "polish");
  assert.equal(autoRecognizer(models, "sv")?.id, "best");
  assert.equal(autoRecognizer([model({ installed: false })], "auto"), undefined);
});

test("a voice id says who speaks", () => {
  assert.deepEqual(describeVoice("kokoro_tts", "bf_emma"), {
    name: "Emma",
    gender: "female",
    language: "en-GB",
  });
  assert.deepEqual(describeVoice("supertonic", "M3"), {
    name: "3",
    gender: "male",
    language: null,
  });
  assert.deepEqual(describeVoice("other", "alloy"), {
    name: "alloy",
    gender: null,
    language: null,
  });
  assert.ok(hasGenders(undefined));
  assert.ok(!hasGenders(model({ family: "chatterbox" })));
});

test("the voice is tried in a language the chosen model reads itself", () => {
  const kokoro = model({ family: "kokoro_tts", app_languages: ["en", "zh"] });
  assert.equal(sampleLanguage(kokoro, "jf_alpha", "en"), "ja");
  assert.equal(sampleLanguage(kokoro, "female", "de"), "en");
  assert.equal(sampleLanguage(undefined, "female", "de"), "de");
  assert.equal(sampleLanguage(undefined, "male", "xx"), "en");
  for (const text of Object.values(VOICE_SAMPLES)) assert.ok(text.length < 120);
});

test("another voice model keeps the gender and drops the last model's own voice", () => {
  const prefs = { ...DEFAULT_PREFS, asr: "a", tts: "b", voice: "af_heart", speed: 1.2 };
  assert.deepEqual(withVoiceModel(prefs, "tts", "c"), { ...prefs, tts: "c", voice: "female" });
  assert.equal(withVoiceModel({ ...prefs, voice: "male" }, "tts", "c").voice, "male");
  assert.deepEqual(withVoiceModel(prefs, "asr", "c"), { ...prefs, asr: "c" });
});
