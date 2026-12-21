// Voice chat choices and the backend's voice status (GET /api/v1/chat/voice).

export type VoiceModel = {
  id: string;
  name: string;
  family: string;
  description: string;
  languages: string[];
  app_languages: string[];
  installed: boolean;
  size_bytes: number;
  vram_bytes: number;
  auto_language: boolean;
  light: boolean;
  voices: string[];
};

export type VoiceStatus = {
  runtime: boolean;
  asr: string | null;
  tts: string | null;
  languages: string[];
  models: { asr: VoiceModel[]; tts: VoiceModel[] };
  hint: string | null;
};

export type VoicePrefs = {
  /** Recognition model id, or "Auto". */
  asr: string;
  /** Main language, or "auto" (found from the speech; mixed speech too). */
  language: string;
  /** Voice model id, or "Auto" (the best one for each language of a reply). */
  tts: string;
  /** "female", "male" or a voice id of the chosen voice model. */
  voice: string;
};

const KEY = "rf_chat_voice";
export const DEFAULT_PREFS: VoicePrefs = {
  asr: "Auto",
  language: "auto",
  tts: "Auto",
  voice: "female",
};

export function loadVoicePrefs(): VoicePrefs {
  try {
    return { ...DEFAULT_PREFS, ...JSON.parse(localStorage.getItem(KEY) || "{}") };
  } catch {
    return DEFAULT_PREFS;
  }
}
