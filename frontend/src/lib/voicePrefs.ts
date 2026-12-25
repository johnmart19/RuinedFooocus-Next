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
  /** How fast replies are played: 1 is the voice's own speed. */
  speed: number;
};

const KEY = "rf_chat_voice";
export const DEFAULT_PREFS: VoicePrefs = {
  asr: "Auto",
  language: "auto",
  tts: "Auto",
  voice: "female",
  speed: 1,
};

export function loadVoicePrefs(): VoicePrefs {
  try {
    return { ...DEFAULT_PREFS, ...JSON.parse(localStorage.getItem(KEY) || "{}") };
  } catch {
    return DEFAULT_PREFS;
  }
}

export function saveVoicePrefs(prefs: VoicePrefs) {
  localStorage.setItem(KEY, JSON.stringify(prefs));
}

/** The choices with another model. */
export function withVoiceModel(prefs: VoicePrefs, task: "asr" | "tts", id: string): VoicePrefs {
  if (task === "asr") return { ...prefs, asr: id };
  // A voice of the last model's own means nothing to this one.
  return { ...prefs, tts: id, voice: prefs.voice === "male" ? "male" : "female" };
}

/** Names without the file format and its precision ("Kokoro 82M Q8_0 GGUF" is "Kokoro
 * 82M"), by model id; two sizes of one model keep their full names. */
export function voiceModelTitles(models: VoiceModel[]): Record<string, string> {
  const short = models.map(
    (m) =>
      m.name
        .replace(/\s+(GGUF|Q\d+(_\w+)?|B?F16|F32)(?=\s|$)/gi, "")
        .replaceAll("-", " ")
        .trim() || m.name,
  );
  return Object.fromEntries(
    models.map((m, i) => [
      m.id,
      short.filter((s) => s === short[i]).length > 1 ? m.name : short[i],
    ]),
  );
}

/** The recognition model Auto takes on the GPU: the first installed one that knows the
 * language (the list comes best first). */
export function autoRecognizer(models: VoiceModel[], language: string): VoiceModel | undefined {
  const installed = models.filter((m) => m.installed);
  return (
    installed.find((m) => language === "auto" || m.app_languages.includes(language)) ?? installed[0]
  );
}

// Kokoro names a voice by its language, gender and name: "bf_emma".
const KOKORO_LANGUAGES: Record<string, string> = {
  a: "en-US",
  b: "en-GB",
  e: "es",
  f: "fr",
  h: "hi",
  i: "it",
  j: "ja",
  p: "pt-BR",
  z: "zh",
};

export type VoiceName = {
  name: string;
  gender: "female" | "male" | null;
  /** The language it speaks, when it speaks only one. */
  language: string | null;
};

/** What a model's voice id says about the voice. */
export function describeVoice(family: string, id: string): VoiceName {
  const kokoro = family.startsWith("kokoro") ? /^([a-z])([fm])_([a-z0-9]+)$/.exec(id) : null;
  if (kokoro && KOKORO_LANGUAGES[kokoro[1]]) {
    return {
      name: kokoro[3][0].toUpperCase() + kokoro[3].slice(1),
      gender: kokoro[2] === "f" ? "female" : "male",
      language: KOKORO_LANGUAGES[kokoro[1]],
    };
  }
  const numbered = family === "supertonic" ? /^([FM])(\d+)$/.exec(id) : null;
  if (numbered) {
    return { name: numbered[2], gender: numbered[1] === "F" ? "female" : "male", language: null };
  }
  return { name: id, gender: null, language: null };
}

/** Whether Female and Male pick a voice of this model; the others have voices of their own. */
export const hasGenders = (model: VoiceModel | undefined) =>
  !model || model.family === "supertonic" || model.family === "kokoro_tts";

/** What "Try the voice" says, in each language a voice may speak. */
export const VOICE_SAMPLES: Record<string, string> = {
  en: "Hello! This is the voice that reads the replies to you.",
  de: "Hallo! Das ist die Stimme, die Ihnen die Antworten vorliest.",
  es: "¡Hola! Esta es la voz que te lee las respuestas.",
  fr: "Bonjour ! Voici la voix qui vous lit les réponses.",
  it: "Ciao! Questa è la voce che ti legge le risposte.",
  ja: "こんにちは。これは返事を読み上げる声です。",
  ko: "안녕하세요! 답변을 읽어 드리는 목소리입니다.",
  nl: "Hallo! Dit is de stem die de antwoorden aan je voorleest.",
  pl: "Cześć! To jest głos, który czyta ci odpowiedzi.",
  pt: "Olá! Esta é a voz que lê as respostas para você.",
  ru: "Привет! Это голос, который читает вам ответы.",
  sv: "Hej! Det här är rösten som läser upp svaren för dig.",
  tr: "Merhaba! Bu, yanıtları size okuyan ses.",
  uk: "Привіт! Це голос, який читає вам відповіді.",
  zh: "你好！这就是为你朗读回复的声音。",
  hi: "नमस्ते! यह वह आवाज़ है जो आपको जवाब पढ़कर सुनाती है।",
};

/** The language to try the chosen voice in: the voice's own, else the main one when the
 * model speaks it, else the first it speaks. Another model would read any other. */
export function sampleLanguage(
  model: VoiceModel | undefined,
  voice: string,
  mainLanguage: string,
): string {
  const own = model && describeVoice(model.family, voice).language?.split("-")[0];
  const spoken = model?.app_languages ?? [];
  const main = !model || spoken.includes(mainLanguage) ? mainLanguage : spoken[0];
  const wanted = own || main || "en";
  return VOICE_SAMPLES[wanted] ? wanted : "en";
}
