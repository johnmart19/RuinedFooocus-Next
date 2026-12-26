import { useEffect, useEffectEvent, useRef, useState, type RefObject } from "react";
import { apiFetch, getApiBaseUrl, requestHeaders } from "@/api/client";
import { useVoiceInstall } from "@/hooks/useVoiceInstall";
import { useI18n } from "@/i18n/useI18n";
import { errorDetail } from "@/lib/chatErrors";
import { startRecording, speechParts, type Recording } from "@/lib/voice";
import {
  loadVoicePrefs,
  saveVoicePrefs,
  withVoiceModel,
  type VoicePrefs,
  type VoiceStatus,
} from "@/lib/voicePrefs";
import { useAppStore } from "@/stores/useAppStore";

/** Speaking with Chat: the microphone, reading replies aloud, and the hands-free
 * conversation that does both in turn. */
export function useChatVoice({
  onWords,
  sendRef,
  isAttaching,
}: {
  /** Spoken words for the message box. */
  onWords: (heard: string) => void;
  /** Sends what was said, with the files and settings of now. */
  sendRef: RefObject<((spoken?: string) => Promise<void>) | null>;
  /** A file is still being attached: a spoken message waits for it. */
  isAttaching: () => boolean;
}) {
  const { t } = useI18n();
  const locale = useAppStore((s) => s.locale);
  const pushToast = useAppStore((s) => s.pushToast);
  // Voice chat: the microphone fills the message box (audio.cpp speech recognition);
  // replies may be read aloud (audio.cpp text to speech); voice mode does both
  // hands-free, listening again after each spoken reply.
  const [status, setStatus] = useState<VoiceStatus | null>(null);
  const [voicePrefs, setVoicePrefs] = useState<VoicePrefs>(loadVoicePrefs);
  // A voice conversation runs on from the turn it began with: it reads the newest here.
  const voicePrefsRef = useRef(voicePrefs);
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [readAloud, setReadAloud] = useState(
    () => localStorage.getItem("rf_chat_read_aloud") === "1",
  );
  const readAloudRef = useRef(readAloud);
  const [voiceMode, setVoiceMode] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const recordingRef = useRef<Recording | null>(null);
  // The question to the browser for the microphone that is still open, if any.
  const askingRef = useRef<symbol | null>(null);
  const speechRunRef = useRef(0);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const voiceModeRef = useRef(false);
  const refreshVoice = async () => {
    const fresh = await apiFetch<VoiceStatus>("/api/v1/chat/voice").catch(() => null);
    setStatus(fresh);
    return fresh;
  };
  useEffect(() => {
    let alive = true;
    apiFetch<VoiceStatus>("/api/v1/chat/voice")
      .then((fresh) => alive && setStatus(fresh))
      .catch(() => alive && setStatus(null));
    return () => {
      alive = false;
    };
  }, []);
  const changePrefs = (next: VoicePrefs) => {
    voicePrefsRef.current = next;
    setVoicePrefs(next);
    saveVoicePrefs(next);
    if (audioRef.current) audioRef.current.playbackRate = next.speed;
  };
  // The main language of speech: the chosen one, else the app's.
  const install = useVoiceInstall(refreshVoice, (task, id) =>
    changePrefs(withVoiceModel(voicePrefsRef.current, task, id)),
  );
  const mainLanguage = (prefs: VoicePrefs) =>
    prefs.language === "auto" ? locale.split("-")[0].toLowerCase() : prefs.language;

  const stopSpeaking = () => {
    speechRunRef.current += 1;
    const audio = audioRef.current;
    audioRef.current = null;
    if (audio) {
      audio.pause();
      audio.dispatchEvent(new Event("ended"));
    }
    setSpeaking(false);
  };

  const fetchSpeech = async (text: string, language?: string) => {
    const prefs = voicePrefsRef.current;
    const resp = await fetch(`${getApiBaseUrl()}/api/v1/chat/voice/speak`, {
      method: "POST",
      headers: requestHeaders("application/json"),
      credentials: "include",
      // Each language of the text is read by a voice model that speaks it.
      body: JSON.stringify({
        text,
        language: language ?? mainLanguage(prefs),
        model: prefs.tts === "Auto" ? null : prefs.tts,
        voice: prefs.voice,
      }),
    });
    if (!resp.ok) throw new Error(await errorDetail(resp));
    return URL.createObjectURL(await resp.blob());
  };

  // Reads a reply aloud part by part: the next part is made while one plays.
  const speakReply = async (text: string, language?: string) => {
    stopSpeaking();
    const run = speechRunRef.current;
    const words = text
      .replace(/<think>[\s\S]*?<\/think>/g, " ")
      .replace(/```[\s\S]*?```/g, " ")
      // The prompt shown in italics above an image is not read: the picture is.
      .replace(/\*[^*\n]+\*\s*(?=\n\s*!\[)/g, " ")
      .replace(/!\[[^\]]*\]\([^)]*\)/g, " ")
      .replace(/\[\[rf-job:\d+\]\]/g, " ");
    const parts = speechParts(words);
    if (!parts.length) {
      if (voiceModeRef.current) void startListening();
      return;
    }
    setSpeaking(true);
    // The part made ahead; its failure is told when its turn comes.
    let next: Promise<string> | null = null;
    const fetchNext = (part: string) => {
      next = fetchSpeech(part, language);
      next.catch(() => {});
      return next;
    };
    try {
      let coming = fetchNext(parts[0]);
      for (let index = 0; index < parts.length; index++) {
        const url = await coming;
        next = null;
        if (run !== speechRunRef.current) {
          URL.revokeObjectURL(url);
          return;
        }
        if (index + 1 < parts.length) coming = fetchNext(parts[index + 1]);
        await new Promise<void>((resolve, reject) => {
          const audio = new Audio(url);
          // Stopping ends it too; anything else that keeps it silent is told.
          const failed = (reason?: string) =>
            run === speechRunRef.current ? reject(new Error(reason || t("Failed"))) : resolve();
          audioRef.current = audio;
          audio.playbackRate = voicePrefsRef.current.speed;
          audio.addEventListener("ended", () => resolve(), { once: true });
          audio.addEventListener("error", () => failed(audio.error?.message), { once: true });
          audio.play().catch((error: Error) => failed(error.message));
        });
        URL.revokeObjectURL(url);
        if (run !== speechRunRef.current) return;
      }
    } catch (error) {
      pushToast(
        "error",
        t("Could not read the reply aloud: {reason}", {
          reason: error instanceof Error ? error.message : String(error),
        }),
      );
    } finally {
      // Stopped before the part made ahead was played.
      void (next as Promise<string> | null)?.then(
        (url) => URL.revokeObjectURL(url),
        () => {},
      );
      if (run === speechRunRef.current) {
        setSpeaking(false);
        audioRef.current = null;
        if (voiceModeRef.current) void startListening();
      }
    }
  };

  const startListening = async () => {
    // One recording at a time, also while the browser asks for the microphone: a second one
    // would leave the first on, with nothing to stop it.
    if (recordingRef.current || askingRef.current) return;
    stopSpeaking();
    const asking = Symbol("microphone");
    askingRef.current = asking;
    try {
      const started = await startRecording({
        onLevel: setMicLevel,
        // Voice mode sends after a pause; the microphone button waits for a click.
        silenceMs: voiceModeRef.current ? 1300 : undefined,
        onSilence: () => void finishListening(),
        maxMs: 120000,
      });
      if (askingRef.current !== asking || useAppStore.getState().activeTab !== "chat") {
        started.cancel(); // Switched off, or left, while the browser asked.
        return;
      }
      recordingRef.current = started;
      setRecording(true);
    } catch (error) {
      if (askingRef.current !== asking) return;
      voiceModeRef.current = false;
      setVoiceMode(false);
      pushToast(
        "error",
        t("The microphone is not available: {reason}", {
          reason: t(error instanceof Error ? error.message : String(error)),
        }),
      );
    } finally {
      if (askingRef.current === asking) askingRef.current = null;
    }
  };

  const finishListening = async () => {
    const rec = recordingRef.current;
    if (!rec) return;
    recordingRef.current = null;
    setRecording(false);
    setMicLevel(0);
    const clip = await rec.stop();
    setTranscribing(true);
    try {
      const prefs = voicePrefsRef.current;
      const query = new URLSearchParams({
        language: prefs.language,
        fallback: locale.split("-")[0].toLowerCase(),
        ...(prefs.asr === "Auto" ? {} : { model: prefs.asr }),
      });
      const resp = await fetch(`${getApiBaseUrl()}/api/v1/chat/voice/transcribe?${query}`, {
        method: "POST",
        headers: requestHeaders("audio/wav"),
        credentials: "include",
        body: clip,
      });
      if (!resp.ok) throw new Error(await errorDetail(resp));
      const heard = String((await resp.json())?.text || "").trim();
      if (!heard) {
        if (voiceModeRef.current) void startListening();
        else pushToast("info", t("Nothing was heard."));
        return;
      }
      if (voiceModeRef.current && isAttaching()) {
        // A file attached while the recording ran goes with it: once it is on the page.
        const wait = () => new Promise((resolve) => setTimeout(resolve, 100));
        while (isAttaching()) await wait();
        await wait();
      }
      if (voiceModeRef.current) await sendRef.current?.(heard);
      else onWords(heard);
    } catch (error) {
      voiceModeRef.current = false;
      setVoiceMode(false);
      pushToast(
        "error",
        t("Could not transcribe the recording: {reason}", {
          reason: error instanceof Error ? error.message : String(error),
        }),
      );
    } finally {
      setTranscribing(false);
    }
  };

  const toggleVoiceMode = () => {
    const next = !voiceModeRef.current;
    voiceModeRef.current = next;
    setVoiceMode(next);
    if (next) void startListening();
    else hush();
  };
  const hush = () => {
    askingRef.current = null;
    recordingRef.current?.cancel();
    recordingRef.current = null;
    setRecording(false);
    setMicLevel(0);
    stopSpeaking();
  };
  // Leaving Chat switches the microphone and the voice off: nothing on another page would
  // show that they are on, or stop them.
  const leave = useEffectEvent(() => {
    voiceModeRef.current = false;
    setVoiceMode(false);
    hush();
  });
  useEffect(() => () => leave(), []);

  const toggleReadAloud = () => {
    const next = !readAloud;
    readAloudRef.current = next;
    setReadAloud(next);
    localStorage.setItem("rf_chat_read_aloud", next ? "1" : "0");
    if (!next) stopSpeaking();
  };

  /** A finished reply: read it, or listen again. */
  const afterReply = (text: string) => {
    if (status?.tts && (readAloudRef.current || voiceModeRef.current)) void speakReply(text);
    else if (voiceModeRef.current) void startListening();
  };

  return {
    status,
    refresh: refreshVoice,
    prefs: voicePrefs,
    changePrefs,
    install,
    mainLanguage: mainLanguage(voicePrefs),
    recording,
    transcribing,
    micLevel,
    speaking,
    conversation: voiceMode,
    toggleConversation: toggleVoiceMode,
    readAloud,
    toggleReadAloud,
    startListening,
    finishListening,
    speakReply,
    stopSpeaking,
    afterReply,
  };
}
