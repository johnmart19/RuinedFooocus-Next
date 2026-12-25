import { useId, type ReactNode } from "react";
import { AudioLines, Download, Square, Volume2 } from "lucide-react";
import { SwitchRow } from "@/components/chat/ChatPopover";
import { RfSelect } from "@/components/RfSelect";
import { Field } from "@/components/ui/Field";
import { SliderNumberField } from "@/components/ui/SliderNumberField";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";
import {
  autoRecognizer,
  DEFAULT_PREFS,
  describeVoice,
  hasGenders,
  sampleLanguage,
  voiceModelTitles,
  withVoiceModel,
  type VoiceModel,
  type VoicePrefs,
  type VoiceStatus,
} from "@/lib/voicePrefs";

const gib = (bytes: number) => (bytes / 1024 ** 3).toFixed(bytes < 1024 ** 3 ? 2 : 1);
const BUTTON =
  "flex min-h-8 w-full cursor-pointer items-center justify-center gap-1.5 px-2 text-[0.8125rem]";

function Group({ title, children }: { title: string; children: ReactNode }) {
  const id = useId();
  return (
    <section aria-labelledby={id} className="rf-panel space-y-3 rounded-xl px-3 pb-3 pt-2.5">
      <h3 id={id} className="text-[0.8125rem] font-semibold">
        {title}
      </h3>
      {children}
    </section>
  );
}

/** Everything about speaking with Chat: how replies are read, how speech is understood,
 * and the hands-free conversation. A model that is not installed downloads when picked. */
export function VoiceSettings({
  status,
  prefs,
  onChange,
  mainLanguage,
  downloading,
  onInstall,
  readAloud,
  onReadAloud,
  speaking,
  listening,
  onTry,
  onStop,
  conversation,
  onConversation,
}: {
  status: VoiceStatus | null;
  prefs: VoicePrefs;
  onChange: (prefs: VoicePrefs) => void;
  /** The language of speech: the chosen one, else the app's. */
  mainLanguage: string;
  /** The model being downloaded, or "". */
  downloading: string;
  onInstall: (model: VoiceModel, name: string, task: "asr" | "tts") => Promise<void>;
  readAloud: boolean;
  onReadAloud: () => void;
  speaking: boolean;
  /** The microphone is on: a sample would be recorded. */
  listening: boolean;
  onTry: (language: string) => void;
  onStop: () => void;
  conversation: boolean;
  onConversation: () => void;
}) {
  const { t } = useI18n();
  const locale = useAppStore((s) => s.locale);
  const openModels = useAppStore((s) => s.openModels);

  // Until the answer arrives, "not installed" would be a false claim.
  if (!status) return <p className="rf-hint p-1">{t("Loading...")}</p>;
  if (!status.runtime) {
    return (
      <div className="space-y-3 p-1">
        <p className="text-[0.8125rem] text-[var(--rf-text-muted)]">
          {t("To talk with Chat, install audio.cpp first: it understands and makes speech.")}
        </p>
        <button
          type="button"
          onClick={() => openModels("audio", true, "AudioCpp")}
          className={`rf-btn-secondary ${BUTTON}`}
        >
          <Download className="h-4 w-4" />
          {t("Find audio.cpp")}
        </button>
      </div>
    );
  }

  let names: Intl.DisplayNames | null = null;
  try {
    names = new Intl.DisplayNames([locale, "en"], { type: "language" });
  } catch {
    names = null;
  }
  const languageName = (code: string) => names?.of(code) ?? code;

  const titles = voiceModelTitles([...status.models.asr, ...status.models.tts]);
  const modelOption = (model: VoiceModel) => ({
    value: model.id,
    label: titles[model.id],
    detail: [
      model.auto_language
        ? t("finds the language")
        : t("{count} app languages", { count: model.app_languages.length }),
      t("{size} GB, ~{vram} GB VRAM", { size: gib(model.size_bytes), vram: gib(model.vram_bytes) }),
      ...(model.light ? [t("light, fast on CPU")] : []),
    ].join(" · "),
    group: model.installed ? t("Installed") : t("Choose one to download it"),
  });

  const set = (patch: Partial<VoicePrefs>) => onChange({ ...prefs, ...patch });
  const pick = (task: "asr" | "tts", value: string) => {
    const model = status.models[task].find((m) => m.id === value);
    if (model && !model.installed) void onInstall(model, titles[model.id], task);
    else onChange(withVoiceModel(prefs, task, value));
  };

  // A chosen model that is not here (any more): Auto speaks and listens instead of it.
  const asr = status.models.asr.find((m) => m.id === prefs.asr && m.installed);
  const tts = status.models.tts.find((m) => m.id === prefs.tts && m.installed);
  const recognizer = asr ?? autoRecognizer(status.models.asr, prefs.language);
  const genders = hasGenders(tts);
  const chosenVoice = tts?.voices.includes(prefs.voice)
    ? describeVoice(tts.family, prefs.voice)
    : null;
  const oneVoice = !genders && !tts?.voices.length;

  const genderName = (gender: "female" | "male") => (gender === "female" ? t("Female") : t("Male"));
  const voiceOption = (id: string) => {
    const { name, gender, language } = describeVoice(tts?.family ?? "", id);
    return {
      value: id,
      // "Female 1" for numbered voices, "Emma (Female)" for named ones.
      label: !gender
        ? name
        : language
          ? `${name} (${genderName(gender)})`
          : `${genderName(gender)} ${name}`,
      detail: language ? languageName(language) : undefined,
    };
  };

  return (
    <div className="space-y-2">
      <Group title={t("Reading aloud")}>
        <div className="-mx-2.5">
          <SwitchRow
            label={t("Read replies aloud")}
            hint={
              status.tts
                ? t("Every reply is read to you when it is finished.")
                : t("Choose a voice model below first.")
            }
            checked={readAloud && Boolean(status.tts)}
            disabled={!status.tts}
            onChange={onReadAloud}
          />
        </div>
        <Field
          label={t("Voice model")}
          hint={
            tts
              ? `${t("Speaks: {languages}", {
                  languages: tts.app_languages.map(languageName).join(", "),
                })}. ${t("Another installed model reads the other languages.")}`
              : status.tts
                ? t("Each language of a reply is read by an installed model that speaks it.")
                : t("No model is installed yet. Choose one to download it.")
          }
        >
          <RfSelect
            size="sm"
            className="w-full"
            ariaLabel={t("Voice model")}
            value={tts?.id ?? "Auto"}
            onChange={(value) => pick("tts", value)}
            options={[{ value: "Auto", label: t("Auto") }, ...status.models.tts.map(modelOption)]}
          />
        </Field>
        <Field
          label={t("Voice")}
          hint={
            oneVoice
              ? t("This model has one voice of its own.")
              : chosenVoice?.language
                ? t("Reads {language}. Other languages get a voice of their own.", {
                    language: languageName(chosenVoice.language),
                  })
                : undefined
          }
        >
          <RfSelect
            size="sm"
            className="w-full"
            ariaLabel={t("Voice")}
            value={chosenVoice || prefs.voice === "male" ? prefs.voice : "female"}
            onChange={(value) => set({ voice: value })}
            disabled={oneVoice}
            searchable={(tts?.voices.length ?? 0) > 12}
            options={[
              ...(genders
                ? [
                    { value: "female", label: t("Female") },
                    { value: "male", label: t("Male") },
                  ]
                : [{ value: "female", label: t("Standard voice") }]),
              ...(tts?.voices ?? []).map(voiceOption),
            ]}
          />
        </Field>
        <SliderNumberField
          label={t("Speaking speed")}
          hint={t("1 is the normal speed; higher is faster.")}
          value={prefs.speed}
          min={0.5}
          max={2}
          step={0.05}
          defaultValue={DEFAULT_PREFS.speed}
          onChange={(value) => set({ speed: value })}
        />
        {conversation || listening ? (
          <p className="rf-hint">{t("The next reply uses what you choose here.")}</p>
        ) : speaking ? (
          <button type="button" onClick={onStop} className={`rf-btn-secondary ${BUTTON}`}>
            <Square className="h-3.5 w-3.5 fill-current" />
            {t("Stop reading")}
          </button>
        ) : (
          <button
            type="button"
            disabled={!status.tts}
            onClick={() => onTry(sampleLanguage(tts, prefs.voice, mainLanguage))}
            className={`rf-btn-secondary ${BUTTON}`}
          >
            <Volume2 className="h-4 w-4" />
            {t("Try the voice")}
          </button>
        )}
      </Group>

      <Group title={t("Speaking to Chat")}>
        <Field
          label={t("Speech recognition")}
          hint={
            !recognizer
              ? t("No model is installed yet. Choose one to download it.")
              : !asr
                ? t("Uses the best installed model for your language, usually {name}.", {
                    name: titles[recognizer.id],
                  })
                : asr.auto_language
                  ? t("Finds the spoken language itself, also several in one message.")
                  : t("Understands one language at a time: the one chosen below.")
          }
        >
          <RfSelect
            size="sm"
            className="w-full"
            ariaLabel={t("Speech recognition")}
            value={asr?.id ?? "Auto"}
            onChange={(value) => pick("asr", value)}
            options={[{ value: "Auto", label: t("Auto") }, ...status.models.asr.map(modelOption)]}
          />
        </Field>
        <Field
          label={t("Spoken language")}
          hint={
            prefs.language !== "auto"
              ? t("Chat expects you to speak {language}.", {
                  language: languageName(prefs.language),
                })
              : recognizer && !recognizer.auto_language
                ? t(
                    "{name} cannot find the language itself: it expects {language}, the language of the app.",
                    { name: titles[recognizer.id], language: languageName(mainLanguage) },
                  )
                : t("Speak any language, or mix them.")
          }
        >
          <RfSelect
            size="sm"
            className="w-full"
            ariaLabel={t("Spoken language")}
            value={prefs.language}
            onChange={(value) => set({ language: value })}
            options={[
              { value: "auto", label: t("Auto") },
              ...status.languages.map((code) => ({ value: code, label: languageName(code) })),
            ]}
          />
        </Field>
      </Group>

      <Group title={t("Voice conversation")}>
        <p className="rf-hint">
          {t(
            "Hands-free: speak, then pause to send. The reply is read aloud, then Chat listens again.",
          )}
        </p>
        <button
          type="button"
          disabled={!conversation && !(status.asr && status.tts)}
          onClick={onConversation}
          className={`rf-btn-secondary ${BUTTON}`}
        >
          {conversation ? (
            <Square className="h-3.5 w-3.5 fill-current" />
          ) : (
            <AudioLines className="h-4 w-4" />
          )}
          {conversation ? t("End the conversation") : t("Start a voice conversation (hands-free)")}
        </button>
        {!(status.asr && status.tts) && (
          <p className="rf-hint">
            {t("It needs a voice model and a speech recognition model: choose them above.")}
          </p>
        )}
      </Group>

      <div role="status" className="rf-hint px-1">
        {downloading && t("Downloading {name}…", { name: downloading })}
      </div>
    </div>
  );
}
