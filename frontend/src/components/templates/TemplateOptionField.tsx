import { useId } from "react";
import { Info } from "lucide-react";
import { mediaUrl } from "@/api/client";
import { RfSelect } from "@/components/RfSelect";
import { DataFileField } from "@/components/templates/DataFileField";
import { ColorsField } from "@/components/templates/StructuredFields";
import { StructuredSummary } from "@/components/templates/VisualEditor";
import { MediaDropZone } from "@/components/ui/MediaDropZone";
import { SliderNumberField } from "@/components/ui/SliderNumberField";
import { useI18n } from "@/i18n/useI18n";
import { LANGUAGE_OPTIONS, languageChoices, languageLabel, languageValue } from "@/lib/languages";
import { onOffChoice } from "@/lib/onOffChoice";
import { useAppStore } from "@/stores/useAppStore";
import { optionProblem } from "@/lib/workspaceCapabilities";
import { plainText, readableInfo } from "@/lib/optionInfo";

/** One option of a ComfyUI template (a widget the template or a model node exposes). */
export interface TemplateOptionLike {
  name: string;
  label: string;
  kind:
    | "BOOLEAN"
    | "INT"
    | "FLOAT"
    | "STRING"
    | "COMBO"
    | "COLOR"
    | "FILE"
    | "BOX"
    | "BOXES"
    | "CURVE"
    | "COLORS"
    | "SPEAKERS"
    | "VOICE_PAIRS";
  /** Box layouts: the node's pixel grid. */
  canvas?: { width: number; height: number } | null;
  /** Crop regions: the area a template's crops span together (shown, not a limit). */
  extent?: { width: number; height: number } | null;
  default?: unknown;
  /** The model needs this value (audio.cpp's required options). */
  required?: boolean;
  /** FILE options: the media the server reads (audio/*, video/*, image/*), or a data
   * file's extensions (.npy,.safetensors). */
  accept?: string;
  /** FILE options: "media" (an upload with a preview) or "data" (a checked data file). */
  purpose?: string;
  /** Data files: the upload URL that checks the file for this option. */
  upload?: string;
  /** Several files (a path list). */
  list?: boolean;
  /** SPEAKERS: how the text names speaker {n} ("[S{n}]", "Speaker {n}:"). */
  speaker_tag?: string;
  /** SPEAKERS: the most speakers the model takes. */
  max_items?: number;
  /** SPEAKERS, VOICE_PAIRS: preset voices ("preset:af_heart") spoken by Kokoro. */
  presets?: Array<{ value: string; label: string }>;
  /** Readable names for choices (a voice id's name), keyed by choice. */
  choice_labels?: Record<string, string>;
  /** Text options: values to offer (a family's language codes); others allowed. */
  suggestions?: string[];
  /** False: the model needs the language named, so "Auto" would be a wrong promise. */
  finds_language?: boolean;
  min?: number | null;
  max?: number | null;
  /** The value must be greater than min, not equal to it. */
  exclusive_min?: boolean;
  step?: number | null;
  /** Text, or numbers too in a mixed combo ("auto", 8, 10): sent back as text. */
  choices?: Array<string | number>;
  info?: string | null;
  multiline?: boolean;
}

/** Speaker n's tag in the text: "[S{n}]", "Speaker {n}:" (from 1) or "<|speaker:{i}|>" (from 0). */
function speakerTag(format: string | undefined, n: number): string {
  return (format || "Speaker {n}:").replace("{n}", String(n)).replace("{i}", String(n - 1));
}

/** One speaker's voice: an uploaded recording, or a preset voice made by Kokoro. */
function SpeakerVoice({
  label,
  accept,
  presets,
  value,
  onChange,
}: {
  label: string;
  accept: string;
  presets?: Array<{ value: string; label: string }>;
  value: string;
  onChange: (next: string) => void;
}) {
  const { t } = useI18n();
  const preset = value.startsWith("preset:") ? presets?.find((p) => p.value === value) : null;
  if (value.startsWith("preset:")) {
    return (
      <div className="space-y-1">
        <span className="rf-label">{t(label)}</span>
        <div className="flex items-center justify-between gap-2 rounded-lg border border-[var(--rf-border)] bg-[var(--rf-bg-input)] px-2.5 py-1.5">
          <span className="truncate">{preset?.label || value.slice("preset:".length)}</span>
          <button
            type="button"
            onClick={() => onChange("")}
            aria-label={t("Clear")}
            className="rf-btn-ghost grid h-6 w-6 shrink-0 cursor-pointer place-items-center"
          >
            ×
          </button>
        </div>
      </div>
    );
  }
  return (
    <div className="space-y-1">
      <MediaDropZone
        kind="audio"
        label={label}
        accept={accept}
        value={
          value ? { path: value, url: mediaUrl(value), filename: value.split(/[\\/]/).pop() } : null
        }
        onChange={(next) => onChange(next ? next.path : "")}
      />
      {presets?.length ? (
        <RfSelect
          size="sm"
          ariaLabel={t("Or a preset voice...")}
          value=""
          searchable
          placeholder={t("Or a preset voice...")}
          onChange={(next) => next && onChange(next)}
          options={presets.map((p) => ({ value: p.value, label: p.label }))}
          className="w-full"
        />
      ) : null}
    </div>
  );
}

/** "Speaker 2 · [S2]"; a tag that already says "Speaker 2:" is not repeated. */
function speakerLabel(speaker: string, format: string | undefined, n: number): string {
  const tag = speakerTag(format, n);
  return /^speaker\s/i.test(tag) ? `${speaker} ${n}` : `${speaker} ${n} · ${tag}`;
}

/** A choice written like code as words: "surface net" → "Surface net", "img_to_img" → "Img to
 * img". Names people look up (samplers, codecs, adapters, short forms such as udf) stay as they are. */
function choiceWords(option: string, choice: string): string {
  if (/sampler|scheduler|dtype|codec|lora/i.test(option)) return choice;
  if (!/^[a-z]+(?:[ _][a-z]+)*$/.test(choice)) return choice;
  if (choice.length < 4 && !["on", "off", "low", "max", "min"].includes(choice)) return choice;
  const words = choice.replace(/_/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/** "Node: setting" with the node dimmed; each part in the user's language. */
function formatLabel(name: string, t: (text: string) => string) {
  const label = plainText(name);
  const colonIdx = label.indexOf(": ");
  if (colonIdx > 0 && colonIdx < label.length - 2) {
    return (
      <>
        <span className="text-[var(--rf-text-dim)]">{t(label.slice(0, colonIdx))}: </span>
        <span>{t(label.slice(colonIdx + 2))}</span>
      </>
    );
  }
  return t(label);
}

/** The control for a template option, shaped by ComfyUI's widget schema. */
export function TemplateOptionField({
  option,
  value,
  onChange,
  source,
}: {
  option: TemplateOptionLike;
  value: unknown;
  onChange: (value: unknown) => void;
  /** The source image structured editors draw crops on, when known. */
  source?: string | null;
}) {
  const { t } = useI18n();
  const locale = useAppStore((s) => s.locale);
  const listId = useId();
  const fieldId = useId();
  const problem = optionProblem(option, value);
  const isLanguage = LANGUAGE_OPTIONS.has(option.name);
  const choiceLabel = (choice: string) =>
    (option.choice_labels?.[choice] && t(option.choice_labels[choice])) ||
    (isLanguage ? languageLabel(choice, locale) : choiceWords(option.name, choice));
  // One readable line; the spec's full wording (command-line notes, rules the
  // control already enforces) stays in the tooltip.
  // RF's own descriptions (OPTION_HELP) are translated; a template author's
  // tooltip has no catalogue entry and stays as written.
  const original = readableInfo(option.info ? t(option.info) : option.info);
  const plain = plainText(original.short);
  const described =
    plain === original.short
      ? original
      : { short: t(plain), full: original.full ?? original.short };
  const more = described.full && (
    <span title={described.full}>
      <Info
        className="inline w-3 h-3 ml-1 -mt-px opacity-70 cursor-help"
        aria-label={described.full}
      />
    </span>
  );
  // Without a line of its own the note stands at the name.
  const atName = described.short ? null : more;
  const info = (
    <>
      {described.short ? (
        <div className="rf-hint">
          {described.short}
          {more}
        </div>
      ) : null}
      {problem ? (
        <div role="alert" className="text-xs text-[var(--rf-danger)]">
          {t(problem.message, problem.vars)}
        </div>
      ) : null}
    </>
  );

  if (option.kind === "BOOLEAN") {
    return (
      <label className="flex items-start gap-2 text-[0.8125rem] cursor-pointer">
        <input
          type="checkbox"
          checked={Boolean(value)}
          onChange={(e) => onChange(e.target.checked)}
          className="mt-0.5"
        />
        <div>
          <div>
            {formatLabel(option.label, t)}
            {atName}
          </div>
          {info}
        </div>
      </label>
    );
  }

  const label = (
    <label htmlFor={fieldId} className="rf-label block">
      {formatLabel(option.label, t)}
      {option.required && <span className="text-[var(--rf-accent-text)]"> *</span>}
      {atName}
    </label>
  );

  if (option.kind === "FILE" && (option.purpose === "data" || !option.accept)) {
    // A data file, never shown as a picture.
    return (
      <div className="space-y-1.5 text-xs">
        <DataFileField
          label={formatLabel(option.label, t)}
          required={option.required}
          accept={option.accept || ""}
          upload={option.upload || "/api/v1/media/upload"}
          multiple={option.list}
          value={value}
          onChange={onChange}
        />
        {info}
      </div>
    );
  }

  if (option.kind === "SPEAKERS") {
    // One recording per speaker, in speaker order, sent comma separated; an empty
    // slot is a speaker the model invents instead of cloning.
    const slots = typeof value === "string" && value ? value.split(",") : ["", ""];
    const max = option.max_items ?? 4;
    const save = (next: string[]) =>
      onChange(next.some((slot) => slot) ? next.join(",") : undefined);
    return (
      <div className="space-y-1.5 text-xs">
        {label}
        {slots.map((slot, index) => (
          <SpeakerVoice
            key={index}
            label={speakerLabel(t("Speaker"), option.speaker_tag, index + 1)}
            accept={option.accept || "audio/*"}
            presets={option.presets}
            value={slot}
            onChange={(next) => {
              const copy = [...slots];
              copy[index] = next;
              save(copy);
            }}
          />
        ))}
        <div className="flex gap-1.5">
          {slots.length < max && (
            <button
              type="button"
              onClick={() => onChange([...slots, ""].join(","))}
              className="rf-btn-secondary min-h-7 px-2.5 text-xs cursor-pointer"
            >
              {t("Add speaker")}
            </button>
          )}
          {slots.length > 1 && (
            <button
              type="button"
              onClick={() => save(slots.slice(0, -1))}
              className="rf-btn-secondary min-h-7 px-2.5 text-xs cursor-pointer"
            >
              {t("Remove last speaker")}
            </button>
          )}
        </div>
        <p className="rf-hint">{t("Leave a speaker empty to let the model invent that voice.")}</p>
        {info}
      </div>
    );
  }

  if (option.kind === "VOICE_PAIRS") {
    // Fish Audio S2: per speaker a recording and its transcript, sent as JSON; the
    // text's <|speaker:0|> tags follow this order.
    let pairs: Array<{ audio: string; text: string }> = [];
    try {
      const parsed = typeof value === "string" && value ? JSON.parse(value) : [];
      if (Array.isArray(parsed)) pairs = parsed;
    } catch {
      pairs = [];
    }
    if (!pairs.length) pairs = [{ audio: "", text: "" }];
    const max = option.max_items ?? 4;
    const save = (next: Array<{ audio: string; text: string }>) =>
      onChange(next.some((pair) => pair.audio) ? JSON.stringify(next) : undefined);
    const keep = (next: Array<{ audio: string; text: string }>) => onChange(JSON.stringify(next));
    return (
      <div className="space-y-2 text-xs">
        {label}
        {pairs.map((pair, index) => (
          <div key={index} className="space-y-1 rounded-lg border border-[var(--rf-border)] p-2">
            <SpeakerVoice
              label={speakerLabel(t("Speaker"), option.speaker_tag, index + 1)}
              accept={option.accept || "audio/*"}
              presets={option.presets}
              value={pair.audio}
              onChange={(next) => {
                const copy = pairs.map((item) => ({ ...item }));
                copy[index].audio = next;
                save(copy);
              }}
            />
            {!pair.audio.startsWith("preset:") && (
              <input
                type="text"
                value={pair.text}
                placeholder={t("What this recording says")}
                onChange={(e) => {
                  const copy = pairs.map((item) => ({ ...item }));
                  copy[index].text = e.target.value;
                  keep(copy);
                }}
                className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem]"
              />
            )}
          </div>
        ))}
        <div className="flex gap-1.5">
          {pairs.length < max && (
            <button
              type="button"
              onClick={() => keep([...pairs, { audio: "", text: "" }])}
              className="rf-btn-secondary min-h-7 px-2.5 text-xs cursor-pointer"
            >
              {t("Add speaker")}
            </button>
          )}
          {pairs.length > 1 && (
            <button
              type="button"
              onClick={() => save(pairs.slice(0, -1))}
              className="rf-btn-secondary min-h-7 px-2.5 text-xs cursor-pointer"
            >
              {t("Remove last speaker")}
            </button>
          )}
        </div>
        {info}
      </div>
    );
  }

  if (option.kind === "FILE") {
    // A media file the engine reads from disk: uploaded, then sent as its server path.
    const accept = option.accept || "";
    const kind = accept.startsWith("video")
      ? "video"
      : accept.startsWith("audio")
        ? "audio"
        : "image";
    const path = typeof value === "string" ? value : "";
    return (
      <div className="space-y-1.5 text-xs">
        <MediaDropZone
          kind={kind}
          label={t(option.label)}
          accept={accept || "*/*"}
          required={option.required}
          value={path ? { path, url: mediaUrl(path), filename: path.split(/[\\/]/).pop() } : null}
          onChange={(next) => onChange(next ? next.path : undefined)}
        />
        {info}
      </div>
    );
  }

  if (
    option.kind === "BOX" ||
    option.kind === "BOXES" ||
    option.kind === "CURVE" ||
    option.kind === "COLORS"
  ) {
    if (option.kind === "COLORS") {
      return (
        <div className="space-y-1.5 text-xs">
          {label}
          <ColorsField
            value={value}
            fallback={option.default}
            label={t(option.label)}
            onChange={onChange}
          />
          {info}
        </div>
      );
    }
    // A crop, a layout or a curve on its own: a summary that opens the editor.
    const kind = option.kind === "BOX" ? "crops" : option.kind === "BOXES" ? "layout" : "curves";
    return (
      <div className="space-y-1.5 text-xs">
        <StructuredSummary
          group={{ kind, label: option.label, options: [option] }}
          values={{ [option.name]: value === option.default ? undefined : value }}
          source={source}
          onChange={(next) => onChange(next[option.name])}
        />
        {info}
      </div>
    );
  }

  if (option.kind === "COLOR") {
    const hex = /^#[0-9a-f]{6}$/i.test(String(value ?? ""))
      ? String(value)
      : String(option.default);
    return (
      <div className="space-y-1.5 text-xs">
        {label}
        <div className="flex items-center gap-2">
          <input
            id={fieldId}
            type="color"
            value={hex}
            aria-label={t(option.label)}
            onChange={(e) => onChange(e.target.value)}
            className="h-8 w-10 rounded border border-[var(--rf-border)] bg-transparent cursor-pointer"
          />
          <span className="font-mono text-[var(--rf-text-muted)]">{hex}</span>
        </div>
        {info}
      </div>
    );
  }

  const onOff = option.kind === "COMBO" ? onOffChoice(option.choices) : null;
  if (onOff && option.default !== undefined && option.default !== null) {
    return (
      <label className="flex items-start gap-2 text-[0.8125rem] cursor-pointer">
        <input
          type="checkbox"
          checked={String(value ?? option.default) === onOff.on}
          onChange={(e) => onChange(e.target.checked ? onOff.on : onOff.off)}
          className="mt-0.5"
        />
        <div>
          <div>
            {formatLabel(option.label, t)}
            {onOff.plain ? "" : `: ${choiceLabel(onOff.on)}`}
            {atName}
          </div>
          {info}
        </div>
      </label>
    );
  }

  if (option.kind === "COMBO") {
    return (
      <div className="space-y-1.5 text-xs">
        {label}
        <RfSelect
          id={fieldId}
          size="sm"
          value={String(value ?? "")}
          // No default (the engine decides): "Auto" sends nothing, like numbers.
          onChange={(next) => onChange(next === "" ? undefined : next)}
          options={[
            ...(option.default === undefined || option.default === null
              ? [{ value: "", label: t("Auto") }]
              : []),
            ...(option.choices || []).map((choice) => ({
              value: String(choice),
              label: choiceLabel(String(choice)),
            })),
          ]}
          searchable={(option.choices || []).length > 8}
          className="w-full"
        />
        {info}
      </div>
    );
  }

  if (
    (option.kind === "INT" || option.kind === "FLOAT") &&
    (value === undefined || value === null || value === "") &&
    (option.default === undefined || option.default === null)
  ) {
    // No value and no default: the engine decides. Empty, not a misleading 0.
    return (
      <div className="space-y-1.5 text-xs">
        {label}
        <input
          id={fieldId}
          type="number"
          placeholder={t("Auto")}
          min={option.min ?? undefined}
          max={option.max ?? undefined}
          step={option.step ?? (option.kind === "INT" ? 1 : 0.01)}
          onChange={(e) => onChange(e.target.value === "" ? undefined : Number(e.target.value))}
          className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem]"
        />
        {info}
      </div>
    );
  }

  if (option.kind === "INT" || option.kind === "FLOAT") {
    const numVal = Number(value ?? option.default ?? 0);
    const defVal = typeof option.default === "number" ? option.default : undefined;
    return (
      <div className="space-y-1.5 text-xs">
        <SliderNumberField
          label={t(plainText(option.label))}
          value={Number.isFinite(numVal) ? numVal : 0}
          min={option.min}
          max={option.max}
          step={option.step ?? (option.kind === "INT" ? 1 : 0.01)}
          defaultValue={defVal}
          hint={described.full || described.short || undefined}
          onChange={(next) => onChange(next)}
        />
        {info}
      </div>
    );
  }

  return (
    <div className="space-y-1.5 text-xs">
      {label}
      {isLanguage && option.suggestions?.length && !option.multiline ? (
        // The model's own languages by name; Auto lets the model decide.
        <RfSelect
          id={fieldId}
          size="sm"
          value={languageValue(option, value)}
          onChange={(next) => onChange(next === "" ? undefined : next)}
          options={languageChoices(option, t("Auto"), choiceLabel)}
          className="w-full"
        />
      ) : option.multiline ? (
        <textarea
          id={fieldId}
          // Lyrics get room for verses and section tags.
          rows={/lyrics/i.test(option.name) ? 10 : 4}
          value={String(value ?? "")}
          onChange={(e) => onChange(e.target.value)}
          className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem] resize-y"
        />
      ) : (
        <>
          <input
            id={fieldId}
            type="text"
            value={String(value ?? "")}
            list={option.suggestions?.length ? listId : undefined}
            placeholder={option.suggestions?.length ? t("Auto") : undefined}
            onChange={(e) => onChange(e.target.value === "" ? undefined : e.target.value)}
            className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem]"
          />
          {option.suggestions?.length ? (
            <datalist id={listId}>
              {option.suggestions.map((code) => (
                <option key={code} value={code} label={choiceLabel(code)} />
              ))}
            </datalist>
          ) : null}
        </>
      )}
      {info}
    </div>
  );
}
