import React, { useEffect, useState } from "react";
import { Upload } from "lucide-react";
import { apiFetch, uploadMedia } from "@/api/client";
import { RfSelect } from "@/components/RfSelect";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { useI18n } from "@/i18n/useI18n";
import { formatSize } from "@/lib/formatSize";
import { useAppStore } from "@/stores/useAppStore";

interface CaptionOptions {
  engines: Array<{ value: string; label: string }>;
  styles: Array<{ value: string; label: string }>;
  targets: Array<{ value: string; label: string; families: string[]; style: string }>;
  vision_models: Array<{ value: string; label: string }>;
  /** Engines not on this PC yet: what their first use downloads (null: not known). */
  downloads: Record<string, number | null>;
}

/** Engines that can name the character with the anime tagger. */
const NAMES_CHARACTERS = ["auto", "vlm", "florence", "florence-large"];

/** Turns a picture into a prompt: Danbooru tags with the character's name, or prose. */
export const ImageToPromptPanel: React.FC<{
  prompt: string;
  onPrompt: (next: string) => void;
  /** The family of the model chosen in Create: what the prompt is written for by default. */
  family?: string | null;
  /** Server path of the picture on the stage, to describe without an upload. */
  shownImage?: string;
  visionModelInstalled?: boolean | null;
}> = ({ prompt, onPrompt, family, shownImage, visionModelInstalled }) => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [options, setOptions] = useState<CaptionOptions | null>(null);
  const [engine, setEngine] = useState("auto");
  // "" follows Create's model, and the style that model reads best.
  const [chosenTarget, setChosenTarget] = useState("");
  const [chosenStyle, setChosenStyle] = useState("");
  const [visionModel, setVisionModel] = useState("Auto");
  const [detail, setDetail] = useState("standard");
  const [names, setNames] = useState(true);
  const [extra, setExtra] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState("");
  const [seconds, setSeconds] = useState(0);
  /** The model this caption downloads first. */
  const [loading, setLoading] = useState<{ name: string; percent: number } | null>(null);

  useEffect(() => {
    if (!busy) return;
    const started = Date.now();
    let live = true;
    const timer = window.setInterval(() => {
      setSeconds(Math.round((Date.now() - started) / 1000));
      apiFetch<{ download: typeof loading }>("/api/v1/prompting/caption-download")
        .then((now) => {
          if (live) setLoading(now.download);
        })
        .catch(() => {});
    }, 1000);
    return () => {
      live = false;
      window.clearInterval(timer);
      setLoading(null);
    };
  }, [busy]);

  // Again after each picture: its model is downloaded now.
  useEffect(() => {
    if (busy) return;
    let live = true;
    apiFetch<CaptionOptions>("/api/v1/prompting/caption-options")
      .then((found) => {
        if (live) setOptions(found);
      })
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [busy]);

  const targets = options?.targets ?? [];
  const current = targets.find((item) =>
    item.families.some((part) => (family ?? "").toLowerCase().includes(part)),
  );
  const target = targets.find((item) => item.value === (chosenTarget || current?.value));
  const style = chosenStyle || target?.style || "tags";

  const describe = async (picture: File | string) => {
    setSeconds(0);
    setBusy(true);
    try {
      const path = typeof picture === "string" ? picture : (await uploadMedia(picture)).path;
      const res = await apiFetch<{ caption: string; stopped?: boolean }>(
        "/api/v1/prompting/caption",
        {
          method: "POST",
          body: JSON.stringify({
            image_path: path,
            engine,
            style,
            vision_model: visionModel,
            detail,
            anime_tagger: names,
            extra_instructions: extra,
            target: target?.value ?? "",
          }),
        },
      );
      if (!res.stopped) setResult(res.caption);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Caption failed"));
    } finally {
      setBusy(false);
    }
  };

  const usesVision = engine === "auto" || engine === "vlm";
  // Auto without a vision model describes with Florence-2; the names come from the tagger.
  const describes = engine === "auto" && !options?.vision_models.length ? "florence" : engine;
  const naming = names && NAMES_CHARACTERS.includes(engine) ? ["anime"] : [];
  const downloads = [describes, ...naming].filter((key) => key in (options?.downloads ?? {}));
  const downloadBytes = downloads.reduce((sum, key) => sum + (options?.downloads[key] ?? 0), 0);
  return (
    <CollapsibleSection title={t("Image to prompt")}>
      <label className="block space-y-1">
        <span className="rf-label">{t("Write for")}</span>
        <RfSelect
          size="sm"
          value={chosenTarget}
          onChange={(next) => {
            setChosenTarget(next);
            setChosenStyle("");
          }}
          options={[
            {
              value: "",
              label: current
                ? t("The model chosen in Images ({name})", { name: current.label })
                : t("The model chosen in Images"),
            },
            ...targets.map(({ value, label }) => ({ value, label })),
          ]}
          className="w-full"
        />
      </label>
      <label className="block space-y-1">
        <span className="rf-label">{t("Prompt style")}</span>
        <RfSelect
          size="sm"
          value={style}
          onChange={setChosenStyle}
          options={options?.styles ?? [{ value: "tags", label: "Tags (Anime / Booru)" }]}
          className="w-full"
        />
      </label>
      <CollapsibleSection
        title={t("More options")}
        subtitle={
          engine === "auto"
            ? undefined
            : t(options?.engines.find((item) => item.value === engine)?.label ?? engine)
        }
        badgeCount={
          [engine !== "auto", visionModel !== "Auto", detail !== "standard", extra.trim()].filter(
            Boolean,
          ).length
        }
      >
        <label className="block space-y-1">
          <span className="rf-label">{t("Engine")}</span>
          <RfSelect
            size="sm"
            value={engine}
            onChange={setEngine}
            options={options?.engines ?? [{ value: "auto", label: "Auto" }]}
            className="w-full"
          />
        </label>
        {usesVision && (options?.vision_models.length ?? 0) > 1 && (
          <label className="block space-y-1">
            <span className="rf-label">{t("Vision model")}</span>
            <RfSelect
              size="sm"
              value={visionModel}
              onChange={setVisionModel}
              options={[
                { value: "Auto", label: t("Auto (best installed)") },
                ...(options?.vision_models ?? []),
              ]}
              className="w-full"
            />
          </label>
        )}
        {usesVision && visionModelInstalled !== false && (
          <label className="block space-y-1">
            <span className="rf-label">{t("Vision detail")}</span>
            <RfSelect
              size="sm"
              value={detail}
              onChange={setDetail}
              options={[
                { value: "standard", label: t("Standard (1024 px)") },
                { value: "high", label: t("High detail (2048 px)") },
              ]}
              className="w-full"
            />
          </label>
        )}
        {usesVision && (
          <input
            type="text"
            value={extra}
            onChange={(event) => setExtra(event.target.value)}
            aria-label={t("Extra instructions (optional)")}
            placeholder={t("e.g. Focus on outfit, pose, and lighting; ignore background")}
            className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem]"
          />
        )}
      </CollapsibleSection>
      {engine === "vlm" && visionModelInstalled === false && (
        <p className="rf-hint">
          {t("This needs a local vision chat model, and none is installed yet.")}{" "}
          <button
            type="button"
            onClick={() => useAppStore.getState().openModels("chat", true)}
            className="text-[var(--rf-accent-text)] hover:underline cursor-pointer"
          >
            {t("Find a model")}
          </button>
        </p>
      )}
      {NAMES_CHARACTERS.includes(engine) && (
        <label className="flex items-start gap-2 cursor-pointer">
          <input
            type="checkbox"
            checked={names}
            onChange={(event) => setNames(event.target.checked)}
            className="mt-0.5"
          />
          <span>
            {t("Recognize anime characters")}
            <span className="rf-hint block">{t("Names the character and series.")}</span>
          </span>
        </label>
      )}
      {downloads.length > 0 && (
        <p className="rf-hint">
          {downloadBytes > 0
            ? t("The first time, this downloads up to {size}.", { size: formatSize(downloadBytes) })
            : t("The first time, this downloads a model.")}
        </p>
      )}
      {busy && loading && (
        <div className="flex items-center gap-2 text-xs text-[var(--rf-text-muted)]">
          <p role="status" className="min-w-0 flex-1">
            {t("Downloading {name}: {percent}%", loading)}
          </p>
          <button
            type="button"
            onClick={() =>
              void apiFetch("/api/v1/prompting/caption-download/stop", { method: "POST" }).catch(
                () => {},
              )
            }
            className="rf-btn-secondary min-h-8 px-2.5 py-1 text-[0.8125rem] cursor-pointer"
          >
            {t("Stop")}
          </button>
        </div>
      )}
      {busy && !loading && (
        <p role="status" className="text-xs text-[var(--rf-text-muted)]">
          {t("Reading the picture: {n} s.", { n: seconds })}
          {usesVision && seconds > 5 && (
            <>
              {" "}
              {t(
                "A large vision model can take a minute, most of it loading. A smaller one under Vision model is quicker.",
              )}
            </>
          )}
        </p>
      )}
      {shownImage && !busy && (
        <button
          type="button"
          onClick={() => void describe(shownImage)}
          className="rf-btn-secondary min-h-8 w-full py-1 text-[0.8125rem] cursor-pointer"
        >
          {t("Describe the current image")}
        </button>
      )}
      <label
        className={`relative focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[var(--rf-accent)] rf-btn-secondary min-h-8 w-full py-1 text-[0.8125rem] flex items-center justify-center gap-1.5 ${busy ? "opacity-60" : "cursor-pointer"}`}
      >
        <Upload className="w-3.5 h-3.5" />
        <span>{busy ? t("Loading...") : t("Choose a picture")}</span>
        <input
          type="file"
          accept="image/*"
          disabled={busy}
          className="sr-only"
          onChange={(event) => {
            const picked = event.target.files?.[0];
            event.target.value = "";
            if (!picked) return;
            setFile(picked);
            void describe(picked);
          }}
        />
      </label>
      {file && !busy && (
        <button
          type="button"
          onClick={() => void describe(file)}
          className="rf-btn-secondary min-h-8 w-full py-1 text-[0.8125rem] cursor-pointer truncate px-2"
        >
          {t("Describe image")}: {file.name}
        </button>
      )}
      {result && (
        <div className="space-y-1.5">
          <textarea
            value={result}
            onChange={(event) => setResult(event.target.value)}
            rows={5}
            aria-label={t("Generated prompt")}
            className="rf-input w-full p-2 text-xs"
          />
          <div className="flex gap-3">
            <button
              type="button"
              onClick={() => onPrompt(result)}
              className="text-[var(--rf-accent-text)] hover:underline cursor-pointer"
            >
              {t("Apply to prompt")}
            </button>
            {prompt.trim() && (
              <button
                type="button"
                onClick={() => onPrompt(`${prompt.trim()}, ${result}`)}
                className="text-[var(--rf-accent-text)] hover:underline cursor-pointer"
              >
                {t("Append to prompt")}
              </button>
            )}
          </div>
        </div>
      )}
    </CollapsibleSection>
  );
};
