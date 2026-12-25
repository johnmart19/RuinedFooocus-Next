import React, { useEffect, useRef, useState } from "react";
import { Loader2 } from "lucide-react";
import { apiFetch, mediaUrl } from "@/api/client";
import type { GenerationJob, InstalledModelItem } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { useI18n } from "@/i18n/useI18n";
import { counterpart, RUNS, speedChange, type CompareResult } from "@/lib/compareModels";
import { useAppStore } from "@/stores/useAppStore";

const PROMPT = "a red fox sitting on a mossy log in a misty forest, detailed fur, morning light";

const wait = (ms: number) => new Promise((done) => setTimeout(done, ms));

/** Draws the same picture with two models and compares time, GPU memory and result: is a
 * smaller copy worth it on this PC? */
export const ModelCompare: React.FC<{
  model: InstalledModelItem;
  models: InstalledModelItem[];
}> = ({ model, models }) => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const others = models.filter(
    (item) =>
      item.kind === "checkpoints" && item.name !== model.name && item.family === model.family,
  );
  const [picked, setPicked] = useState("");
  const [running, setRunning] = useState("");
  const [results, setResults] = useState<CompareResult[] | null>(null);
  const open = useRef(true);
  useEffect(() => {
    open.current = true;
    return () => {
      open.current = false;
    };
  }, []);

  if (!others.length) return null;
  const other =
    picked ||
    counterpart(
      model.name,
      others.map((item) => item.name),
    ) ||
    others[0].name;

  const titleOf = (name: string) => models.find((item) => item.name === name)?.display_name || name;

  const draw = async (checkpoint: string, seed: number): Promise<CompareResult> => {
    const { job_id } = await apiFetch<{ job_id: number }>("/api/v1/generation/jobs", {
      method: "POST",
      body: JSON.stringify({
        checkpoint,
        prompt: PROMPT,
        seed,
        random_seed: false,
        width: 1024,
        height: 1024,
      }),
    });
    let started = 0;
    for (;;) {
      const reply = await apiFetch<GenerationJob | { job: GenerationJob }>(
        `/api/v1/generation/jobs/${job_id}`,
      );
      const job = "job" in reply ? reply.job : reply;
      // Waiting behind other jobs does not count.
      if (job.status !== "queued" && !started) started = performance.now();
      if (job.status === "completed") {
        const seconds = (performance.now() - started) / 1000;
        const memory = await apiFetch<{ vram?: { rf?: number | null } | null }>(
          "/api/v1/system/resources",
        ).catch(() => null);
        return {
          seconds,
          memory: memory?.vram?.rf ?? null,
          image: job.images[0]?.url || null,
        };
      }
      if (job.status === "failed" || job.status === "cancelled")
        throw new Error(job.error || t("The comparison was stopped."));
      if (!open.current) {
        await apiFetch(`/api/v1/generation/jobs/${job_id}/cancel`, { method: "POST" });
        throw new Error("");
      }
      await wait(100);
    }
  };

  const compare = async () => {
    setResults(null);
    try {
      const found: CompareResult[] = [];
      for (const name of [model.name, other]) {
        setRunning(name);
        // The first run loads the model. Its seed differs, or the second would be reused.
        for (let run = RUNS; run > 1; run--) await draw(name, 1234 + run);
        found.push(await draw(name, 1234));
      }
      if (open.current) setResults(found);
    } catch (err) {
      const message = err instanceof Error ? err.message : t("Failed");
      if (message) pushToast("error", message);
    } finally {
      setRunning("");
    }
  };

  const change = results ? speedChange(results[0].seconds, results[1].seconds) : 0;
  return (
    <CollapsibleSection title={t("Compare on this PC")}>
      <p className="rf-hint">
        {t("Draws the same picture twice with each model and compares time and GPU memory.")}
      </p>
      <RfSelect
        size="sm"
        className="w-full"
        ariaLabel={t("Compare with")}
        value={other}
        disabled={Boolean(running)}
        onChange={(name) => {
          setPicked(name);
          setResults(null);
        }}
        options={others.map((item) => ({
          value: item.name,
          label: item.display_name || item.name,
        }))}
      />
      <button
        type="button"
        disabled={Boolean(running)}
        onClick={() => void compare()}
        className="rf-btn-secondary flex min-h-9 w-full cursor-pointer items-center justify-center gap-1.5 px-3"
      >
        {running && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
        <span className="truncate">
          {running ? t("Drawing with {name}...", { name: titleOf(running) }) : t("Compare")}
        </span>
      </button>
      {results && (
        <>
          <div className="grid grid-cols-2 gap-2">
            {results.map((result, index) => (
              <figure key={index} className="min-w-0 space-y-1">
                {result.image && (
                  <img
                    src={mediaUrl(result.image)}
                    alt={index ? other : model.name}
                    className="w-full rounded-lg"
                  />
                )}
                <figcaption className="text-xs">
                  <div className="truncate" title={index ? other : model.name}>
                    {titleOf(index ? other : model.name)}
                  </div>
                  <div className="text-[var(--rf-text-muted)]">
                    {result.seconds.toFixed(1)} s
                    {result.memory !== null && ` · ${(result.memory / 2 ** 30).toFixed(1)} GB`}
                  </div>
                </figcaption>
              </figure>
            ))}
          </div>
          <p>
            {change > 0
              ? t("The second model is {value}% faster.", { value: change })
              : change < 0
                ? t("The second model is {value}% slower.", { value: -change })
                : t("No measurable speed difference.")}
          </p>
        </>
      )}
    </CollapsibleSection>
  );
};
