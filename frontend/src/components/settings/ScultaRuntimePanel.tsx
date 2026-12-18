import { Box, Download, Loader2, RefreshCw } from "lucide-react";

import { useI18n } from "@/i18n/useI18n";
import { useScultaRuntime } from "@/lib/sculta";

/** Install or update Sculta, the mesh engine behind 3D → Process's mesh tools.
 * ``compact`` is the Editor's prompt when a chosen tool needs it. */
export function ScultaRuntimePanel({
  compact = false,
  onInstalled,
}: {
  compact?: boolean;
  onInstalled?: () => void;
}) {
  const { t } = useI18n();
  const { state, error, installing, install } = useScultaRuntime(onInstalled);
  const phase = state?.install.phase ?? "idle";
  const done = state?.install.done ?? 0;
  const total = state?.install.total ?? 0;
  const percent = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
  const failure = error || (phase === "failed" ? state?.install.error : null);
  const phaseLabel =
    phase === "checking"
      ? t("Checking the latest release...")
      : phase === "downloading"
        ? t("Downloading and verifying...")
        : t("Unpacking...");

  if (state && !state.available) {
    return compact ? null : (
      <div className="rf-panel rounded-xl p-5 space-y-2" data-section="sculta">
        <h2 className="text-sm font-semibold flex items-center gap-2">
          <Box className="w-4 h-4" />
          {t("Sculta mesh tools")}
        </h2>
        <p className="text-[var(--rf-text-muted)]">
          {t("Sculta publishes no build for this operating system.")}
        </p>
      </div>
    );
  }

  const button = (
    <button
      type="button"
      disabled={installing || !state}
      onClick={() => void install()}
      className={`${state?.runtime ? "rf-btn-secondary" : "rf-btn-primary"} px-3 py-1.5 text-xs inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50`}
    >
      {installing ? (
        <Loader2 className="w-3.5 h-3.5 animate-spin" />
      ) : state?.runtime ? (
        <RefreshCw className="w-3.5 h-3.5" />
      ) : (
        <Download className="w-3.5 h-3.5" />
      )}
      {state?.runtime ? t("Update Sculta") : t("Install Sculta")}
    </button>
  );

  const progress = installing && (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-[0.6875rem] text-[var(--rf-text-muted)]">
        <span>{phaseLabel}</span>
        {total > 0 && <span className="font-mono">{percent}%</span>}
      </div>
      <div className="w-full h-1.5 rounded-full bg-[var(--rf-bg-input)] overflow-hidden">
        <div
          className="h-full bg-[var(--rf-accent)] transition-all duration-200"
          style={{ width: `${Math.max(percent, 5)}%` }}
        />
      </div>
    </div>
  );

  const failed = failure && (
    <p className="text-[0.6875rem] text-[var(--rf-danger)] whitespace-pre-wrap break-words">
      {failure}
    </p>
  );

  if (compact) {
    return (
      <div className="rounded-lg border border-[var(--rf-border)] bg-[var(--rf-bg-input)] p-2.5 space-y-2 text-xs">
        <p className="text-[var(--rf-text-muted)]">
          {t(
            "This tool needs Sculta, a 5 MB mesh engine that runs on the CPU. Install it from its GitHub release now?",
          )}
        </p>
        {button}
        {progress}
        {failed}
      </div>
    );
  }

  return (
    <div className="rf-panel rounded-xl p-5 space-y-3" data-section="sculta">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold flex items-center gap-2">
            <Box className="w-4 h-4" />
            {t("Sculta mesh tools")}
          </h2>
          <div className="text-[0.6875rem] text-[var(--rf-text-dim)]">
            {t(
              "Decimate, unwrap, inspect, render and export 3D results as STEP or 3MF in 3D → Process & Texture. Runs on the CPU.",
            )}
          </div>
        </div>
        {button}
      </div>
      <div className="text-[0.6875rem] text-[var(--rf-text-muted)]">
        {state?.runtime
          ? t("Installed: Sculta {version}", { version: state.runtime.tag }) +
            (state.latest
              ? " · " +
                (state.latest === state.runtime.tag
                  ? t("Up to date")
                  : t("Update available: {tag}", { tag: state.latest }))
              : "")
          : t("Not installed.")}{" "}
        {state && (
          <a
            href={state.repository}
            target="_blank"
            rel="noreferrer"
            className="underline hover:text-[var(--rf-text)]"
          >
            {t("Sculta on GitHub ({license})", { license: state.license })}
          </a>
        )}
      </div>
      {progress}
      {failed}
    </div>
  );
}
