import { Box, Download, Loader2, RefreshCw } from "lucide-react";

import { SettingGroup, SettingRow } from "@/components/settings/SettingRow";
import { Badge } from "@/components/ui/Badge";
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
      <SettingGroup title={t("Sculta mesh tools")} icon={Box} section="sculta">
        <p className="rf-hint py-3">{t("Sculta publishes no build for this operating system.")}</p>
      </SettingGroup>
    );
  }

  const button = (
    <button
      type="button"
      disabled={installing || !state}
      onClick={() => void install()}
      className={`${compact && !state?.runtime ? "rf-btn-primary" : "rf-btn-secondary"} inline-flex h-8 cursor-pointer items-center gap-1.5 px-3 text-[13px]`}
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
      <div className="flex items-center justify-between text-xs text-[var(--rf-text-muted)]">
        <span>{phaseLabel}</span>
        {total > 0 && <span className="tabular-nums">{percent}%</span>}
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
    <p className="text-xs text-[var(--rf-danger)] whitespace-pre-wrap break-words">{failure}</p>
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
    <SettingGroup title={t("Sculta mesh tools")} icon={Box} section="sculta">
      <SettingRow
        fit
        field="sculta"
        label={
          state?.runtime
            ? t("Installed: Sculta {version}", { version: state.runtime.tag })
            : t("Not installed.")
        }
        aside={
          state?.runtime && state.latest ? (
            <Badge tone={state.latest === state.runtime.tag ? "neutral" : "accent"}>
              {state.latest === state.runtime.tag
                ? t("Up to date")
                : t("Update available: {tag}", { tag: state.latest })}
            </Badge>
          ) : null
        }
        hint={
          <>
            {t(
              "Decimate, unwrap, inspect, render and export 3D results as STEP or 3MF in 3D → Process & Texture. Runs on the CPU.",
            )}{" "}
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
          </>
        }
      >
        {button}
      </SettingRow>
      {(progress || failed) && (
        <div className="space-y-2 py-3">
          {progress}
          {failed}
        </div>
      )}
    </SettingGroup>
  );
}
