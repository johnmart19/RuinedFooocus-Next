import { AlertCircle, ArrowRight, Loader2, RotateCcw } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";
import { revealField } from "@/lib/revealField";
import { ROUTE_FAILED_MESSAGE, routeIssue } from "@/lib/workspaceCapabilities";

/** Beside Automatic: still working out which workflow runs, or could not. */
export function RouteStatus({
  state,
  error,
  onRetry,
  sourceField = "workflowInputs",
}: {
  state?: "pending" | "failed" | "unresolved";
  error?: string;
  onRetry?: () => void;
  sourceField?: string;
}) {
  const { t } = useI18n();
  if (state === "pending") {
    return (
      <div
        role="status"
        className="flex items-center gap-1.5 text-[0.6875rem] text-[var(--rf-text-muted)]"
      >
        <Loader2 className="w-3 h-3 animate-spin" />
        {t("Working out which workflow Automatic runs…")}
      </div>
    );
  }
  if (state === "unresolved") {
    // Answered, but no workflow of the model runs these inputs: why, and the
    // way to the input it needs when that is the reason.
    const issue = routeIssue({ state, reason: error });
    const addLabel =
      sourceField === "inputVideo"
        ? t("Add a source video")
        : sourceField === "inputAudio"
          ? t("Add source audio")
          : t("Add a source image");
    return (
      <div
        role="alert"
        data-rf-field="workflow"
        className="rounded-md border border-[var(--rf-border)] bg-[var(--rf-bg-input)]/40 px-2.5 py-2 text-[0.6875rem] space-y-1"
      >
        <div className="flex items-start gap-1.5 text-[var(--rf-text)]">
          <AlertCircle className="w-3.5 h-3.5 text-[var(--rf-accent)] shrink-0 mt-px" />
          <span>{issue && t(issue.message, issue.vars)}</span>
        </div>
        {issue?.field === "workflowInputs" ? (
          <button
            type="button"
            onClick={() => revealField(sourceField)}
            className="min-h-7 px-2 rounded-md text-[var(--rf-accent)] hover:underline flex items-center gap-1 cursor-pointer focus-visible:outline-2 focus-visible:outline-[var(--rf-accent)]"
          >
            {addLabel}
            <ArrowRight className="w-3 h-3" />
          </button>
        ) : (
          <button
            type="button"
            onClick={() => revealField("workflow")}
            className="min-h-7 px-2 rounded-md text-[var(--rf-accent)] hover:underline flex items-center gap-1 cursor-pointer focus-visible:outline-2 focus-visible:outline-[var(--rf-accent)]"
          >
            {t("Pick a workflow")}
            <ArrowRight className="w-3 h-3" />
          </button>
        )}
      </div>
    );
  }
  if (state === "failed") {
    return (
      <div
        role="alert"
        data-rf-field="workflow"
        className="rounded-md border border-[var(--rf-border)] bg-[var(--rf-bg-input)]/40 px-2.5 py-2 text-[0.6875rem] space-y-1"
      >
        <div className="flex items-start gap-1.5 text-[var(--rf-text)]">
          <AlertCircle className="w-3.5 h-3.5 text-[var(--rf-text-muted)] shrink-0 mt-px" />
          <span>
            {t(ROUTE_FAILED_MESSAGE)}
            {error && <span className="block text-[var(--rf-text-dim)]">{t(error)}</span>}
          </span>
        </div>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="min-h-7 px-2 rounded-md text-[var(--rf-accent)] hover:underline flex items-center gap-1 cursor-pointer focus-visible:outline-2 focus-visible:outline-[var(--rf-accent)]"
          >
            <RotateCcw className="w-3 h-3" />
            {t("Retry")}
          </button>
        )}
      </div>
    );
  }
  return null;
}
