import type { ReactNode } from "react";
import { CircleAlert, Loader2, SearchX, WifiOff } from "lucide-react";
import { EmptyState } from "@/components/ui/EmptyState";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

/** Why a list of models is empty: still loading, offline, failed or nothing found. */
export function ListState({
  loading,
  error,
  needsOnline = false,
  onRetry,
  children,
}: {
  loading: boolean;
  error?: string | null;
  /** The list comes from the internet. */
  needsOnline?: boolean;
  onRetry: () => void;
  /** What to do when nothing was found. */
  children?: ReactNode;
}) {
  const { t } = useI18n();
  const offline = useAppStore((s) => Boolean(s.bootstrap?.health?.offline));
  const toggleOffline = useAppStore((s) => s.toggleOffline);
  if (loading)
    return (
      <p
        role="status"
        className="flex items-center justify-center gap-2 py-16 text-sm text-[var(--rf-text-muted)]"
      >
        <Loader2 className="h-4 w-4 animate-spin" />
        {t("Loading...")}
      </p>
    );
  if (needsOnline && offline)
    return (
      <EmptyState
        icon={WifiOff}
        title={t("You are offline")}
        description={t("This list comes from the internet. Installed models work without it.")}
      >
        <button
          type="button"
          onClick={async () => {
            await toggleOffline();
            onRetry();
          }}
          className="rf-btn-primary min-h-10 cursor-pointer px-4 text-sm"
        >
          {t("Go online")}
        </button>
      </EmptyState>
    );
  if (error)
    return (
      <div role="alert">
        <EmptyState
          icon={CircleAlert}
          title={t("The list could not be loaded")}
          description={t(error)}
        >
          <button
            type="button"
            onClick={onRetry}
            className="rf-btn-secondary min-h-8 cursor-pointer px-3 text-xs"
          >
            {t("Try again")}
          </button>
        </EmptyState>
      </div>
    );
  return (
    <div role="status">
      <EmptyState icon={SearchX} title={t("No results")}>
        {children}
      </EmptyState>
    </div>
  );
}
