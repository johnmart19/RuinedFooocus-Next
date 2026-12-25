import React from "react";
import { AlertTriangle, RotateCcw } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";

interface Props {
  page: string;
  children: React.ReactNode;
}

interface State {
  error: Error | null;
}

/** A crash inside one page shows here instead of blanking the whole window:
 * the sidebar and every other page keep working, and the page can be reopened. */
export class PageErrorBoundary extends React.Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    console.error(`Page "${this.props.page}" crashed`, error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <PageCrashed
        message={this.state.error.message}
        onRetry={() => {
          // React keeps a page's file that failed to load as failed: only the window's own
          // reload asks for it again (after an update it has another name).
          if (/dynamically imported module|module script failed/i.test(this.state.error!.message))
            window.location.reload();
          else this.setState({ error: null });
        }}
      />
    );
  }
}

const PageCrashed: React.FC<{ message: string; onRetry: () => void }> = ({ message, onRetry }) => {
  const { t } = useI18n();
  return (
    <div role="alert" className="flex-1 flex items-center justify-center p-6">
      <div className="max-w-md space-y-3 text-center">
        <AlertTriangle className="w-8 h-8 mx-auto text-[var(--rf-warning,#f59e0b)]" />
        <div className="text-sm font-medium text-[var(--rf-text)]">
          {t("This page stopped working.")}
        </div>
        <div className="text-xs text-[var(--rf-text-muted)] break-words">
          {t("Other pages are unaffected. Details: {message}", { message })}
        </div>
        <button
          type="button"
          onClick={onRetry}
          className="rf-btn-secondary min-h-8 cursor-pointer px-3 text-xs inline-flex items-center gap-1.5"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          {t("Reload this page")}
        </button>
      </div>
    </div>
  );
};
