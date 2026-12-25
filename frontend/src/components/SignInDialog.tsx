import { useState, type FormEvent } from "react";
import { Lock, Monitor } from "lucide-react";
import { adoptAppToken, apiFetch, isTauri } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

/** Over the page until someone signs in, or unlocks the desktop window. */
export function SignInDialog({ onUseThisPC }: { onUseThisPC: () => void }) {
  const { t } = useI18n();
  const loginRequired = useAppStore((s) => s.loginRequired);
  const remote = useAppStore((s) => s.backend.is_remote);
  const refreshBootstrap = useAppStore((s) => s.refreshBootstrap);
  const pushToast = useAppStore((s) => s.pushToast);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);

  const enter = async () => {
    const body = JSON.stringify({ username, password });
    if (!loginRequired) {
      await apiFetch("/api/v1/auth/unlock", { method: "POST", body });
      sessionStorage.setItem("rf-unlocked", "1");
      useAppStore.setState({ appLocked: false });
      return;
    }
    const { token = "" } = await apiFetch<{ token?: string }>("/api/v1/auth/login", {
      method: "POST",
      body,
    });
    // This tab still holds the last person's prompts, inputs and results: someone
    // else must not find them (nor be refused because of files that aren't theirs).
    const other = (sessionStorage.getItem("rf-user") ?? "") !== username;
    if (other) {
      sessionStorage.clear();
      sessionStorage.setItem("rf-user", username);
    }
    if (token) adoptAppToken(token, true);
    if (other) window.location.reload();
    else await refreshBootstrap();
  };
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    try {
      await enter();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Login failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="absolute inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
      <form
        role="dialog"
        aria-modal="true"
        aria-labelledby="rf-sign-in"
        onSubmit={submit}
        className="rf-panel rounded-2xl w-full max-w-sm p-6 space-y-4"
      >
        <div className="flex items-center gap-2.5">
          <Lock className="w-5 h-5 text-[var(--rf-accent-text)]" />
          <h2 id="rf-sign-in" className="text-base font-semibold">
            {loginRequired ? t("Sign in to RuinedFooocus") : t("Unlock RuinedFooocus")}
          </h2>
        </div>
        <div className="space-y-2">
          <input
            type="text"
            autoFocus
            autoComplete="username"
            placeholder={t("Username")}
            aria-label={t("Username")}
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            className="rf-input w-full px-3 py-2 text-sm"
            required
          />
          <input
            type="password"
            autoComplete="current-password"
            placeholder={t("Password")}
            aria-label={t("Password")}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="rf-input w-full px-3 py-2 text-sm"
            required
          />
        </div>
        <button
          type="submit"
          disabled={busy}
          className="rf-btn-primary w-full py-2 text-sm cursor-pointer"
        >
          {busy ? t("Signing in...") : t("Sign in")}
        </button>
        {/* Without an account on the other PC this is the only way out. */}
        {isTauri() && remote && (
          <button
            type="button"
            onClick={onUseThisPC}
            className="rf-btn-secondary flex w-full cursor-pointer items-center justify-center gap-1.5 py-2 text-sm"
          >
            <Monitor className="h-4 w-4" />
            {t("Use this PC")}
          </button>
        )}
      </form>
    </div>
  );
}
