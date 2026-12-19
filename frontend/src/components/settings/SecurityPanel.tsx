import { useCallback, useEffect, useState } from "react";
import {
  Ban,
  Copy,
  KeyRound,
  LogOut,
  Network,
  RefreshCw,
  ShieldCheck,
  Trash2,
  UserPlus,
  Users,
  Wrench,
} from "lucide-react";
import { apiFetch, invokeTauri, isTauri } from "@/api/client";
import type { BackendInfo } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { writeClipboard } from "@/lib/clipboard";
import { useAppStore } from "@/stores/useAppStore";

interface Account {
  username: string;
  role: "owner" | "guest";
  blocked: boolean;
  created: number | null;
  last_login: number | null;
  last_ip: string | null;
}

interface ApiKey {
  id: string;
  name: string;
  hint: string;
  created: number | null;
  last_used: number | null;
  last_ip: string | null;
  uses: number;
}

interface Connection {
  ip: string;
  who: string;
  kind: "desktop" | "account" | "api" | "mcp" | "browser";
  first_seen: number;
  last_seen: number;
  requests: number;
  agent: string;
}

interface Session {
  id: string;
  user: string;
  role: string;
  ip: string | null;
  agent: string;
  created: number;
  last_seen: number;
}

export interface AccessState {
  require_login: boolean;
  desktop_lock: boolean;
  login_ready: boolean;
  blocked_ips: string[];
  accounts: Account[];
  api_keys: ApiKey[];
  connections: Connection[];
  sessions: Session[];
  live_sockets: number;
  live: Array<{ who: string; kind: Connection["kind"]; ip: string; agent: string; since: number }>;
  lan_addresses: string[];
  running: {
    api: boolean;
    mcp: boolean;
    listen: string;
    port: number | null;
    legacy_login: boolean;
  };
}

const LOOPBACK = new Set(["127.0.0.1", "::1", "localhost", ""]);

function useAgo() {
  const { t } = useI18n();
  return (seconds: number | null | undefined) => {
    if (!seconds) return t("Never");
    const diff = Math.max(0, Date.now() / 1000 - seconds);
    if (diff < 60) return t("Just now");
    if (diff < 3600) return t("{n} min ago", { n: Math.floor(diff / 60) });
    if (diff < 86400) return t("{n} h ago", { n: Math.floor(diff / 3600) });
    return new Date(seconds * 1000).toLocaleDateString();
  };
}

function Toggle(props: {
  checked: boolean;
  disabled?: boolean;
  label: string;
  hint: string;
  onChange: (next: boolean) => void;
}) {
  return (
    <label
      className={`flex items-start gap-3 py-2 ${props.disabled ? "opacity-50" : "cursor-pointer"}`}
    >
      <input
        type="checkbox"
        className="mt-0.5"
        checked={props.checked}
        disabled={props.disabled}
        onChange={(e) => props.onChange(e.target.checked)}
      />
      <span>
        <span className="block font-medium">{props.label}</span>
        <span className="block text-[0.6875rem] text-[var(--rf-text-dim)]">{props.hint}</span>
      </span>
    </label>
  );
}

const KIND_LABEL: Record<Connection["kind"], string> = {
  desktop: "Desktop app",
  account: "Signed in",
  api: "API",
  mcp: "MCP",
  browser: "Browser",
};

/** Settings -> API & Security: server exposure, sign-in, accounts, keys and live connections. */
export function SecurityPanel(props: {
  values: Record<string, unknown>;
  updateSettingValues: (patch: Record<string, unknown>) => Promise<void>;
}) {
  const { t } = useI18n();
  const ago = useAgo();
  const pushToast = useAppStore((s) => s.pushToast);
  const [state, setState] = useState<AccessState | null>(null);
  const [newUser, setNewUser] = useState({ username: "", password: "", role: "owner" });
  const [keyName, setKeyName] = useState("");
  const [freshKey, setFreshKey] = useState<string | null>(null);
  const [blockInput, setBlockInput] = useState("");
  const [passwordFor, setPasswordFor] = useState<string | null>(null);
  const [newPassword, setNewPassword] = useState("");

  const load = useCallback(async () => {
    try {
      setState(await apiFetch<AccessState>("/api/v1/access"));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  }, [pushToast, t]);

  // Connections and last-used times change on their own: refresh every 5 seconds.
  useEffect(() => {
    let alive = true;
    const tick = () =>
      apiFetch<AccessState>("/api/v1/access")
        .then((next) => {
          if (alive) setState(next);
        })
        .catch(() => {});
    tick();
    const timer = window.setInterval(tick, 5000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, []);

  const call = async (path: string, method: string, body?: unknown) => {
    try {
      const next = await apiFetch<AccessState>(path, {
        method,
        body: body === undefined ? undefined : JSON.stringify(body),
      });
      setState(next);
      return true;
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
      return false;
    }
  };

  const copy = async (text: string) => {
    try {
      await writeClipboard(text);
      pushToast("success", t("Copied"));
    } catch {
      pushToast("error", t("Could not copy to the clipboard."));
    }
  };

  const vals = props.values;
  const savedApi = Boolean(vals.startup_api);
  const savedMcp = Boolean(vals.startup_mcp);
  const savedLan = Boolean(vals.startup_listen) && !LOOPBACK.has(String(vals.startup_listen));
  const savedPort = Number(vals.startup_port ?? 7860);
  const running = state?.running;
  const runningLan = running ? !LOOPBACK.has(running.listen) : false;
  const restartNeeded =
    !!running &&
    (running.api !== savedApi ||
      running.mcp !== (savedApi && savedMcp) ||
      runningLan !== savedLan ||
      // The desktop app picks its own port unless the API or network access needs
      // a fixed one (MCP needs the API).
      ((savedApi || savedLan) && running.port != null && running.port !== savedPort));
  const port = running?.port ?? savedPort;
  const hosts = ["127.0.0.1", ...(runningLan ? (state?.lan_addresses ?? []) : [])];

  const restart = async () => {
    try {
      const updated = await invokeTauri<BackendInfo>("restart_backend");
      useAppStore.setState({ backend: updated });
      pushToast("success", t("Restarting the backend..."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  if (!state) {
    return <div className="text-xs text-[var(--rf-text-muted)]">{t("Loading...")}</div>;
  }

  const lanWithoutLogin = savedLan && !state.login_ready && !running?.legacy_login;
  const apiWithoutKey = savedApi && savedLan && state.api_keys.length === 0;

  return (
    <div className="space-y-4 text-xs">
      <div className="rf-panel rounded-xl p-5 space-y-2">
        <h2 className="text-sm font-semibold flex items-center gap-2">
          <Network className="w-4 h-4" />
          {t("Server & network")}
        </h2>
        <Toggle
          checked={savedApi}
          label={t("OpenAI-compatible API")}
          hint={t(
            "Lets other programs generate images and chat through /v1, like the OpenAI API. Off by default.",
          )}
          onChange={(v) => props.updateSettingValues({ startup_api: v })}
        />
        <Toggle
          checked={savedApi && savedMcp}
          label={t("MCP server")}
          hint={t(
            "Lets AI assistants such as Claude Desktop use RuinedFooocus as a tool at /mcp. Turns on the API too and uses its keys.",
          )}
          onChange={async (v) => {
            // MCP runs on the API: switching it on switches the API on as well.
            await props.updateSettingValues(
              v ? { startup_mcp: true, startup_api: true } : { startup_mcp: false },
            );
            await load();
          }}
        />
        <Toggle
          checked={savedLan}
          label={t("Allow other devices on your network")}
          hint={t(
            "Other computers and phones on your network can open RuinedFooocus. Needs sign-in turned on below.",
          )}
          onChange={(v) => props.updateSettingValues({ startup_listen: v ? "0.0.0.0" : "" })}
        />
        <div className="flex items-center gap-2 py-1">
          <span className="text-[var(--rf-text-muted)]">{t("Port")}</span>
          <input
            type="number"
            min={1}
            max={65535}
            value={savedPort}
            onChange={(e) => props.updateSettingValues({ startup_port: Number(e.target.value) })}
            className="rf-input w-28 px-2 py-1"
          />
        </div>
        {lanWithoutLogin && (
          <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2">
            {t(
              "Network access needs sign-in: add an owner account and turn on 'Ask for sign-in in the browser', or the app will refuse to start.",
            )}
          </div>
        )}
        {apiWithoutKey && (
          <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2">
            {t("The API on your network needs a key: create one under API keys.")}
          </div>
        )}
        {restartNeeded && (
          <div className="flex flex-wrap items-center gap-3 rounded-lg border border-[var(--rf-accent)]/40 bg-[var(--rf-accent)]/10 px-3 py-2">
            <span className="flex-1">{t("Changes here apply after a restart.")}</span>
            {isTauri() ? (
              <button type="button" onClick={restart} className="rf-btn-primary px-3 py-1">
                {t("Restart backend")}
              </button>
            ) : (
              <span className="text-[var(--rf-text-dim)]">{t("Restart RuinedFooocus.")}</span>
            )}
          </div>
        )}
        <div className="pt-2 space-y-1">
          <div className="text-[var(--rf-text-muted)]">{t("Addresses")}</div>
          {hosts.map((host) => {
            const base = `http://${host}:${port}`;
            const rows: Array<[string, string]> = [[t("Web app"), `${base}/`]];
            if (running?.api) rows.push([t("API"), `${base}/v1`]);
            if (running?.mcp) rows.push([t("MCP"), `${base}/mcp`]);
            return rows.map(([label, url]) => (
              <div key={url} className="flex items-center gap-2 font-mono text-[0.6875rem]">
                <span className="w-16 shrink-0 font-sans text-[var(--rf-text-dim)]">{label}</span>
                <span className="truncate">{url}</span>
                <button
                  type="button"
                  onClick={() => copy(url)}
                  className="p-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
                  aria-label={t("Copy")}
                  title={t("Copy")}
                >
                  <Copy className="w-3 h-3" />
                </button>
              </div>
            ));
          })}
        </div>
      </div>

      <ToolOverview />

      <div className="rf-panel rounded-xl p-5 space-y-2">
        <h2 className="text-sm font-semibold flex items-center gap-2">
          <ShieldCheck className="w-4 h-4" />
          {t("Sign-in")}
        </h2>
        <Toggle
          checked={state.require_login}
          disabled={!state.accounts.some((a) => a.role === "owner" && !a.blocked)}
          label={t("Ask for sign-in in the browser")}
          hint={t(
            "Anyone opening RuinedFooocus in a browser must sign in with an account below. Needs an owner account.",
          )}
          onChange={(v) => call("/api/v1/access/options", "PUT", { require_login: v })}
        />
        <Toggle
          checked={state.desktop_lock}
          disabled={!state.accounts.some((a) => a.role === "owner" && !a.blocked)}
          label={t("Also lock this desktop app at start")}
          hint={t(
            "The desktop window asks for an owner password each time it opens. It keeps your work private from others using this PC.",
          )}
          onChange={(v) => call("/api/v1/access/options", "PUT", { desktop_lock: v })}
        />
        {running?.legacy_login && (
          <div className="text-[var(--rf-text-dim)]">
            {t("A login from --auth or RF_UI_AUTH is also active for this run.")}
          </div>
        )}
      </div>

      <div className="rf-panel rounded-xl p-5 space-y-3">
        <h2 className="text-sm font-semibold flex items-center gap-2">
          <Users className="w-4 h-4" />
          {t("Accounts")}
        </h2>
        <p className="text-[var(--rf-text-muted)]">
          {t(
            "Owners can use everything. Guests can only generate: no Gallery, Models, Chat or Settings. Passwords are stored only as hashes.",
          )}
        </p>
        {state.accounts.length === 0 ? (
          <div className="text-[var(--rf-text-dim)]">{t("No accounts yet.")}</div>
        ) : (
          <div className="rounded-lg border border-[var(--rf-border)] divide-y divide-[var(--rf-border)]">
            {state.accounts.map((a) => (
              <div key={a.username} className="px-3 py-2 space-y-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-medium">{a.username}</span>
                  <span className="rounded px-1.5 py-0.5 bg-[var(--rf-bg-hover)] text-[0.625rem]">
                    {a.role === "owner" ? t("Owner") : t("Guest")}
                  </span>
                  {a.blocked && (
                    <span className="rounded px-1.5 py-0.5 bg-red-500/20 text-red-300 text-[0.625rem]">
                      {t("Blocked")}
                    </span>
                  )}
                  <span className="flex-1 text-[var(--rf-text-dim)] text-[0.6875rem]">
                    {t("Last sign-in")}: {ago(a.last_login)}
                    {a.last_ip ? ` · ${a.last_ip}` : ""}
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      setPasswordFor(passwordFor === a.username ? null : a.username);
                      setNewPassword("");
                    }}
                    className="rf-btn-secondary px-2 py-1 text-[0.6875rem]"
                  >
                    {t("Change password")}
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      call(`/api/v1/access/accounts/${encodeURIComponent(a.username)}`, "PATCH", {
                        role: a.role === "owner" ? "guest" : "owner",
                      })
                    }
                    className="rf-btn-secondary px-2 py-1 text-[0.6875rem]"
                  >
                    {a.role === "owner" ? t("Make guest") : t("Make owner")}
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      call(`/api/v1/access/accounts/${encodeURIComponent(a.username)}`, "PATCH", {
                        blocked: !a.blocked,
                      })
                    }
                    className="rf-btn-secondary px-2 py-1 text-[0.6875rem]"
                  >
                    {a.blocked ? t("Unblock") : t("Block")}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      if (window.confirm(t("Delete the account {name}?", { name: a.username })))
                        call(`/api/v1/access/accounts/${encodeURIComponent(a.username)}`, "DELETE");
                    }}
                    className="p-1.5 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
                    aria-label={t("Delete")}
                    title={t("Delete")}
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
                {passwordFor === a.username && (
                  <form
                    className="flex gap-2"
                    onSubmit={async (e) => {
                      e.preventDefault();
                      const ok = await call(
                        `/api/v1/access/accounts/${encodeURIComponent(a.username)}`,
                        "PATCH",
                        { password: newPassword },
                      );
                      if (ok) {
                        setPasswordFor(null);
                        pushToast("success", t("Password changed."));
                      }
                    }}
                  >
                    <input
                      type="password"
                      autoComplete="new-password"
                      value={newPassword}
                      onChange={(e) => setNewPassword(e.target.value)}
                      placeholder={t("New password")}
                      className="rf-input flex-1 px-2 py-1"
                    />
                    <button type="submit" className="rf-btn-primary px-3 py-1">
                      {t("Save")}
                    </button>
                  </form>
                )}
              </div>
            ))}
          </div>
        )}
        <form
          className="flex flex-wrap gap-2 items-center"
          onSubmit={async (e) => {
            e.preventDefault();
            if (await call("/api/v1/access/accounts", "POST", newUser))
              setNewUser({ username: "", password: "", role: newUser.role });
          }}
        >
          <input
            value={newUser.username}
            onChange={(e) => setNewUser({ ...newUser, username: e.target.value })}
            placeholder={t("Username")}
            autoComplete="off"
            className="rf-input px-2 py-1.5 w-40"
          />
          <input
            type="password"
            value={newUser.password}
            onChange={(e) => setNewUser({ ...newUser, password: e.target.value })}
            placeholder={t("Password (6+ characters)")}
            autoComplete="new-password"
            className="rf-input px-2 py-1.5 w-48"
          />
          <div className="w-32">
            <RfSelect
              value={newUser.role}
              onChange={(role) => setNewUser({ ...newUser, role })}
              options={[
                { value: "owner", label: t("Owner") },
                { value: "guest", label: t("Guest") },
              ]}
            />
          </div>
          <button
            type="submit"
            disabled={!newUser.username || newUser.password.length < 6}
            className="rf-btn-primary px-3 py-1.5 flex items-center gap-1.5 disabled:opacity-50"
          >
            <UserPlus className="w-3.5 h-3.5" />
            {t("Add account")}
          </button>
        </form>
      </div>

      <div className="rf-panel rounded-xl p-5 space-y-3">
        <h2 className="text-sm font-semibold flex items-center gap-2">
          <KeyRound className="w-4 h-4" />
          {t("API keys")}
        </h2>
        <p className="text-[var(--rf-text-muted)]">
          {t(
            "Once a key exists, the API and MCP accept only requests that send one as 'Authorization: Bearer <key>'. Give each program its own key so you can remove it alone.",
          )}
        </p>
        {freshKey && (
          <div className="rounded-lg border border-[var(--rf-accent)]/40 bg-[var(--rf-accent)]/10 px-3 py-2 space-y-1">
            <div>{t("Copy this key now. It won't be shown again.")}</div>
            <div className="flex items-center gap-2 font-mono">
              <span className="truncate">{freshKey}</span>
              <button
                type="button"
                onClick={() => copy(freshKey)}
                className="rf-btn-secondary px-2 py-1 flex items-center gap-1"
              >
                <Copy className="w-3 h-3" />
                {t("Copy")}
              </button>
              <button
                type="button"
                onClick={() => setFreshKey(null)}
                className="rf-btn-secondary px-2 py-1"
              >
                {t("Done")}
              </button>
            </div>
          </div>
        )}
        {state.api_keys.length > 0 && (
          <div className="rounded-lg border border-[var(--rf-border)] divide-y divide-[var(--rf-border)]">
            {state.api_keys.map((k) => (
              <div key={k.id} className="px-3 py-2 flex flex-wrap items-center gap-2">
                <span className="font-medium">{k.name}</span>
                <span className="font-mono text-[0.6875rem] text-[var(--rf-text-dim)]">
                  {k.hint}
                </span>
                <span className="flex-1 text-[0.6875rem] text-[var(--rf-text-dim)]">
                  {t("Last used")}: {ago(k.last_used)}
                  {k.last_ip ? ` · ${k.last_ip}` : ""} · {t("{n} requests", { n: k.uses })}
                </span>
                <button
                  type="button"
                  onClick={() => {
                    if (window.confirm(t("Remove the key {name}?", { name: k.name })))
                      call(`/api/v1/access/api-keys/${k.id}`, "DELETE");
                  }}
                  className="p-1.5 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
                  aria-label={t("Remove")}
                  title={t("Remove")}
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}
          </div>
        )}
        <form
          className="flex gap-2"
          onSubmit={async (e) => {
            e.preventDefault();
            try {
              const made = await apiFetch<{ key: string; state: AccessState }>(
                "/api/v1/access/api-keys",
                { method: "POST", body: JSON.stringify({ name: keyName }) },
              );
              setFreshKey(made.key);
              setState(made.state);
              setKeyName("");
            } catch (err) {
              pushToast("error", err instanceof Error ? err.message : t("Failed"));
            }
          }}
        >
          <input
            value={keyName}
            onChange={(e) => setKeyName(e.target.value)}
            placeholder={t("Name, e.g. Laptop or Open WebUI")}
            className="rf-input flex-1 px-2 py-1.5"
          />
          <button type="submit" className="rf-btn-primary px-3 py-1.5">
            {t("Create key")}
          </button>
        </form>
      </div>

      <div className="rf-panel rounded-xl p-5 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold flex items-center gap-2">
            <Network className="w-4 h-4" />
            {t("Active connections")}
          </h2>
          <button
            type="button"
            onClick={load}
            className="rf-btn-secondary px-2 py-1 flex items-center gap-1"
          >
            <RefreshCw className="w-3 h-3" />
            {t("Refresh")}
          </button>
        </div>
        <p className="text-[var(--rf-text-muted)]">
          {t("Everything that used RuinedFooocus in the last 15 minutes.")}
        </p>
        <div className="text-[var(--rf-text-muted)]">{t("Connected now")}</div>
        {(state.live ?? []).length === 0 ? (
          <div className="text-[var(--rf-text-dim)]">{t("Nothing is connected right now.")}</div>
        ) : (
          <div className="rounded-lg border border-[var(--rf-border)] divide-y divide-[var(--rf-border)]">
            {(state.live ?? []).map((c, i) => (
              <div
                key={`${c.ip}|${c.who}|${i}`}
                className="px-3 py-2 flex flex-wrap items-center gap-2"
              >
                <span className="w-2 h-2 rounded-full bg-emerald-400" aria-hidden />
                <span className="rounded px-1.5 py-0.5 bg-[var(--rf-bg-hover)] text-[0.625rem]">
                  {t(KIND_LABEL[c.kind])}
                </span>
                <span className="font-medium">{c.kind === "account" ? c.who : t(c.who)}</span>
                <span className="font-mono text-[0.6875rem]">{c.ip || "-"}</span>
                <span
                  className="flex-1 truncate text-[0.6875rem] text-[var(--rf-text-dim)]"
                  title={c.agent}
                >
                  {t("Connected")} {ago(c.since)}
                </span>
              </div>
            ))}
          </div>
        )}
        <div className="text-[var(--rf-text-muted)] pt-1">{t("Recent requests")}</div>
        <div className="rounded-lg border border-[var(--rf-border)] divide-y divide-[var(--rf-border)]">
          {state.connections.map((c) => (
            <div
              key={`${c.ip}|${c.who}|${c.kind}`}
              className="px-3 py-2 flex flex-wrap items-center gap-2"
            >
              <span className="rounded px-1.5 py-0.5 bg-[var(--rf-bg-hover)] text-[0.625rem]">
                {t(KIND_LABEL[c.kind])}
              </span>
              <span className="font-medium">{c.kind === "account" ? c.who : t(c.who)}</span>
              <span className="font-mono text-[0.6875rem]">{c.ip || "-"}</span>
              <span
                className="flex-1 truncate text-[0.6875rem] text-[var(--rf-text-dim)]"
                title={c.agent}
              >
                {ago(c.last_seen)} · {t("{n} requests", { n: c.requests })}
              </span>
              {!LOOPBACK.has(c.ip) && !state.blocked_ips.includes(c.ip) && (
                <button
                  type="button"
                  onClick={() => {
                    if (window.confirm(t("Block every connection from {ip}?", { ip: c.ip })))
                      call("/api/v1/access/blocked-ips", "POST", { ip: c.ip });
                  }}
                  className="rf-btn-secondary px-2 py-1 text-[0.6875rem] flex items-center gap-1"
                >
                  <Ban className="w-3 h-3" />
                  {t("Block address")}
                </button>
              )}
            </div>
          ))}
        </div>
        {state.sessions.length > 0 && (
          <>
            <div className="text-[var(--rf-text-muted)] pt-1">{t("Signed-in browsers")}</div>
            <div className="rounded-lg border border-[var(--rf-border)] divide-y divide-[var(--rf-border)]">
              {state.sessions.map((s) => (
                <div key={s.id} className="px-3 py-2 flex flex-wrap items-center gap-2">
                  <span className="font-medium">{s.user}</span>
                  <span className="font-mono text-[0.6875rem]">{s.ip || "-"}</span>
                  <span
                    className="flex-1 truncate text-[0.6875rem] text-[var(--rf-text-dim)]"
                    title={s.agent}
                  >
                    {t("Signed in")} {ago(s.created)} · {t("last seen")} {ago(s.last_seen)}
                  </span>
                  <button
                    type="button"
                    onClick={() => call(`/api/v1/access/sessions/${s.id}`, "DELETE")}
                    className="rf-btn-secondary px-2 py-1 text-[0.6875rem] flex items-center gap-1"
                  >
                    <LogOut className="w-3 h-3" />
                    {t("Sign out")}
                  </button>
                </div>
              ))}
            </div>
          </>
        )}
      </div>

      <div className="rf-panel rounded-xl p-5 space-y-3">
        <h2 className="text-sm font-semibold flex items-center gap-2">
          <Ban className="w-4 h-4" />
          {t("Blocked addresses")}
        </h2>
        {state.blocked_ips.length === 0 ? (
          <div className="text-[var(--rf-text-dim)]">{t("No addresses are blocked.")}</div>
        ) : (
          <div className="flex flex-wrap gap-2">
            {state.blocked_ips.map((ip) => (
              <span
                key={ip}
                className="flex items-center gap-1 rounded-lg border border-[var(--rf-border)] px-2 py-1 font-mono"
              >
                {ip}
                <button
                  type="button"
                  onClick={() =>
                    call(`/api/v1/access/blocked-ips/${encodeURIComponent(ip)}`, "DELETE")
                  }
                  className="text-[var(--rf-text-dim)] hover:text-[var(--rf-text)] cursor-pointer font-sans"
                  aria-label={t("Unblock")}
                  title={t("Unblock")}
                >
                  ×
                </button>
              </span>
            ))}
          </div>
        )}
        <form
          className="flex gap-2"
          onSubmit={async (e) => {
            e.preventDefault();
            if (await call("/api/v1/access/blocked-ips", "POST", { ip: blockInput }))
              setBlockInput("");
          }}
        >
          <input
            value={blockInput}
            onChange={(e) => setBlockInput(e.target.value)}
            placeholder={t("IP address, e.g. 192.168.1.40")}
            className="rf-input w-56 px-2 py-1.5"
          />
          <button
            type="submit"
            disabled={!blockInput.trim()}
            className="rf-btn-secondary px-3 py-1.5"
          >
            {t("Block")}
          </button>
        </form>
      </div>
    </div>
  );
}

interface ToolRow {
  name: string;
  what: string;
  chat: string | null;
  mcp: string | null;
  api: string | null;
  needs_model: boolean;
}

/** Every action RF offers, and where: Chat's model, MCP clients, the API. */
function ToolOverview() {
  const { t } = useI18n();
  const loginRequired = useAppStore((s) => s.loginRequired);
  const [data, setData] = useState<{
    tools: ToolRow[];
    api_running: boolean;
    mcp_enabled: boolean;
    keys: number;
  } | null>(null);
  // Loaded again once signed in.
  useEffect(() => {
    if (loginRequired) return;
    apiFetch<typeof data>("/api/v1/access/tools")
      .then(setData)
      .catch(() => setData(null));
  }, [loginRequired]);
  if (!data) return null;
  const cell = (value: string | null, on: boolean) =>
    value ? (
      <code className={`text-[0.6875rem] whitespace-nowrap ${on ? "" : "opacity-50"}`}>
        {value}
      </code>
    ) : (
      <span className="text-[var(--rf-text-dim)]">—</span>
    );
  return (
    <div className="rf-panel rounded-xl p-5 space-y-3">
      <h2 className="text-sm font-semibold flex items-center gap-2">
        <Wrench className="w-4 h-4" />
        {t("Tools")}
      </h2>
      <p className="text-[var(--rf-text-muted)]">
        {t(
          "The same actions for Chat's model, MCP clients and the API. Without an API key only this computer can use the API and MCP; guests make images in the browser only.",
        )}
      </p>
      <div className="flex flex-wrap gap-2 text-[0.6875rem]">
        <span className="px-2 py-0.5 rounded-full border border-[var(--rf-border)]">
          {t("API")}: {data.api_running ? t("On") : t("Off")}
        </span>
        <span className="px-2 py-0.5 rounded-full border border-[var(--rf-border)]">
          MCP: {data.mcp_enabled ? t("On") : t("Off")}
        </span>
        <span className="px-2 py-0.5 rounded-full border border-[var(--rf-border)]">
          {t("API keys")}: {data.keys}
        </span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead className="text-left text-[var(--rf-text-dim)]">
            <tr>
              <th className="py-1 pr-3 font-medium">{t("Action")}</th>
              <th className="py-1 pr-3 font-medium">{t("Chat")}</th>
              <th className="py-1 pr-3 font-medium">MCP</th>
              <th className="py-1 font-medium">{t("API")}</th>
            </tr>
          </thead>
          <tbody>
            {data.tools.map((row) => (
              <tr key={row.name} className="border-t border-[var(--rf-border)] align-top">
                <td className="py-1.5 pr-3 min-w-[12rem]">
                  <div>{t(row.what)}</div>
                  {row.needs_model && (
                    <div className="text-[0.625rem] text-[var(--rf-text-dim)]">
                      {t("Install a model for it first")}
                    </div>
                  )}
                </td>
                <td className="py-1.5 pr-3">{cell(row.chat, !row.needs_model)}</td>
                <td className="py-1.5 pr-3">
                  {cell(row.mcp, data.mcp_enabled && !row.needs_model)}
                </td>
                <td className="py-1.5">{cell(row.api, data.api_running)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
