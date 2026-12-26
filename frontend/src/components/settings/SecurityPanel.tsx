import { useCallback, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import {
  Activity,
  Ban,
  Copy,
  KeyRound,
  LogOut,
  Network,
  RefreshCw,
  ShieldCheck,
  Trash2,
  TriangleAlert,
  UserPlus,
  Users,
  X,
} from "lucide-react";
import { apiFetch, isTauri } from "@/api/client";
import { RfSelect } from "@/components/RfSelect";
import {
  NumberField,
  SettingFold,
  SettingGroup,
  SettingRow,
  SettingToggle,
} from "@/components/settings/SettingRow";
import { Badge } from "@/components/ui/Badge";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";
import { confirmAction } from "@/lib/ask";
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

interface AccessState {
  require_login: boolean;
  desktop_lock: boolean;
  login_ready: boolean;
  blocked_ips: string[];
  accounts: Account[];
  api_keys: ApiKey[];
  connections: Connection[];
  sessions: Session[];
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
  const locale = useAppStore((s) => s.locale);
  return (seconds: number | null | undefined) => {
    if (!seconds) return t("Never");
    const diff = Math.max(0, Date.now() / 1000 - seconds);
    if (diff < 60) return t("Just now");
    if (diff < 3600) return t("{n} min ago", { n: Math.floor(diff / 60) });
    if (diff < 86400) return t("{n} h ago", { n: Math.floor(diff / 3600) });
    return new Date(seconds * 1000).toLocaleDateString([locale, "en"]);
  };
}

const FIELD = "rf-input h-8 px-2.5 text-[0.8125rem]";
const BUTTON = "h-8 cursor-pointer px-3 text-[0.8125rem]";

/** Something to act on before this works. */
function Warning({ children }: { children: ReactNode }) {
  return (
    <div className="my-2 flex items-start gap-2 rounded-lg border border-[var(--rf-warning)] px-3 py-2 text-[0.8125rem]">
      <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0 text-[var(--rf-warning)]" />
      <span>{children}</span>
    </div>
  );
}

/** One account, key or connection in a list. */
function Item({ children }: { children: ReactNode }) {
  return (
    <div className="flex min-h-11 flex-wrap items-center gap-x-2 gap-y-1 py-1.5">{children}</div>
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
  restart: () => Promise<void>;
}) {
  const { t } = useI18n();
  const ago = useAgo();
  const pushToast = useAppStore((s) => s.pushToast);
  const remote = useAppStore((s) => s.backend.is_remote);
  const [state, setState] = useState<AccessState | null>(null);
  const [newUser, setNewUser] = useState({ username: "", password: "", role: "owner" });
  const [keyName, setKeyName] = useState("");
  const [freshKey, setFreshKey] = useState<string | null>(null);
  const [blockInput, setBlockInput] = useState("");
  const [passwordFor, setPasswordFor] = useState<string | null>(null);
  const [newPassword, setNewPassword] = useState("");

  const changes = useRef({ made: 0, running: 0 });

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
    const tick = () => {
      // An answer from before a change would show the old state again for a moment.
      if (changes.current.running) return;
      const { made } = changes.current;
      apiFetch<AccessState>("/api/v1/access")
        .then((next) => {
          if (alive && changes.current.made === made) setState(next);
        })
        .catch(() => {});
    };
    tick();
    const timer = window.setInterval(tick, 5000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, []);

  const call = async (path: string, method: string, body?: unknown) => {
    changes.current.made += 1;
    changes.current.running += 1;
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
    } finally {
      changes.current.running -= 1;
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

  if (!state) {
    return (
      <p className="rf-hint" role="status">
        {t("Loading...")}
      </p>
    );
  }

  const lanWithoutLogin = savedLan && !state.login_ready && !running?.legacy_login;
  const apiWithoutKey = savedApi && savedLan && state.api_keys.length === 0;

  // One browser holds several connections: one line for all of them.
  const live = new Map<string, AccessState["live"][number] & { count: number }>();
  for (const item of state.live ?? []) {
    const key = [item.kind, item.who, item.ip, item.agent].join("|");
    const known = live.get(key);
    live.set(key, {
      ...item,
      since: Math.min(item.since, known?.since ?? item.since),
      count: (known?.count ?? 0) + 1,
    });
  }

  const owner = state.accounts.some((a) => a.role === "owner" && !a.blocked);
  const account = (name: string) => `/api/v1/access/accounts/${encodeURIComponent(name)}`;

  return (
    <>
      <SettingGroup title={t("Server & network")} icon={Network} applies="restart">
        <SettingToggle
          field="startup_listen"
          checked={savedLan}
          label={t("Allow other devices on your network")}
          hint={t(
            "Other computers and phones on your network can open RuinedFooocus. Needs sign-in turned on below.",
          )}
          onChange={(v) => void props.updateSettingValues({ startup_listen: v ? "0.0.0.0" : "" })}
        />
        <SettingToggle
          field="startup_api"
          checked={savedApi}
          label={t("OpenAI-compatible API")}
          hint={t(
            "Lets other programs generate images and chat through /v1, like the OpenAI API. Off by default.",
          )}
          onChange={(v) => void props.updateSettingValues({ startup_api: v })}
        />
        <SettingToggle
          field="startup_mcp"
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
        <SettingRow
          label={t("Port")}
          hint={t("The number after the colon in RF's address. Change it if it is taken.")}
          field="startup_port"
          fit
        >
          <NumberField
            label={t("Port")}
            min={1}
            max={65535}
            value={savedPort}
            onCommit={(value) => void props.updateSettingValues({ startup_port: value })}
            className="w-28"
          />
        </SettingRow>
        <SettingRow wide label={t("Addresses")}>
          <div className="space-y-0.5">
            {hosts.map((host) => {
              const base = `http://${host}:${port}`;
              const rows: Array<[string, string]> = [[t("Web app"), `${base}/`]];
              if (running?.api) rows.push([t("API"), `${base}/v1`]);
              if (running?.mcp) rows.push([t("MCP"), `${base}/mcp`]);
              return rows.map(([label, url]) => (
                <div key={url} className="flex items-center gap-2 text-[0.8125rem]">
                  <span className="w-20 shrink-0 text-[var(--rf-text-muted)]">{label}</span>
                  <span className="select-text truncate font-mono text-xs">{url}</span>
                  <IconButton icon={Copy} label={t("Copy")} onClick={() => void copy(url)} />
                </div>
              ));
            })}
          </div>
        </SettingRow>
        {(lanWithoutLogin || apiWithoutKey || restartNeeded) && (
          <div className="py-1">
            {lanWithoutLogin && (
              <Warning>
                {t(
                  "Network access needs sign-in: add an owner account and turn on 'Ask for sign-in in the browser', or the app will refuse to start.",
                )}
              </Warning>
            )}
            {apiWithoutKey && (
              <Warning>
                {t("The API on your network needs a key: create one under API keys.")}
              </Warning>
            )}
            {restartNeeded && (
              <div className="my-2 flex flex-wrap items-center gap-3 rounded-lg bg-[var(--rf-accent-soft)] px-3 py-2 text-[0.8125rem]">
                <span className="flex-1">{t("Changes here apply after a restart.")}</span>
                {isTauri() && !remote ? (
                  <button
                    type="button"
                    onClick={() => void props.restart()}
                    className={`rf-btn-primary ${BUTTON}`}
                  >
                    {t("Restart backend")}
                  </button>
                ) : (
                  <span className="rf-hint">{t("Restart RuinedFooocus.")}</span>
                )}
              </div>
            )}
          </div>
        )}
      </SettingGroup>

      <SettingGroup title={t("Sign-in")} icon={ShieldCheck}>
        <SettingToggle
          field="require_login"
          checked={state.require_login}
          disabled={!owner}
          label={t("Ask for sign-in in the browser")}
          hint={
            owner
              ? t(
                  "Anyone opening RuinedFooocus in a browser must sign in with an account below. Needs an owner account.",
                )
              : t("Add an owner account below first.")
          }
          onChange={(v) => void call("/api/v1/access/options", "PUT", { require_login: v })}
        />
        <SettingToggle
          field="desktop_lock"
          checked={state.desktop_lock}
          disabled={!owner}
          label={t("Also lock this desktop app at start")}
          hint={
            owner
              ? t(
                  "The desktop window asks for an owner password each time it opens. It keeps your work private from others using this PC.",
                )
              : t("Add an owner account below first.")
          }
          onChange={(v) => void call("/api/v1/access/options", "PUT", { desktop_lock: v })}
        />
        {running?.legacy_login && (
          <p className="rf-hint py-3">
            {t("A login from --auth or RF_UI_AUTH is also active for this run.")}
          </p>
        )}
      </SettingGroup>

      <SettingGroup
        title={t("Accounts")}
        icon={Users}
        description={t(
          "Owners can use everything. Guests can only generate: no Gallery, Models, Chat or Settings. Passwords are stored only as hashes.",
        )}
      >
        {state.accounts.length === 0 && <p className="rf-hint py-3">{t("No accounts yet.")}</p>}
        {state.accounts.map((a) => (
          <div key={a.username}>
            <Item>
              <span className="text-[0.8125rem] font-medium">{a.username}</span>
              <Badge>{a.role === "owner" ? t("Owner") : t("Guest")}</Badge>
              {a.blocked && <Badge tone="danger">{t("Blocked")}</Badge>}
              <span className="rf-hint flex-1 basis-40">
                {t("Last sign-in")}: {ago(a.last_login)}
                {a.last_ip ? ` · ${a.last_ip}` : ""}
              </span>
              <button
                type="button"
                aria-expanded={passwordFor === a.username}
                onClick={() => {
                  setPasswordFor(passwordFor === a.username ? null : a.username);
                  setNewPassword("");
                }}
                className={`rf-btn-ghost ${BUTTON}`}
              >
                {t("Change password")}
              </button>
              <button
                type="button"
                onClick={() =>
                  void call(account(a.username), "PATCH", {
                    role: a.role === "owner" ? "guest" : "owner",
                  })
                }
                className={`rf-btn-ghost ${BUTTON}`}
              >
                {a.role === "owner" ? t("Make guest") : t("Make owner")}
              </button>
              <button
                type="button"
                onClick={() => void call(account(a.username), "PATCH", { blocked: !a.blocked })}
                className={`rf-btn-ghost ${BUTTON}`}
              >
                {a.blocked ? t("Unblock") : t("Block")}
              </button>
              <IconButton
                icon={Trash2}
                label={t("Delete")}
                onClick={async () => {
                  const question = t("Delete the account {name}?", { name: a.username });
                  if (await confirmAction(t("Delete account"), question, t("Delete")))
                    void call(account(a.username), "DELETE");
                }}
              />
            </Item>
            {passwordFor === a.username && (
              <form
                className="flex max-w-md gap-2 pb-3"
                onSubmit={async (e) => {
                  e.preventDefault();
                  const ok = await call(account(a.username), "PATCH", { password: newPassword });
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
                  aria-label={t("New password")}
                  className={`${FIELD} min-w-0 flex-1`}
                />
                <button type="submit" className={`rf-btn-secondary ${BUTTON}`}>
                  {t("Save")}
                </button>
              </form>
            )}
          </div>
        ))}
        <form
          className="flex flex-wrap items-center gap-2 py-3"
          data-rf-field="accounts"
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
            aria-label={t("Username")}
            autoComplete="off"
            className={`${FIELD} w-40`}
          />
          <input
            type="password"
            value={newUser.password}
            onChange={(e) => setNewUser({ ...newUser, password: e.target.value })}
            placeholder={t("Password (6+ characters)")}
            aria-label={t("Password (6+ characters)")}
            autoComplete="new-password"
            className={`${FIELD} w-52`}
          />
          <div className="w-32">
            <RfSelect
              size="sm"
              ariaLabel={t("Role")}
              value={newUser.role}
              onChange={(role) => setNewUser({ ...newUser, role })}
              options={[
                { value: "owner", label: t("Owner") },
                { value: "guest", label: t("Guest") },
              ]}
              className="w-full"
            />
          </div>
          <button
            type="submit"
            disabled={!newUser.username || newUser.password.length < 6}
            className={`rf-btn-secondary flex items-center gap-1.5 ${BUTTON}`}
          >
            <UserPlus className="h-4 w-4" />
            {t("Add account")}
          </button>
        </form>
      </SettingGroup>

      <SettingGroup
        title={t("API keys")}
        icon={KeyRound}
        description={t(
          "Once a key exists, the API and MCP accept only requests that send one as 'Authorization: Bearer <key>'. Give each program its own key so you can remove it alone.",
        )}
      >
        {freshKey && (
          <div className="my-2 space-y-1 rounded-lg bg-[var(--rf-accent-soft)] px-3 py-2">
            <div className="text-[0.8125rem] font-medium">
              {t("Copy this key now. It won't be shown again.")}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="min-w-0 flex-1 basis-60 select-text break-all font-mono text-xs">
                {freshKey}
              </span>
              <button
                type="button"
                onClick={() => void copy(freshKey)}
                className={`rf-btn-secondary flex items-center gap-1.5 ${BUTTON}`}
              >
                <Copy className="h-4 w-4" />
                {t("Copy")}
              </button>
              <button
                type="button"
                onClick={() => setFreshKey(null)}
                className={`rf-btn-ghost ${BUTTON}`}
              >
                {t("Done")}
              </button>
            </div>
          </div>
        )}
        {state.api_keys.map((k) => (
          <Item key={k.id}>
            <span className="text-[0.8125rem] font-medium">{k.name}</span>
            <span className="font-mono text-xs text-[var(--rf-text-dim)]">{k.hint}</span>
            <span className="rf-hint flex-1 basis-48">
              {t("Last used")}: {ago(k.last_used)}
              {k.last_ip ? ` · ${k.last_ip}` : ""} · {t("{n} requests", { n: k.uses })}
            </span>
            <IconButton
              icon={Trash2}
              label={t("Remove")}
              onClick={async () => {
                const question = t("Remove the key {name}?", { name: k.name });
                if (await confirmAction(t("Remove key"), question, t("Remove")))
                  void call(`/api/v1/access/api-keys/${k.id}`, "DELETE");
              }}
            />
          </Item>
        ))}
        <form
          className="flex max-w-xl gap-2 py-3"
          data-rf-field="api_keys"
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
            aria-label={t("Name, e.g. Laptop or Open WebUI")}
            className={`${FIELD} min-w-0 flex-1`}
          />
          <button type="submit" className={`rf-btn-secondary ${BUTTON}`}>
            {t("Create key")}
          </button>
        </form>
      </SettingGroup>

      <SettingGroup
        title={t("Active connections")}
        icon={Activity}
        description={t("Everything that used RuinedFooocus in the last 15 minutes.")}
        action={
          <button
            type="button"
            data-rf-field="connections"
            onClick={() => void load()}
            className={`rf-btn-ghost flex items-center gap-1.5 ${BUTTON}`}
          >
            <RefreshCw className="h-3.5 w-3.5" />
            {t("Refresh")}
          </button>
        }
      >
        <div className="py-2">
          <h3 className="rf-label">{t("Connected now")}</h3>
          {live.size === 0 && (
            <p className="rf-hint py-1">{t("Nothing is connected right now.")}</p>
          )}
          {[...live].map(([key, c]) => (
            <Item key={key}>
              <Badge tone="success">{t(KIND_LABEL[c.kind])}</Badge>
              <span className="text-[0.8125rem] font-medium">
                {c.kind === "account" ? c.who : t(c.who)}
              </span>
              <span className="font-mono text-xs">{c.ip || "-"}</span>
              {c.count > 1 && <Badge>×{c.count}</Badge>}
              <span className="rf-hint flex-1 truncate" title={c.agent}>
                {t("Connected")} {ago(c.since)}
              </span>
            </Item>
          ))}
        </div>
        <div className="py-2">
          <h3 className="rf-label">{t("Recent requests")}</h3>
          {state.connections.map((c) => (
            <Item key={`${c.ip}|${c.who}|${c.kind}`}>
              <Badge>{t(KIND_LABEL[c.kind])}</Badge>
              <span className="text-[0.8125rem] font-medium">
                {c.kind === "account" ? c.who : t(c.who)}
              </span>
              <span className="font-mono text-xs">{c.ip || "-"}</span>
              <span className="rf-hint flex-1 truncate" title={c.agent}>
                {ago(c.last_seen)} · {t("{n} requests", { n: c.requests })}
              </span>
              {!LOOPBACK.has(c.ip) && !state.blocked_ips.includes(c.ip) && (
                <button
                  type="button"
                  onClick={async () => {
                    const question = t("Block every connection from {ip}?", { ip: c.ip });
                    if (await confirmAction(t("Block address"), question, t("Block")))
                      void call("/api/v1/access/blocked-ips", "POST", { ip: c.ip });
                  }}
                  className={`rf-btn-ghost flex items-center gap-1.5 ${BUTTON}`}
                >
                  <Ban className="h-3.5 w-3.5" />
                  {t("Block address")}
                </button>
              )}
            </Item>
          ))}
        </div>
        {state.sessions.length > 0 && (
          <div className="py-2">
            <h3 className="rf-label">{t("Signed-in browsers")}</h3>
            {state.sessions.map((s) => (
              <Item key={s.id}>
                <span className="text-[0.8125rem] font-medium">{s.user}</span>
                <span className="font-mono text-xs">{s.ip || "-"}</span>
                <span className="rf-hint flex-1 truncate" title={s.agent}>
                  {t("Signed in")} {ago(s.created)} · {t("last seen")} {ago(s.last_seen)}
                </span>
                <button
                  type="button"
                  onClick={() => void call(`/api/v1/access/sessions/${s.id}`, "DELETE")}
                  className={`rf-btn-ghost flex items-center gap-1.5 ${BUTTON}`}
                >
                  <LogOut className="h-3.5 w-3.5" />
                  {t("Sign out")}
                </button>
              </Item>
            ))}
          </div>
        )}
      </SettingGroup>

      <SettingGroup title={t("Blocked addresses")} icon={Ban}>
        {state.blocked_ips.length === 0 ? (
          <p className="rf-hint py-3">{t("No addresses are blocked.")}</p>
        ) : (
          state.blocked_ips.map((ip) => (
            <Item key={ip}>
              <span className="flex-1 font-mono text-[0.8125rem]">{ip}</span>
              <IconButton
                icon={X}
                label={t("Unblock")}
                onClick={() =>
                  void call(`/api/v1/access/blocked-ips/${encodeURIComponent(ip)}`, "DELETE")
                }
              />
            </Item>
          ))
        )}
        <form
          className="flex flex-wrap gap-2 py-3"
          data-rf-field="blocked_ips"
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
            aria-label={t("IP address, e.g. 192.168.1.40")}
            className={`${FIELD} w-64`}
          />
          <button
            type="submit"
            disabled={!blockInput.trim()}
            className={`rf-btn-secondary ${BUTTON}`}
          >
            {t("Block")}
          </button>
        </form>
      </SettingGroup>

      <SettingFold
        title={t("Tools for Chat, MCP and the API (list)")}
        description={t(
          "The same actions for Chat's model, MCP clients and the API. Without an API key only this computer can use the API and MCP; guests make images in the browser only.",
        )}
        fields={["tools"]}
      >
        <ToolTable />
      </SettingFold>
    </>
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
function ToolTable() {
  const { t } = useI18n();
  const loginRequired = useAppStore((s) => s.loginRequired);
  const [data, setData] = useState<{
    tools: ToolRow[];
    api_running: boolean;
    mcp_enabled: boolean;
    keys: number;
  } | null>(null);
  const [failed, setFailed] = useState(false);
  // Loaded again once signed in.
  useEffect(() => {
    if (loginRequired) return;
    apiFetch<typeof data>("/api/v1/access/tools")
      .then(setData)
      .catch(() => setFailed(true));
  }, [loginRequired]);
  if (!data)
    return (
      <p className="rf-hint py-3" role="status">
        {failed ? t("Failed") : t("Loading...")}
      </p>
    );
  const cell = (value: string | null, on: boolean) =>
    value ? (
      <code className={`text-xs whitespace-nowrap ${on ? "" : "text-[var(--rf-text-dim)]"}`}>
        {value}
      </code>
    ) : (
      <span className="text-[var(--rf-text-dim)]">—</span>
    );
  return (
    <>
      <div className="flex flex-wrap gap-2 py-2">
        <Badge tone={data.api_running ? "success" : "neutral"}>
          {t("API")}: {data.api_running ? t("On") : t("Off")}
        </Badge>
        <Badge tone={data.mcp_enabled ? "success" : "neutral"}>
          MCP: {data.mcp_enabled ? t("On") : t("Off")}
        </Badge>
        <Badge>
          {t("API keys")}: {data.keys}
        </Badge>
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
                    <div className="text-xs text-[var(--rf-text-dim)]">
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
    </>
  );
}
