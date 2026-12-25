import type { BackendInfo } from "./types";

declare global {
  interface Window {
    __TAURI_INTERNALS__?: unknown;
  }
}

export function isTauri(): boolean {
  return typeof window !== "undefined" && Boolean(window.__TAURI_INTERNALS__);
}

let baseUrl = "";
let sessionToken = "";
let activeLocale = "en";
let onUnauthorized: (() => void) | null = null;

// In the desktop app the backend's address is known only once it has started;
// until then a request would reach the window's own files (an HTML page).
// It changes when the backend restarts, so requests wait again until it is ready.
let markConnected: () => void = () => {};
let connected = new Promise<void>((resolve) => {
  markConnected = resolve;
});

/** The desktop backend stopped or is restarting: hold requests until it is ready. */
export function clearApiConnection() {
  if (!baseUrl) return;
  baseUrl = "";
  sessionToken = "";
  connected = new Promise<void>((resolve) => {
    markConnected = resolve;
  });
}

export function setApiConnection(url: string, token: string) {
  baseUrl = url.trim().replace(/\/+$/, "");
  sessionToken = token.trim() || keptToken(baseUrl);
  if (baseUrl) markConnected();
}

const APP_TOKEN = "rf-app-token";

/** The token of a sign-in at this address; a reload of the window keeps it. */
function keptToken(url: string): string {
  if (!isTauri()) return "";
  try {
    const kept = JSON.parse(sessionStorage.getItem(APP_TOKEN) || "null");
    return kept?.url === url && typeof kept.token === "string" ? kept.token : "";
  } catch {
    return "";
  }
}

/** The desktop app has no cookies at an RF it did not start (its page has another address),
 * so that RF gives it a token instead. ``""`` forgets it. */
export function adoptAppToken(token: string, keep = false) {
  if (!isTauri()) return;
  sessionToken = token;
  if (token && keep) sessionStorage.setItem(APP_TOKEN, JSON.stringify({ url: baseUrl, token }));
  else sessionStorage.removeItem(APP_TOKEN);
}

export function setApiLocale(locale: string) {
  activeLocale = locale || "en";
}

export function setUnauthorizedHandler(fn: () => void) {
  onUnauthorized = fn;
}

/** Whether the backend's address is known. A browser's page comes from the backend itself. */
export const hasBackend = (): boolean => Boolean(baseUrl) || !isTauri();

export function getApiBaseUrl(): string {
  if (baseUrl) return baseUrl;
  if (typeof window !== "undefined") return window.location.origin;
  return "http://127.0.0.1:7860";
}

export function getSessionToken(): string {
  return sessionToken;
}

const LOOPBACK = /^(127\.0\.0\.1|localhost|\[::1\])$/;

/** A full address of RF's own API, as it is reached now. A draft may still hold one from
 * before a restart of the backend, which gave it another port and token. */
function ownAddress(address: string): string | null {
  if (!/^https?:/.test(address)) return null;
  let url: URL;
  let base: URL;
  try {
    url = new URL(address);
    base = new URL(getApiBaseUrl());
  } catch {
    return null;
  }
  // Behind a proxy RF may live in a folder of the site.
  const inFolder = base.pathname.replace(/\/$/, "");
  const folder = url.pathname.startsWith(`${inFolder}/api/v1/`) ? inFolder : "";
  if (!url.pathname.startsWith(`${folder}/api/v1/`)) return null;
  if (url.host !== base.host && !(LOOPBACK.test(url.hostname) && url.searchParams.has("token")))
    return null;
  url.searchParams.delete("token");
  if (sessionToken) url.searchParams.set("token", sessionToken);
  return `${getApiBaseUrl()}${url.pathname.slice(folder.length)}${url.search}`;
}

export function mediaUrl(path: string, opts?: { thumb?: boolean }): string {
  if (!path) return "";
  if (
    path.startsWith("http://") ||
    path.startsWith("https://") ||
    path.startsWith("data:") ||
    path.startsWith("blob:")
  ) {
    return ownAddress(path) ?? path;
  }
  const normalized = path.startsWith("/api/")
    ? `${getApiBaseUrl()}${path}`
    : `${getApiBaseUrl()}/api/v1/media/file?path=${encodeURIComponent(path)}${opts?.thumb ? "&thumb=1" : ""}`;
  if (sessionToken && !normalized.includes("token=")) {
    const sep = normalized.includes("?") ? "&" : "?";
    return `${normalized}${sep}token=${encodeURIComponent(sessionToken)}`;
  }
  return normalized;
}

export async function invokeTauri<T>(
  cmd: string,
  args?: Record<string, unknown> | Uint8Array,
  options?: { headers: Record<string, string> },
): Promise<T> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<T>(cmd, args, options);
}

export async function getBackendInfo(): Promise<BackendInfo> {
  if (isTauri()) {
    return invokeTauri<BackendInfo>("get_backend_info");
  }
  return {
    url: window.location.origin,
    token: "",
    status: "ready",
    is_remote: false,
    error: null,
    logs: [],
  };
}

/** A browser cannot open the PC's own folder window: the path is typed. */
async function askForPath(title: string, text: string, value = ""): Promise<string | null> {
  const [{ ask }, { useAppStore }] = await Promise.all([
    import("@/lib/ask"),
    import("@/stores/useAppStore"),
  ]);
  const t = (message: string) => useAppStore.getState().messages[message] ?? message;
  return ask({
    title: t(title),
    text: t(text),
    field: { label: t("Path"), value },
    actions: [{ value: "use", label: t("Use this path") }],
  });
}

const askForFolder = (value?: string) =>
  askForPath(
    "Choose a folder",
    "Type the folder's full path on the PC that runs RuinedFooocus.",
    value,
  );

export async function pickFolder(defaultPath?: string): Promise<string | null> {
  if (isTauri()) {
    const { open } = await import("@tauri-apps/plugin-dialog");
    const selected = await open({ directory: true, multiple: false, defaultPath });
    return typeof selected === "string" ? selected : null;
  }
  return askForFolder(defaultPath);
}

/** A folder on the PC that runs RF. With RF on another PC, this one's folder window would
 * show the wrong disks: the path is typed. */
export const pickServerFolder = (remote: boolean, defaultPath?: string): Promise<string | null> =>
  remote ? askForFolder(defaultPath) : pickFolder(defaultPath);

export async function pickFile(
  filters?: Array<{ name: string; extensions: string[] }>,
  defaultPath?: string,
): Promise<string | null> {
  if (isTauri()) {
    const { open } = await import("@tauri-apps/plugin-dialog");
    const selected = await open({ directory: false, multiple: false, defaultPath, filters });
    return typeof selected === "string" ? selected : null;
  }
  return askForPath(
    "Choose a file",
    "Type the file's full path on the PC that runs RuinedFooocus.",
    defaultPath,
  );
}

/** The headers of a request that doesn't go through apiFetch (streams, sound). */
export const requestHeaders = (contentType: string): Record<string, string> => ({
  "Content-Type": contentType,
  "X-RF-Locale": activeLocale,
  ...(sessionToken ? { "X-RF-Token": sessionToken } : {}),
});

/** FastAPI's own checks answer with a list of {loc, msg}: as one readable line. */
export function errorText(detail: unknown): string | null {
  if (typeof detail === "string") return detail;
  if (!Array.isArray(detail)) return null;
  const parts = detail.map((item: { loc?: unknown[]; msg?: string }) =>
    [item?.loc?.filter((part) => part !== "body").join("."), item?.msg].filter(Boolean).join(": "),
  );
  return parts.filter(Boolean).join("; ") || null;
}

/** Ask a backend who we are there before leaving the present one. Throws with the reason. */
export async function checkBackend(address: string, token: string): Promise<void> {
  const url = address.trim().replace(/\/+$/, "");
  let answer: Response;
  try {
    answer = await fetch(`${url}/api/v1/auth/me`, {
      headers: token.trim() ? { "X-RF-Token": token.trim() } : {},
      signal: AbortSignal.timeout(10_000),
    });
  } catch {
    throw new Error("No RuinedFooocus answers at this address.");
  }
  const body = (await answer.json().catch(() => null)) as {
    authenticated?: unknown;
    login_required?: unknown;
  } | null;
  if (!answer.ok || !body || !("authenticated" in body)) {
    throw new Error("No RuinedFooocus answers at this address.");
  }
  // With accounts the page asks for a name and password; without them only a token opens it.
  if (!body.authenticated && !body.login_required)
    throw new Error("This RuinedFooocus needs its token. Enter it and connect again.");
}

export async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  // Wait first: the token comes with the address, and a request sent without it
  // is refused as unauthenticated.
  if (!path.startsWith("http") && !baseUrl && isTauri()) await connected;
  const headers = new Headers(init.headers || {});
  if (sessionToken) {
    headers.set("X-RF-Token", sessionToken);
  }
  headers.set("X-RF-Locale", activeLocale);
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const url = path.startsWith("http") ? path : `${getApiBaseUrl()}${path}`;
  const resp = await fetch(url, { ...init, headers, credentials: "include" }).catch((err) => {
    // The browser's own words for a lost connection ("Failed to fetch") help nobody.
    if (err instanceof TypeError)
      throw new Error(
        "RuinedFooocus does not answer. Check that it is still running, then try again.",
      );
    throw err;
  });
  if (resp.status === 401 && !path.startsWith("/api/v1/auth/") && onUnauthorized) {
    onUnauthorized();
  }
  if (!resp.ok) {
    let message = `${resp.status} ${resp.statusText}`;
    try {
      const body = await resp.json();
      message = errorText(body?.detail) || body?.error?.message || message;
    } catch {
      // ignore non-json error
    }
    // The status lets callers tell a missing file (404) from other failures.
    throw Object.assign(new Error(message), { status: resp.status });
  }
  if (resp.status === 204) {
    return undefined as T;
  }
  if ((resp.headers.get("content-type") || "").includes("text/html")) {
    throw new Error("The backend is not reachable yet.");
  }
  return (await resp.json()) as T;
}

export async function uploadMedia(file: File): Promise<{
  filename: string;
  path: string;
  url: string;
  width?: number;
  height?: number;
}> {
  const form = new FormData();
  form.append("file", file);
  return apiFetch("/api/v1/media/upload", {
    method: "POST",
    body: form,
  });
}
