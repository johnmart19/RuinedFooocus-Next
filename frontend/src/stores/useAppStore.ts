import { ask } from "@/lib/ask";
import { stillRunning } from "@/lib/stillRunning";
import { create } from "zustand";
import { streamPlayer } from "@/lib/streamPlayer";
import { notifyInBackground } from "@/api/notify";
import {
  adoptAppToken,
  apiFetch,
  checkBackend,
  invokeTauri,
  getBackendInfo,
  isTauri,
  mediaUrl,
  setApiConnection,
  clearApiConnection,
  setApiLocale,
  setUnauthorizedHandler,
} from "@/api/client";
import { appendRawConsoleLog } from "@/lib/consoleLogs";
import { backendWs } from "@/api/ws";
import { classifyCheckpoint, needsOwnMedia, type WorkspaceId } from "@/lib/workspaceCapabilities";
import { applyLook, readLook, type Look } from "@/lib/themes";
import { useWorkspaceStore } from "@/stores/useWorkspaceStore";
import type {
  AppTab,
  BackendInfo,
  BootstrapPayload,
  DownloadItem,
  GenerationJob,
} from "@/api/types";
import { errorWords } from "@/lib/errorWords";
import { failedTogether, failureWords, type FailureNote } from "@/lib/failedDownloads";
import {
  addJob,
  applyJobEvent,
  headlineJob,
  isActive,
  loseJob,
  refreshJob,
  type JobMap,
} from "@/lib/jobs";

interface ToastItem {
  id: string;
  kind: "info" | "success" | "warning" | "error";
  message: string;
}

interface AppState {
  activeTab: AppTab;
  /** The image Editor is running an action (its runs are requests, not jobs). */
  editorBusy: boolean;
  setEditorBusy: (busy: boolean) => void;
  /** The chosen theme and how it is drawn (Settings > Appearance). */
  look: Look;
  fontScale: number;
  /** Mature models and previews are shown as they are; off until the user turns it on. */
  showMature: boolean;
  setShowMature: (show: boolean) => void;
  locale: string;
  messages: Record<string, string>;
  backend: BackendInfo;
  bootstrap: BootstrapPayload | null;
  bootstrapping: boolean;
  loginRequired: boolean;
  /** API & Security locks the desktop window until an owner password is entered. */
  appLocked: boolean;
  /** The account this browser signed in with; null for the desktop's own session. */
  account: string | null;
  signOut: () => Promise<void>;
  consoleOpen: boolean;
  downloadsOpen: boolean;
  setDownloadsOpen: (open: boolean) => void;
  toasts: ToastItem[];
  /** Every recent job by id; pages pick their own (`latestJob`). */
  jobs: JobMap;
  /** What the app-wide indicator follows: the newest running job. */
  activeJob: GenerationJob | null;
  /** How many jobs finished since the page loaded: the Gallery refreshes with it. */
  finishedJobs: number;
  downloads: Record<string, DownloadItem>;
  pendingEditorPath: string | null;
  /** An edit model picked elsewhere (Models, a result's settings), for the Editor. */
  pendingEditorSetup: {
    checkpoint: string;
    template: string;
    prompt: string;
    negative: string;
  } | null;
  pendingCreateReplay: Record<string, unknown> | null;
  artworkTick: number;
  chatStatusTick: number;
  /** A chat reply is being written, whichever page is shown. */
  chatReplying: boolean;
  /** The other PC the desktop app connects to when it starts, or null. */
  startRemote: string | null;
  setStartRemote: (url: string | null) => Promise<void>;
  /** Use the RF on another PC; throws with the reason when it cannot be used. */
  connectRemote: (url: string, token: string, atStart: boolean) => Promise<boolean>;
  /** Ask the other PC chosen for the start again. */
  retryRemote: () => Promise<void>;
  /** The desktop app's own backend: a restart, or the way back from another PC. False when
   * the user kept what is running. */
  restartHere: () => Promise<boolean>;

  setTab: (tab: AppTab) => void;
  /** The Models page's media tab to open next (3D, Video...), set by "More models". */
  modelsMedia: string | null;
  openModels: (
    media: string,
    download?: boolean,
    source?: string,
    filter?: { category?: string; base?: string; template?: string },
  ) => void;
  /** The chat model Chat should pick, a new object for each request. */
  chatModelRequest: { model: string } | null;
  chatWith: (model: string) => void;
  modelsDownload: boolean;
  /** The download source to open with modelsMedia (Audio.cpp for its engine). */
  modelsSource: string | null;
  /** A Civitai type and model family to open with (LoRAs for the selected model), or the
   * one workflow whose details to open. */
  modelsFilter: { category?: string; base?: string; template?: string } | null;
  setLook: (change: Partial<Look>) => void;
  setFontScale: (scale: number) => void;
  setConsoleOpen: (open: boolean) => void;
  clearBackendLogs: () => void;
  /** Lines read from GET /api/v1/console (browser mode). */
  appendBackendLogs: (lines: string[]) => void;
  pushToast: (kind: ToastItem["kind"], message: string) => void;
  dismissToast: (id: string) => void;
  dismissDownload: (id: string) => void;
  pauseDownload: (id: string) => Promise<void>;
  resumeDownload: (id: string) => Promise<void>;
  cancelDownload: (id: string) => Promise<void>;
  retryDownload: (id: string) => Promise<void>;
  clearFinishedDownloads: () => void;
  clearPendingEditorSetup: () => void;
  openInEditor: (path: string) => void;
  clearPendingEditorPath: () => void;
  replayInCreate: (setup: Record<string, unknown>) => void;
  clearPendingCreateReplay: () => void;
  changeLocale: (locale: string) => Promise<void>;
  initApp: () => Promise<void>;
  /** Load the page's data again; false when the backend did not answer. */
  refreshBootstrap: () => Promise<boolean>;
  toggleOffline: () => Promise<void>;
  trackJob: (job: GenerationJob) => void;
}

/** Jobs being fetched because only their events were seen. */
const lookingUp = new Set<number>();

/** The job map and the indicator's job derived from it. */
function withJobs(jobs: JobMap): { jobs: JobMap; activeJob: GenerationJob | null } {
  return { jobs, activeJob: headlineJob(jobs) };
}

const TABS: readonly AppTab[] = [
  "images",
  "video",
  "3d",
  "audio",
  "gallery",
  "models",
  "chat",
  "settings",
];

/** The page the app was last on, so a reload or a new window returns to it. */
function savedTab(): AppTab {
  const saved = localStorage.getItem("rf_tab") as AppTab | null;
  return saved && TABS.includes(saved) ? saved : "images";
}

// Every change of page is remembered, whoever makes it.
queueMicrotask(() =>
  useAppStore.subscribe((state, previous) => {
    if (state.activeTab !== previous.activeTab) localStorage.setItem("rf_tab", state.activeTab);
  }),
);

const savedLook = readLook(localStorage.getItem("rf_look"), localStorage.getItem("rf_theme"));
const systemMode = window.matchMedia("(prefers-color-scheme: dark)");
const savedScale = Number(localStorage.getItem("rf_font_scale") || "1") || 1;
const savedMature = localStorage.getItem("rf_show_mature") === "1";
if (typeof document !== "undefined")
  document.documentElement.dataset.mature = savedMature ? "shown" : "hidden";
let bootstrapTurn = 0;
let localeTurn = 0;
let downloadReload: number | undefined;
let failureNotes: FailureNote[] = [];

const savedLocale = localStorage.getItem("rf_locale") || "en";

applyLook(savedLook, systemMode.matches);
document.documentElement.style.setProperty("--rf-font-scale", String(savedScale));
setApiLocale(savedLocale);

const HISTORY_KEY = "rf_dismissed_downloads";

function hiddenDownloads(): Set<string> {
  try {
    const ids: unknown = JSON.parse(sessionStorage.getItem(HISTORY_KEY) || "[]");
    return new Set(Array.isArray(ids) ? ids.filter((id) => typeof id === "string") : []);
  } catch {
    return new Set();
  }
}

function rememberHiddenDownloads(ids: string[]) {
  if (!ids.length) return;
  try {
    sessionStorage.setItem(
      HISTORY_KEY,
      JSON.stringify([...new Set([...hiddenDownloads(), ...ids])].slice(-500)),
    );
  } catch {
    // The current list can still be cleared if browser storage is unavailable.
  }
}

function downloadMap(items: DownloadItem[]) {
  const hidden = hiddenDownloads();
  return Object.fromEntries(
    items
      .filter(
        (item) => !hidden.has(item.id) || item.status === "downloading" || item.status === "paused",
      )
      .map((item) => [item.id, item]),
  );
}

/** t() for code outside components: the text in the loaded language, with values. */
function tr(messages: Record<string, string>, text: string, vars?: Record<string, string>) {
  let resolved = messages[text] ?? text;
  for (const [key, value] of Object.entries(vars || {})) {
    resolved = resolved.replaceAll(`{${key}}`, value);
  }
  return resolved;
}

/** Ending this PC's backend stops what it does: asked first, as when the app closes. */
async function mayStop(state: AppState): Promise<boolean> {
  if (!isTauri() || state.backend.is_remote || state.backend.status !== "ready") return true;
  const t = (text: string) => tr(state.messages, text);
  const items = stillRunning(state, t);
  if (!items.length) return true;
  const choice = await ask({
    title: t("Something is still running"),
    text: t("This stops it."),
    items,
    keep: t("Keep running"),
    actions: [{ value: "go", label: t("Continue anyway"), tone: "danger" }],
  });
  return choice === "go";
}

export const useAppStore = create<AppState>((set, get) => ({
  activeTab: savedTab(),
  editorBusy: false,
  setEditorBusy: (busy) => set({ editorBusy: busy }),
  look: savedLook,
  fontScale: savedScale,
  showMature: savedMature,
  setShowMature: (show) => {
    localStorage.setItem("rf_show_mature", show ? "1" : "0");
    document.documentElement.dataset.mature = show ? "shown" : "hidden";
    set({ showMature: show });
  },
  locale: savedLocale,
  messages: {},
  backend: {
    url: "",
    token: "",
    status: isTauri() ? "starting" : "ready",
    is_remote: false,
    error: null,
    logs: [],
  },
  bootstrap: null,
  bootstrapping: true,
  loginRequired: false,
  appLocked: false,
  account: null,
  signOut: async () => {
    try {
      await apiFetch("/api/v1/auth/logout", { method: "POST" });
    } catch (err) {
      get().pushToast("error", err instanceof Error ? err.message : String(err));
    } finally {
      adoptAppToken("");
      backendWs.disconnect();
      set({ account: null, bootstrap: null, loginRequired: true });
    }
  },
  consoleOpen: false,
  downloadsOpen: false,
  setDownloadsOpen: (open) => set({ downloadsOpen: open }),
  toasts: [],
  jobs: {},
  activeJob: null,
  finishedJobs: 0,
  downloads: {},
  pendingEditorPath: null,
  pendingEditorSetup: null,
  pendingCreateReplay: null,
  artworkTick: 0,
  chatStatusTick: 0,
  chatReplying: false,
  startRemote: null,
  setStartRemote: async (url) => {
    set({ startRemote: await invokeTauri<string | null>("set_start_remote", { url }) });
  },
  connectRemote: async (url, token, atStart) => {
    if (!(await mayStop(get()))) return false;
    await checkBackend(url, token);
    if (isTauri()) {
      const updated = await invokeTauri<BackendInfo>("connect_remote_backend", { url, token });
      set({ backend: updated });
      if (atStart || get().startRemote) await get().setStartRemote(atStart ? url : null);
    }
    setApiConnection(url, token);
    return get().refreshBootstrap();
  },
  retryRemote: async () => {
    const { url } = get().backend;
    set((s) => ({ backend: { ...s.backend, status: "starting", error: null } }));
    // Meanwhile the user may have gone back to this PC, or to another address.
    const waits = () => {
      const { backend } = get();
      return backend.is_remote && backend.status === "starting" && backend.url === url;
    };
    try {
      await checkBackend(url, "");
      if (waits()) await invokeTauri("connect_remote_backend", { url, token: "" });
    } catch (err) {
      const error = err instanceof Error ? err.message : String(err);
      if (waits()) set((s) => ({ backend: { ...s.backend, status: "error", error } }));
    }
  },
  restartHere: async () => {
    if (!(await mayStop(get()))) return false;
    const updated = await invokeTauri<BackendInfo>("restart_backend");
    // A sign-in asked for by another PC is over; this one says for itself whether it needs one.
    set({ backend: updated, loginRequired: false });
    return true;
  },

  setTab: (tab) => set({ activeTab: tab }),
  modelsMedia: null,
  modelsDownload: false,
  modelsSource: null,
  modelsFilter: null,
  chatModelRequest: null,
  chatWith: (model) => set({ activeTab: "chat", chatModelRequest: { model } }),
  openModels: (media, download = true, source, filter) =>
    set({
      activeTab: "models",
      modelsMedia: media,
      modelsDownload: download,
      modelsSource: source ?? null,
      modelsFilter: filter ?? null,
    }),

  setLook: (change) => {
    const look = { ...get().look, ...change };
    localStorage.setItem("rf_look", JSON.stringify(look));
    applyLook(look, systemMode.matches);
    set({ look });
  },

  setFontScale: (scale) => {
    const clamped = Math.min(1.3, Math.max(0.85, scale));
    localStorage.setItem("rf_font_scale", String(clamped));
    document.documentElement.style.setProperty("--rf-font-scale", String(clamped));
    set({ fontScale: clamped });
  },

  setConsoleOpen: (open) => set({ consoleOpen: open }),
  clearBackendLogs: () => set((s) => ({ backend: { ...s.backend, logs: [] } })),
  appendBackendLogs: (lines) =>
    set((s) => ({
      backend: {
        ...s.backend,
        logs: lines.reduce<string[]>((acc, line) => appendRawConsoleLog(acc, line), s.backend.logs),
      },
    })),
  pushToast: (kind, message) => {
    // A fixed English message (an error fallback, a server message) shows in the
    // user's language when it is registered; callers with values pass t() text.
    message = errorWords((text) => get().messages[text] ?? text, message);
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    set((s) => ({ toasts: [...s.toasts.slice(-4), { id, kind, message }] }));
    window.setTimeout(() => get().dismissToast(id), kind === "error" ? 10000 : 4500);
  },

  dismissToast: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),

  dismissDownload: (id) =>
    set((s) => {
      const next = { ...s.downloads };
      delete next[id];
      rememberHiddenDownloads([id]);
      return { downloads: next };
    }),

  pauseDownload: async (id) => {
    try {
      const res = await apiFetch<{ download: DownloadItem }>(
        `/api/v1/models/downloads/${encodeURIComponent(id)}/pause`,
        { method: "POST" },
      );
      if (res?.download) {
        set((s) => ({ downloads: { ...s.downloads, [id]: res.download } }));
      }
    } catch (err) {
      get().pushToast("error", err instanceof Error ? err.message : "Could not pause download.");
    }
  },

  resumeDownload: async (id) => {
    try {
      const res = await apiFetch<{ download: DownloadItem }>(
        `/api/v1/models/downloads/${encodeURIComponent(id)}/resume`,
        { method: "POST" },
      );
      if (res?.download) {
        set((s) => ({ downloads: { ...s.downloads, [id]: res.download } }));
      }
    } catch (err) {
      get().pushToast("error", err instanceof Error ? err.message : "Could not resume download.");
    }
  },

  cancelDownload: async (id) => {
    try {
      await apiFetch(`/api/v1/models/downloads/${encodeURIComponent(id)}`, { method: "DELETE" });
    } catch (err) {
      get().pushToast("error", err instanceof Error ? err.message : "Could not stop download.");
    }
  },

  retryDownload: async (id) => {
    try {
      const res = await apiFetch<{ download: DownloadItem | null }>(
        `/api/v1/models/downloads/${encodeURIComponent(id)}/retry`,
        { method: "POST" },
      );
      set((s) => {
        const next = { ...s.downloads };
        // An entry for a model's missing files is replaced by an entry for each file.
        if (res?.download) next[id] = res.download;
        else delete next[id];
        return { downloads: next };
      });
    } catch (err) {
      get().pushToast("error", err instanceof Error ? err.message : "Could not retry download.");
    }
  },

  clearFinishedDownloads: () =>
    set((s) => {
      const next: Record<string, DownloadItem> = {};
      const finished: string[] = [];
      for (const [id, item] of Object.entries(s.downloads)) {
        if (item.status === "downloading" || item.status === "paused") next[id] = item;
        else finished.push(id);
      }
      rememberHiddenDownloads(finished);
      return { downloads: next };
    }),

  toggleOffline: async () => {
    const current = Boolean(get().bootstrap?.health?.offline);
    try {
      const health = await apiFetch<BootstrapPayload["health"]>("/api/v1/system/offline", {
        method: "POST",
        body: JSON.stringify({ offline: !current }),
      });
      set((s) => (s.bootstrap ? { bootstrap: { ...s.bootstrap, health } } : s));
      get().pushToast(
        "info",
        health.offline ? "Switched to Offline mode." : "Switched to Online mode.",
      );
      if (!health.offline) {
        get().refreshBootstrap();
      }
    } catch (err) {
      get().pushToast("error", err instanceof Error ? err.message : "Could not change mode.");
    }
  },

  openInEditor: (path) => {
    const ext = path.split("?")[0].split(".").pop()?.toLowerCase() || "";
    const ws = useWorkspaceStore.getState();
    const kind: "video" | "audio" | "3d" | null = [
      "mp4",
      "webm",
      "mov",
      "mkv",
      "avi",
      "gif",
    ].includes(ext)
      ? "video"
      : ["flac", "mp3", "opus", "ogg", "wav", "m4a"].includes(ext)
        ? "audio"
        : [
              "glb",
              "gltf",
              "obj",
              "ply",
              "stl",
              "fbx",
              "3mf",
              "spz",
              "splat",
              "ksplat",
              "sog",
            ].includes(ext)
          ? "3d"
          : null;

    if (kind) {
      ws.setMediaSource(kind, {
        kind,
        path,
        url: mediaUrl(path),
        filename: path.split(/[\\/]/).pop() || path,
      });
      ws.setWorkspaceTask(kind, "process");
      set({ activeTab: kind });
      return;
    }

    ws.setWorkspaceTask("images", "process");
    set({ pendingEditorPath: path, activeTab: "images" });
  },
  clearPendingEditorPath: () => set({ pendingEditorPath: null }),
  clearPendingEditorSetup: () => set({ pendingEditorSetup: null }),

  replayInCreate: (setup) => {
    const ckpt =
      typeof setup.base_model_name === "string" && setup.base_model_name
        ? setup.base_model_name
        : typeof setup.checkpoint === "string"
          ? setup.checkpoint
          : "";
    let target: { workspace: WorkspaceId; audioEngine?: "comfyui" | "audiocpp" } =
      classifyCheckpoint(ckpt, get().bootstrap);
    if (!ckpt) {
      if (setup.media_video) target = { workspace: "video" };
      else if (setup.media_model) target = { workspace: "3d" };
      else if (setup.media_audio) target = { workspace: "audio", audioEngine: "comfyui" };
    }
    const ws = useWorkspaceStore.getState();
    if (target.audioEngine) ws.setAudioEngine(target.audioEngine);
    const model = get().bootstrap?.checkpoints?.find((c) => c.value === ckpt);
    if (model && needsOwnMedia(model)) {
      // An edit model or a video upscaler: its page is Edit or Process, not Generate.
      const text = (value: unknown) => (typeof value === "string" ? value : "");
      ws.setWorkspaceTask(target.workspace, "process");
      set({
        activeTab: target.workspace,
        pendingEditorSetup:
          target.workspace === "images"
            ? {
                checkpoint: ckpt,
                template: text(setup.comfy_template),
                prompt: text(setup.prompt),
                negative: text(setup.negative_prompt ?? setup.negative),
              }
            : null,
      });
      return;
    }
    ws.setWorkspaceTask(target.workspace, "generate");
    set({ pendingCreateReplay: setup, activeTab: target.workspace });
  },
  clearPendingCreateReplay: () => set({ pendingCreateReplay: null }),

  trackJob: (job) => set((s) => withJobs(addJob(s.jobs, job))),

  changeLocale: async (locale) => {
    localStorage.setItem("rf_locale", locale);
    setApiLocale(locale);
    const turn = ++localeTurn;
    try {
      const cat = await apiFetch<{ locale: string; messages: Record<string, string> }>(
        `/api/v1/i18n/${encodeURIComponent(locale)}`,
      );
      if (turn === localeTurn) set({ locale: cat.locale, messages: cat.messages });
    } catch {
      if (turn === localeTurn) set({ locale });
    }
  },

  refreshBootstrap: async () => {
    set({ bootstrapping: true });
    // Several at once (a model's files finishing together): only the newest counts.
    const turn = ++bootstrapTurn;
    const language = localeTurn;
    try {
      const me = await apiFetch<{
        authenticated: boolean;
        login_required: boolean;
        desktop_lock?: boolean;
        account?: string | null;
        token?: string;
      }>("/api/v1/auth/me");
      if (me.token) adoptAppToken(me.token);
      set({
        appLocked: isTauri() && Boolean(me.desktop_lock) && !sessionStorage.getItem("rf-unlocked"),
        account: me.account ?? null,
      });
      if (me.login_required) {
        set({ loginRequired: true, bootstrapping: false });
        return true;
      }
      const data = await apiFetch<BootstrapPayload>(
        "/api/v1/bootstrap?include_prompt_models=false",
      );
      if (turn !== bootstrapTurn) return true;
      set({
        bootstrap: data,
        // Another language was chosen meanwhile: its words are on the page already.
        ...(language === localeTurn ? { messages: data.locale?.messages || {} } : {}),
        loginRequired: false,
        bootstrapping: false,
      });
      backendWs.connect();
      // Recent jobs (the server keeps them): after a reload or a new window the
      // last results are still on their pages and a running job is still shown.
      void apiFetch<{ jobs: GenerationJob[] }>("/api/v1/generation/jobs")
        .then(({ jobs }) =>
          set((s) => withJobs(jobs.reduce((all, job) => refreshJob(all, job), s.jobs))),
        )
        .catch(() => {});
      void apiFetch<{ downloads: DownloadItem[] }>("/api/v1/models/downloads")
        .then(({ downloads }) => {
          set({ downloads: downloadMap(downloads || []) });
        })
        .catch(() => {});
      return true;
    } catch (err) {
      if (turn !== bootstrapTurn) return false;
      const error = err instanceof Error ? err.message : "Failed to connect to backend.";
      set({ bootstrapping: false });
      if (isTauri() && get().backend.is_remote && !get().bootstrap)
        // Nothing of the other PC is here: the start page offers another try and this PC.
        set((s) => ({ backend: { ...s.backend, status: "error", error } }));
      else get().pushToast("error", error);
      return false;
    }
  },

  initApp: async () => {
    let checkingLogin: Promise<void> | null = null;
    setUnauthorizedHandler(() => {
      // A failed request can come from a provider or a stale backend session.
      // The backend's auth status decides whether the UI should ask for credentials.
      if (checkingLogin) return;
      checkingLogin = apiFetch<{ login_required: boolean }>("/api/v1/auth/me")
        .then((me) => set({ loginRequired: me.login_required === true }))
        .catch(() => {})
        .finally(() => {
          checkingLogin = null;
        });
    });

    backendWs.subscribe((event) => {
      const { type, payload } = event;
      if (type === "system.connected") {
        // After a reconnect, a finish event may have been missed: ask for each live job.
        for (const job of Object.values(get().jobs)) {
          if (!isActive(job)) continue;
          void apiFetch<GenerationJob>(`/api/v1/generation/jobs/${job.job_id}`)
            .then((fresh) => set((s) => withJobs(refreshJob(s.jobs, fresh))))
            .catch((error: { status?: number }) => {
              // Restarted meanwhile: it would show as running for ever.
              if (error?.status === 404) set((s) => withJobs(loseJob(s.jobs, job.job_id)));
            });
        }
        void apiFetch<{ downloads: DownloadItem[] }>("/api/v1/models/downloads")
          .then(({ downloads }) => {
            set({ downloads: downloadMap(downloads || []) });
          })
          .catch(() => {});
      } else if (type === "job.audio") {
        // Speech played while it generates (audio.cpp streaming).
        if (typeof payload.audio === "string") {
          streamPlayer.push(Number(payload.job_id), Number(payload.index || 0), payload.audio);
        }
      } else if (type.startsWith("job.")) {
        const id = Number(payload.job_id);
        if (type === "job.queued") streamPlayer.begin(id);
        const known = Boolean(get().jobs[id]?.checkpoint);
        set((s) => {
          const jobs = applyJobEvent(s.jobs, type, payload, event.timestamp);
          return {
            ...withJobs(jobs),
            ...(type === "job.completed" ? { finishedJobs: s.finishedJobs + 1 } : {}),
          };
        });
        // A job queued before this page loaded: learn its model, so the right
        // workspace shows it.
        if (!known && type !== "job.queued" && Number.isFinite(id) && !lookingUp.has(id)) {
          lookingUp.add(id);
          void apiFetch<GenerationJob>(`/api/v1/generation/jobs/${id}`)
            .then((fresh) => set((s) => withJobs(refreshJob(s.jobs, fresh))))
            .catch(() => {})
            .finally(() => lookingUp.delete(id));
        }
        const t = (text: string) => get().messages[text] ?? text;
        if (type === "job.completed") {
          const done = Array.isArray(payload.images)
            ? (payload.images as GenerationJob["images"])
            : [];
          const kinds = new Set(done.map((item) => item.kind || "image"));
          void notifyInBackground(
            "RuinedFooocus",
            t(
              kinds.size === 1 && kinds.has("image")
                ? "Your images are ready."
                : "Your results are ready.",
            ),
          );
        } else if (type === "job.notice") {
          get().pushToast("info", String(payload.notice || ""));
        } else if (type === "job.failed" || type === "job.cancelled") {
          streamPlayer.stop(id);
          if (type === "job.failed") {
            const err = String(payload.error || "Failed");
            get().pushToast("error", err);
            void notifyInBackground(t("Generation failed"), errorWords(t, err));
          }
        }
      } else if (type.startsWith("download.")) {
        const id = String(payload.id || "");
        if (!id) return;
        const nextStatus: DownloadItem["status"] =
          type === "download.completed"
            ? "completed"
            : type === "download.cancelled"
              ? "cancelled"
              : type === "download.failed"
                ? "failed"
                : type === "download.paused"
                  ? "paused"
                  : "downloading";
        set((s) => {
          const prev = s.downloads[id];
          return {
            downloads: {
              ...s.downloads,
              [id]: {
                ...(prev || {
                  id,
                  filename: String(payload.filename || ""),
                  destination: String(payload.destination || ""),
                  url: "",
                  received_bytes: 0,
                  total_bytes: 0,
                  bytes_per_sec: 0,
                  progress: 0,
                  error: null,
                }),
                filename: String(payload.filename || prev?.filename || ""),
                destination: String(payload.destination || prev?.destination || ""),
                status: nextStatus,
                can_pause:
                  typeof payload.can_pause === "boolean" ? payload.can_pause : prev?.can_pause,
                queued:
                  nextStatus === "downloading" &&
                  (type === "download.queued" || payload.queued === true),
                received_bytes:
                  typeof payload.received_bytes === "number"
                    ? payload.received_bytes
                    : prev?.received_bytes || 0,
                total_bytes:
                  typeof payload.total_bytes === "number"
                    ? payload.total_bytes
                    : prev?.total_bytes || 0,
                bytes_per_sec:
                  nextStatus === "downloading"
                    ? typeof payload.bytes_per_sec === "number"
                      ? payload.bytes_per_sec
                      : prev?.bytes_per_sec || 0
                    : 0,
                progress:
                  type === "download.completed"
                    ? 1
                    : typeof payload.progress === "number"
                      ? payload.progress
                      : prev?.progress || 0,
                error: payload.error ? String(payload.error) : null,
                parents: Array.isArray(payload.parents)
                  ? payload.parents.map(String)
                  : prev?.parents,
              },
            },
          };
        });
        if (type === "download.completed") {
          get().pushToast(
            "success",
            tr(get().messages, "Downloaded {name}", { name: String(payload.filename || "") }),
          );
          // A model of several files finishes them close together: one reload for all.
          clearTimeout(downloadReload);
          downloadReload = window.setTimeout(() => void get().refreshBootstrap(), 600);
        } else if (type === "download.failed") {
          // Files that fail for the same reason share one message while it shows.
          const showing = new Set(get().toasts.map((toast) => toast.id));
          failureNotes = failureNotes.filter((note) => showing.has(note.toast));
          const { note, files } = failedTogether(failureNotes, {
            name: String(payload.filename || ""),
            error: String(payload.error || ""),
          });
          if (note) get().dismissToast(note.toast);
          const { name, error } = failureWords(files);
          get().pushToast(
            "error",
            tr(get().messages, "Download failed ({name}): {error}", {
              name,
              error: errorWords((text) => tr(get().messages, text), error),
            }),
          );
          const toast = get().toasts.at(-1)?.id ?? "";
          failureNotes = [...failureNotes.filter((other) => other !== note), { toast, files }];
        }
      } else if (type === "system.offline_changed") {
        const offline = Boolean(payload.offline);
        set((s) =>
          s.bootstrap
            ? { bootstrap: { ...s.bootstrap, health: { ...s.bootstrap.health, offline } } }
            : s,
        );
      } else if (type === "system.memory_released") {
        // RF freed its models on its own (idle, or another program needed memory).
        get().pushToast(
          "info",
          tr(get().messages, "{reason}: {models}", {
            reason: tr(get().messages, String(payload.reason || "Freed GPU memory")),
            models: (payload.unloaded as string[] | undefined)?.join(", ") || "",
          }),
        );
      } else if (type === "models.artwork_updated") {
        set((s) => ({ artworkTick: s.artworkTick + 1 }));
      } else if (type === "chat.documents_partly_read") {
        get().pushToast(
          "info",
          tr(
            get().messages,
            "This document is long: {percent}% is read so far. Ask again for a more exact answer.",
            { percent: String(payload.percent ?? 0) },
          ),
        );
      } else if (type.startsWith("chat.model_")) {
        set((s) => ({ chatStatusTick: s.chatStatusTick + 1 }));
        if (type === "chat.model_loaded") {
          get().pushToast("success", "Chat model loaded.");
        } else if (type === "chat.model_unloaded") {
          get().pushToast("info", "Chat model unloaded.");
        } else if (type === "chat.model_error" && payload.error) {
          get().pushToast("error", String(payload.error));
        }
      }
    });

    if (isTauri()) {
      const { listen } = await import("@tauri-apps/api/event");
      await listen<BackendInfo>("backend-status", (evt) => {
        const info = {
          ...evt.payload,
          logs: evt.payload.logs.reduce<string[]>(
            (acc, line) => appendRawConsoleLog(acc, line),
            [],
          ),
        };
        set({ backend: info });
        if (info.status === "ready") {
          setApiConnection(info.url, info.token);
          set({ loginRequired: false });
          get().refreshBootstrap();
        } else {
          clearApiConnection();
          if (info.status === "starting" && info.is_remote) void get().retryRemote();
        }
      });
      await listen<string>("backend-log", (evt) => {
        set((s) => ({
          backend: {
            ...s.backend,
            logs: appendRawConsoleLog(s.backend.logs, evt.payload),
          },
        }));
      });
    }

    if (isTauri())
      set({ startRemote: await invokeTauri<string | null>("get_start_remote").catch(() => null) });
    const rawInfo = await getBackendInfo();
    const info: BackendInfo = {
      ...rawInfo,
      logs: rawInfo.logs.reduce<string[]>((acc, line) => appendRawConsoleLog(acc, line), []),
    };
    set({ backend: info });
    if (info.status === "ready") {
      setApiConnection(info.url, info.token);
      await get().refreshBootstrap();
    } else if (info.status === "starting" && info.is_remote) {
      await get().retryRemote();
    }
  },
}));

// The page's language, for screen readers and the browser's own fonts and line breaks.
const nameLanguage = (locale: string) => {
  document.documentElement.lang = locale;
};
nameLanguage(savedLocale);
useAppStore.subscribe((state, before) => {
  if (state.locale !== before.locale) nameLanguage(state.locale);
});

// With "Follow the system", the theme changes with the system's mode.
systemMode.addEventListener("change", () =>
  applyLook(useAppStore.getState().look, systemMode.matches),
);
