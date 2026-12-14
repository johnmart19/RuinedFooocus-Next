import { create } from "zustand";
import { streamPlayer } from "@/lib/streamPlayer";
import { notifyInBackground } from "@/api/notify";
import {
  apiFetch,
  getBackendInfo,
  isTauri,
  setApiConnection,
  setApiLocale,
  setUnauthorizedHandler,
} from "@/api/client";
import { mediaUrl } from "@/api/client";
import { backendWs } from "@/api/ws";
import { classifyCheckpoint, type WorkspaceId } from "@/lib/workspaceCapabilities";
import { useWorkspaceStore } from "@/stores/useWorkspaceStore";
import type {
  AppTab,
  BackendInfo,
  BootstrapPayload,
  DownloadItem,
  GenerationJob,
  ThemeId,
} from "@/api/types";

export interface ToastItem {
  id: string;
  kind: "info" | "success" | "warning" | "error";
  message: string;
}

interface AppState {
  activeTab: AppTab;
  theme: ThemeId;
  fontScale: number;
  locale: string;
  messages: Record<string, string>;
  backend: BackendInfo;
  bootstrap: BootstrapPayload | null;
  bootstrapping: boolean;
  loginRequired: boolean;
  consoleOpen: boolean;
  toasts: ToastItem[];
  activeJob: GenerationJob | null;
  recentJobs: GenerationJob[];
  downloads: Record<string, DownloadItem>;
  pendingEditorPath: string | null;
  pendingCreateReplay: Record<string, unknown> | null;
  artworkTick: number;
  chatStatusTick: number;

  setTab: (tab: AppTab) => void;
  setTheme: (theme: ThemeId) => void;
  setFontScale: (scale: number) => void;
  setConsoleOpen: (open: boolean) => void;
  setLoginRequired: (required: boolean) => void;
  pushToast: (kind: ToastItem["kind"], message: string) => void;
  dismissToast: (id: string) => void;
  dismissDownload: (id: string) => void;
  openInEditor: (path: string) => void;
  clearPendingEditorPath: () => void;
  replayInCreate: (setup: Record<string, unknown>) => void;
  clearPendingCreateReplay: () => void;
  changeLocale: (locale: string) => Promise<void>;
  initApp: () => Promise<void>;
  refreshBootstrap: () => Promise<void>;
  toggleOffline: () => Promise<void>;
  setActiveJob: (job: GenerationJob | null) => void;
}

const savedTheme = (localStorage.getItem("rf_theme") as ThemeId) || "dark";
const savedScale = Number(localStorage.getItem("rf_font_scale") || "1") || 1;
const savedLocale = localStorage.getItem("rf_locale") || "en";

document.documentElement.setAttribute("data-theme", savedTheme);
document.documentElement.style.setProperty("--rf-font-scale", String(savedScale));
setApiLocale(savedLocale);

export const useAppStore = create<AppState>((set, get) => ({
  activeTab: "images",
  theme: savedTheme,
  fontScale: savedScale,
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
  consoleOpen: false,
  toasts: [],
  activeJob: null,
  recentJobs: [],
  downloads: {},
  pendingEditorPath: null,
  pendingCreateReplay: null,
  artworkTick: 0,
  chatStatusTick: 0,

  setTab: (tab) => set({ activeTab: tab }),

  setTheme: (theme) => {
    localStorage.setItem("rf_theme", theme);
    document.documentElement.setAttribute("data-theme", theme);
    set({ theme });
  },

  setFontScale: (scale) => {
    const clamped = Math.min(1.3, Math.max(0.85, scale));
    localStorage.setItem("rf_font_scale", String(clamped));
    document.documentElement.style.setProperty("--rf-font-scale", String(clamped));
    set({ fontScale: clamped });
  },

  setConsoleOpen: (open) => set({ consoleOpen: open }),
  setLoginRequired: (required) => set({ loginRequired: required }),

  pushToast: (kind, message) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    set((s) => ({ toasts: [...s.toasts.slice(-4), { id, kind, message }] }));
    window.setTimeout(() => get().dismissToast(id), kind === "error" ? 10000 : 4500);
  },

  dismissToast: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),

  dismissDownload: (id) =>
    set((s) => {
      const next = { ...s.downloads };
      delete next[id];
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
        : ["glb", "gltf", "obj", "ply", "stl", "fbx", "spz", "splat", "ksplat"].includes(ext)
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
    ws.setWorkspaceTask(target.workspace, "generate");
    set({ pendingCreateReplay: setup, activeTab: target.workspace });
  },
  clearPendingCreateReplay: () => set({ pendingCreateReplay: null }),

  setActiveJob: (job) => set({ activeJob: job }),

  changeLocale: async (locale) => {
    localStorage.setItem("rf_locale", locale);
    setApiLocale(locale);
    try {
      const cat = await apiFetch<{ locale: string; messages: Record<string, string> }>(
        `/api/v1/i18n/${encodeURIComponent(locale)}`,
      );
      set({ locale: cat.locale, messages: cat.messages });
    } catch {
      set({ locale });
    }
  },

  refreshBootstrap: async () => {
    set({ bootstrapping: true });
    try {
      const me = await apiFetch<{ authenticated: boolean; login_required: boolean }>(
        "/api/v1/auth/me",
      );
      if (me.login_required) {
        set({ loginRequired: true, bootstrapping: false });
        return;
      }
      const data = await apiFetch<BootstrapPayload>("/api/v1/bootstrap");
      set({
        bootstrap: data,
        messages: data.locale?.messages || {},
        loginRequired: false,
        bootstrapping: false,
      });
      backendWs.connect();
    } catch (err) {
      set({ bootstrapping: false });
      get().pushToast(
        "error",
        err instanceof Error ? err.message : "Failed to connect to backend.",
      );
    }
  },

  initApp: async () => {
    setUnauthorizedHandler(() => set({ loginRequired: true }));

    backendWs.subscribe((event) => {
      const { type, payload } = event;
      if (type === "system.connected") {
        // After a reconnect, a finish event may have been missed: ask for the job.
        const job = get().activeJob;
        if (job && (job.status === "queued" || job.status === "running")) {
          void apiFetch<GenerationJob>(`/api/v1/generation/jobs/${job.job_id}`)
            .then((fresh) => {
              set((s) =>
                s.activeJob?.job_id === fresh.job_id && fresh.status !== s.activeJob.status
                  ? {
                      activeJob: { ...s.activeJob, ...fresh },
                      recentJobs:
                        fresh.status === "completed"
                          ? [{ ...s.activeJob, ...fresh }, ...s.recentJobs.slice(0, 19)]
                          : s.recentJobs,
                    }
                  : s,
              );
            })
            .catch(() => {});
        }
      } else if (type === "job.queued") {
        set(() => ({
          activeJob: {
            job_id: Number(payload.job_id),
            status: "queued",
            prompt: String(payload.prompt || ""),
            checkpoint: String(payload.checkpoint || ""),
            width: 1024,
            height: 1024,
            image_number: 1,
            progress: 0,
            status_text: "Queued",
            preview_url: null,
            images: [],
            error: null,
            created_at: event.timestamp,
            finished_at: null,
          },
        }));
      } else if (type === "job.audio") {
        // Speech played while it generates (audio.cpp streaming).
        if (typeof payload.audio === "string") {
          streamPlayer.push(Number(payload.job_id), Number(payload.index || 0), payload.audio);
        }
      } else if (type === "job.progress") {
        set((s) => {
          const cur = s.activeJob;
          if (!cur || cur.job_id !== Number(payload.job_id)) return s;
          return {
            activeJob: {
              ...cur,
              status: "running",
              progress: typeof payload.progress === "number" ? payload.progress : cur.progress,
              status_text: String(payload.status_text || cur.status_text),
              preview_url:
                typeof payload.preview_url === "string" ? payload.preview_url : cur.preview_url,
            },
          };
        });
      } else if (type === "job.completed") {
        set((s) => {
          const images = Array.isArray(payload.images)
            ? (payload.images as GenerationJob["images"])
            : [];
          const updated: GenerationJob = {
            ...(s.activeJob || {
              job_id: Number(payload.job_id),
              prompt: "",
              checkpoint: "",
              width: 1024,
              height: 1024,
              image_number: images.length || 1,
              preview_url: null,
              error: null,
              created_at: event.timestamp,
            }),
            status: "completed",
            progress: 1,
            status_text: "Completed",
            images,
            finished_at: event.timestamp,
          };
          return {
            activeJob: updated,
            recentJobs: [updated, ...s.recentJobs.slice(0, 19)],
          };
        });
        const t = (text: string) => get().messages[text] ?? text;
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
      } else if (type === "job.failed" || type === "job.cancelled") {
        streamPlayer.stop(Number(payload.job_id));
        const err = String(payload.error || (type === "job.cancelled" ? "Cancelled" : "Failed"));
        set((s) => {
          if (!s.activeJob || s.activeJob.job_id !== Number(payload.job_id)) return s;
          return {
            activeJob: {
              ...s.activeJob,
              status: type === "job.cancelled" ? "cancelled" : "failed",
              error: err,
              finished_at: event.timestamp,
            },
          };
        });
        if (type === "job.failed") {
          get().pushToast("error", err);
          const t = (text: string) => get().messages[text] ?? text;
          void notifyInBackground(t("Generation failed"), err);
        }
      } else if (type.startsWith("download.")) {
        const id = String(payload.id || "");
        if (!id) return;
        set((s) => ({
          downloads: {
            ...s.downloads,
            [id]: {
              ...(s.downloads[id] || {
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
              status:
                type === "download.completed"
                  ? "completed"
                  : type === "download.cancelled"
                    ? "cancelled"
                    : type === "download.failed"
                      ? "failed"
                      : "downloading",
              received_bytes:
                typeof payload.received_bytes === "number"
                  ? payload.received_bytes
                  : s.downloads[id]?.received_bytes || 0,
              total_bytes:
                typeof payload.total_bytes === "number"
                  ? payload.total_bytes
                  : s.downloads[id]?.total_bytes || 0,
              bytes_per_sec:
                typeof payload.bytes_per_sec === "number"
                  ? payload.bytes_per_sec
                  : s.downloads[id]?.bytes_per_sec || 0,
              progress:
                type === "download.completed"
                  ? 1
                  : typeof payload.progress === "number"
                    ? payload.progress
                    : s.downloads[id]?.progress || 0,
              error: payload.error ? String(payload.error) : null,
            },
          },
        }));
        if (type === "download.completed") {
          get().pushToast("success", `Downloaded ${String(payload.filename || "model")}`);
          get().refreshBootstrap();
        } else if (type === "download.failed") {
          get().pushToast(
            "error",
            `Download failed (${String(payload.filename || "file")}): ${String(payload.error || "error")}`,
          );
        }
      } else if (type === "system.offline_changed") {
        const offline = Boolean(payload.offline);
        set((s) =>
          s.bootstrap
            ? { bootstrap: { ...s.bootstrap, health: { ...s.bootstrap.health, offline } } }
            : s,
        );
      } else if (type === "models.artwork_updated") {
        set((s) => ({ artworkTick: s.artworkTick + 1 }));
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
        const info = evt.payload;
        set({ backend: info });
        if (info.status === "ready") {
          setApiConnection(info.url, info.token);
          get().refreshBootstrap();
        }
      });
      await listen<string>("backend-log", (evt) => {
        set((s) => ({
          backend: {
            ...s.backend,
            logs: [...s.backend.logs.slice(-499), evt.payload],
          },
        }));
      });
    }

    const info = await getBackendInfo();
    set({ backend: info });
    if (info.status === "ready") {
      setApiConnection(info.url, info.token);
      await get().refreshBootstrap();
    }
  },
}));
