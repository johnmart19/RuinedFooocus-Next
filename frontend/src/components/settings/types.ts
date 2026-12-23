import type { ChatModelItem } from "@/api/types";

/** One option of "Supported on this PC". */
export interface SupportMatrixRow {
  id: string;
  label: string;
  runtimeLabel: string;
  detail: string;
  status: "installed" | "available" | "unavailable";
  statusLabel: string;
  isMain: boolean;
  canSetMain: boolean;
  canInstall: boolean;
  installLabel?: string;
  requiresGpu?: boolean;
}

interface SupportMatrixPayload {
  groups: Array<{
    id: string;
    title: string;
    summary: string;
    defaultName?: string;
    rows: SupportMatrixRow[];
  }>;
  cpuForced: boolean;
  hiddenUnsupportedCount: number;
}

export interface SettingsPayload {
  active_profile: string;
  next_launch_profile?: string;
  profiles: string[];
  values: Record<string, unknown>;
  locales: Array<{ code: string; name: string }>;
  themes: Array<{ id: string; name: string }>;
  compute_choices: Record<string, string[]>;
  compute_fields?: Record<string, { label: string; description: string }>;
  xllamacpp_backends?: string[];
  rag_embedding_models?: string[];
  /** Whether each encoder is on disk, and what its first-use download takes. */
  rag_embedding_downloads?: Record<string, { installed: boolean; bytes: number | null }>;
  rag_embedding_devices?: string[];
  reasoning_choices?: {
    chat_mode?: string[];
    chat_effort?: string[];
    rewrite_mode?: string[];
    rewrite_effort?: string[];
  };
}

export interface PathsPayload {
  app_root?: string;
  data_root?: string;
  paths?: Record<string, unknown>;
  resolved_paths?: Record<string, string>;
  editable_paths?: Record<string, string>;
  model_paths: Record<string, string>;
  archive_folders: string[];
}

export interface HardwarePayload {
  adapters?: Array<{
    vendor?: string;
    vendor_label?: string;
    name?: string;
    pci_id?: string;
    location?: string;
    integrated?: boolean | null;
  }>;
  runtimes?: { torch?: string | null; kind?: string | null };
  llm_backends?: {
    choices?: string[];
    installed?: string[];
    selected?: string;
    xllamacpp_choices?: string[];
    xllamacpp_installed?: { version?: string; backend?: string | null } | null;
    xllamacpp_selected?: string;
  };
  torch_platform?: string;
  os_label?: string;
  cpu_everywhere?: boolean;
  native_update_channel?: string;
  native_sources?: {
    repos?: Array<{
      name: string;
      label: string;
      current?: string | null;
      rejected?: Array<[string, string]>;
    }>;
    last_result?: string;
  };
  reinstall_torch_pending?: boolean;
  support_matrix?: SupportMatrixPayload;
  message?: string;
  [key: string]: unknown;
}

export interface ChatDiagnosticsPayload {
  models: ChatModelItem[];
  selected?: string;
  selected_projector?: string;
  active_model?: string | null;
  load_state?: Record<string, unknown> | string | null;
  vision_projector?: string | null;
  runtime_snapshot?: Record<string, unknown> | null;
  moe_cache?: Record<string, unknown> | null;
  runtime_info?: string;
  xllamacpp_backend?: string;
}

export type UpdateSettings = (patch: Record<string, unknown>) => Promise<void>;
