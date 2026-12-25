import type { ChatModelItem } from "@/api/types";
import type { FolderGroup } from "@/lib/folderChoices";
import type { HardwareReport } from "@/lib/hardwareReport";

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
}

interface SupportMatrixPayload {
  groups: Array<{
    id: string;
    title: string;
    rows: SupportMatrixRow[];
  }>;
  cpuForced: boolean;
}

interface DocumentSearchModel {
  id: string;
  label: string;
  note: string;
  bytes: number | null;
  installed: boolean;
  licence: string;
}

export interface SettingsPayload {
  active_profile: string;
  next_launch_profile?: string;
  profiles: string[];
  values: Record<string, unknown>;
  locales: Array<{ code: string; name: string }>;
  compute_choices: Record<string, string[]>;
  compute_fields?: Record<string, { label: string; description: string }>;
  /** The document search models to choose from: what each is good for, size and licence. */
  rag_embedding_choices?: DocumentSearchModel[];
  /** The one Auto takes now. */
  rag_embedding_auto?: string | null;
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
  folders?: FolderGroup[];
  archive_folders: string[];
}

export interface HardwarePayload {
  adapters?: Array<{
    vendor?: string;
    vendor_label?: string;
    name?: string;
    pci_id?: string;
    integrated?: boolean | null;
  }>;
  runtimes?: { torch?: string | null; kind?: string | null };
  torch_platform?: string;
  os_label?: string;
  native_update_channel?: string;
  native_sources?: {
    repos?: Array<{
      name: string;
      label: string;
      current?: string | null;
    }>;
  };
  reinstall_torch_pending?: boolean;
  support_matrix?: SupportMatrixPayload;
  message?: string;
  report?: HardwareReport;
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
}

export type UpdateSettings = (patch: Record<string, unknown>) => Promise<void>;
