import { familyLabel } from "@/lib/familyLabel";
import React from "react";
import { Box, Film, Image as ImageIcon, Info, Music, X } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";
import type {
  AudioEngine,
  DerivedCapabilities,
  WorkspaceId,
  WorkspaceTask,
} from "@/lib/workspaceCapabilities";
import { onSegmentedKeyDown } from "@/lib/segmented";

const WORKSPACE_META: Record<
  WorkspaceId,
  {
    title: string;
    processLabel: string;
    icon: React.ComponentType<{ className?: string }>;
  }
> = {
  images: { title: "Images", processLabel: "Edit & Inpaint", icon: ImageIcon },
  video: { title: "Video", processLabel: "Process & Edit", icon: Film },
  "3d": { title: "3D", processLabel: "Process & Texture", icon: Box },
  audio: { title: "Audio", processLabel: "Process & Clone", icon: Music },
};

export const WorkspaceHeader: React.FC<{
  workspace: WorkspaceId;
  task: WorkspaceTask;
  onTaskChange: (task: WorkspaceTask) => void;
  audioEngine: AudioEngine;
  onAudioEngineChange: (engine: AudioEngine) => void;
  family?: string | null;
  caps: DerivedCapabilities;
  notices: string[];
  onDismissNotices: () => void;
}> = ({
  workspace,
  task,
  onTaskChange,
  audioEngine,
  onAudioEngineChange,
  family,
  caps,
  notices,
  onDismissNotices,
}) => {
  const { t } = useI18n();
  const meta = WORKSPACE_META[workspace];
  const Icon = meta.icon;
  // Guests make images; the Editor is the owner's.
  const isGuest = useAppStore((s) => Boolean(s.bootstrap?.health?.guest));

  return (
    <div className="shrink-0 space-y-1.5">
      <div className="rf-panel rounded-xl px-3 py-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <Icon className="w-4 h-4 text-[var(--rf-accent-text)] shrink-0" />
          <h1 className="text-sm font-semibold truncate">{t(meta.title)}</h1>
          {family && family !== "Unknown" && !caps.isConfigStale && task === "generate" && (
            <span className="text-xs px-2 py-0.5 rounded-full bg-[var(--rf-accent-soft)] text-[var(--rf-accent-text)] font-medium truncate">
              {familyLabel(family)}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {workspace === "audio" && (
            <div
              className="rf-segmented !p-0.5"
              role="group"
              aria-label={t("Audio engine")}
              onKeyDown={onSegmentedKeyDown}
            >
              <button
                type="button"
                aria-pressed={audioEngine === "comfyui"}
                data-active={audioEngine === "comfyui" ? "true" : "false"}
                onClick={() => onAudioEngineChange("comfyui")}
                className="rf-segmented-btn !min-h-[26px] !px-2.5 text-xs"
              >
                {t("ComfyUI Audio")}
              </button>
              <button
                type="button"
                aria-pressed={audioEngine === "audiocpp"}
                data-active={audioEngine === "audiocpp" ? "true" : "false"}
                onClick={() => onAudioEngineChange("audiocpp")}
                className="rf-segmented-btn !min-h-[26px] !px-2.5 text-xs"
              >
                {t("Audio.cpp")}
              </button>
            </div>
          )}

          {!isGuest && (
            <div
              className="rf-segmented !p-0.5"
              role="tablist"
              aria-label={t("Workspace task")}
              onKeyDown={onSegmentedKeyDown}
            >
              <button
                type="button"
                role="tab"
                aria-selected={task === "generate"}
                tabIndex={task === "generate" ? 0 : -1}
                data-active={task === "generate" ? "true" : "false"}
                onClick={() => onTaskChange("generate")}
                className="rf-segmented-btn !min-h-[26px] !px-2.5 text-xs"
              >
                {t("Generate")}
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={task === "process"}
                tabIndex={task === "process" ? 0 : -1}
                data-active={task === "process" ? "true" : "false"}
                onClick={() => onTaskChange("process")}
                className="rf-segmented-btn !min-h-[26px] !px-2.5 text-xs"
              >
                {t(meta.processLabel)}
              </button>
            </div>
          )}
        </div>
      </div>

      {notices.length > 0 && task === "generate" && (
        <div className="rounded-lg border border-[var(--rf-border-strong)] bg-[var(--rf-surface)] px-3 py-1.5 flex items-center justify-between gap-2 text-xs text-[var(--rf-text-muted)]">
          <div className="flex items-center gap-2 min-w-0">
            <Info className="w-3.5 h-3.5 text-[var(--rf-accent-text)] shrink-0" />
            <span className="truncate">{notices.map((n) => t(n)).join(" ")}</span>
          </div>
          <button
            type="button"
            onClick={onDismissNotices}
            title={t("Dismiss")}
            className="p-0.5 rounded hover:bg-[var(--rf-bg-hover)] text-[var(--rf-text-dim)] hover:text-[var(--rf-text)] cursor-pointer shrink-0"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}
    </div>
  );
};
