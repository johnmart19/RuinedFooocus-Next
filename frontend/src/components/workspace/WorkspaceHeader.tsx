import React from "react";
import { Info, X } from "lucide-react";
import { IconButton } from "@/components/ui/IconButton";
import { PageHeader } from "@/components/ui/PageHeader";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";
import type { AudioEngine, WorkspaceId, WorkspaceTask } from "@/lib/workspaceCapabilities";
import { onSegmentedKeyDown } from "@/lib/segmented";

const WORKSPACE_META: Record<WorkspaceId, { title: string; processLabel: string }> = {
  images: { title: "Images", processLabel: "Edit & Inpaint" },
  video: { title: "Video", processLabel: "Edit" },
  "3d": { title: "3D", processLabel: "Edit" },
  audio: { title: "Audio", processLabel: "Edit" },
};

export const WorkspaceHeader: React.FC<{
  workspace: WorkspaceId;
  task: WorkspaceTask;
  onTaskChange: (task: WorkspaceTask) => void;
  audioEngine: AudioEngine;
  onAudioEngineChange: (engine: AudioEngine) => void;
  notices: string[];
  onDismissNotices: () => void;
}> = ({
  workspace,
  task,
  onTaskChange,
  audioEngine,
  onAudioEngineChange,
  notices,
  onDismissNotices,
}) => {
  const { t } = useI18n();
  const meta = WORKSPACE_META[workspace];
  // Guests make images; the Editor is the owner's.
  const isGuest = useAppStore((s) => Boolean(s.bootstrap?.health?.guest));

  return (
    <div className="shrink-0">
      <PageHeader
        title={t(meta.title)}
        actions={
          <>
            {/* Editing asks what to do; which engine does it is not a question for the user. */}
            {workspace === "audio" && task === "generate" && (
              <div
                className="rf-segmented"
                role="group"
                aria-label={t("Audio engine")}
                onKeyDown={onSegmentedKeyDown}
              >
                {(
                  [
                    ["comfyui", "ComfyUI Audio", undefined],
                    [
                      "audiocpp",
                      "Audio.cpp",
                      "Runs audio models ComfyUI does not: text to speech and more.",
                    ],
                  ] as const
                ).map(([engine, label, hint]) => (
                  <button
                    key={engine}
                    type="button"
                    aria-pressed={audioEngine === engine}
                    data-active={audioEngine === engine ? "true" : "false"}
                    onClick={() => onAudioEngineChange(engine)}
                    title={hint && t(hint)}
                    className="rf-segmented-btn"
                  >
                    {t(label)}
                  </button>
                ))}
              </div>
            )}

            {!isGuest && (
              <div
                className="rf-segmented"
                role="tablist"
                aria-label={t("Workspace task")}
                onKeyDown={onSegmentedKeyDown}
              >
                {(
                  [
                    ["generate", "Generate"],
                    ["process", meta.processLabel],
                  ] as const
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    role="tab"
                    aria-selected={task === id}
                    tabIndex={task === id ? 0 : -1}
                    data-active={task === id ? "true" : "false"}
                    onClick={() => onTaskChange(id)}
                    className="rf-segmented-btn"
                  >
                    {t(label)}
                  </button>
                ))}
              </div>
            )}
          </>
        }
      />

      {notices.length > 0 && task === "generate" && (
        <div
          role="status"
          className="flex items-center gap-2 border-b border-[var(--rf-border)] py-1 pl-4 pr-3 text-[0.8125rem] text-[var(--rf-text-muted)]"
        >
          <Info className="h-4 w-4 shrink-0 text-[var(--rf-accent-text)]" />
          <span className="min-w-0 flex-1">{notices.map((n) => t(n)).join(" ")}</span>
          <IconButton icon={X} label={t("Dismiss")} onClick={onDismissNotices} />
        </div>
      )}
    </div>
  );
};
