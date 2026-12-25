import React from "react";
import { ArrowUp, FolderOpen, Plus, RotateCcw, X } from "lucide-react";
import { apiFetch, pickServerFolder } from "@/api/client";
import { FOLDER_LABELS, MEDIA_LABELS } from "@/components/settings/folders";
import { Badge } from "@/components/ui/Badge";
import { IconButton } from "@/components/ui/IconButton";
import { useResultActions } from "@/hooks/useResultActions";
import { useI18n } from "@/i18n/useI18n";
import {
  folderChange,
  lineButtons,
  type FolderAction,
  type FolderGroup,
  type FolderLine,
} from "@/lib/folderChoices";
import { useAppStore } from "@/stores/useAppStore";

/** One kind of file: a line for each folder, named by what it holds. */
export const FolderRows: React.FC<{ group: FolderGroup; onSaved: () => Promise<void> }> = ({
  group,
  onSaved,
}) => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const remote = useAppStore((s) => s.backend.is_remote);
  const files = useResultActions();

  const save = async (line: FolderLine, action: FolderAction) => {
    const change = folderChange(group, line, action);
    if (!change) return;
    try {
      const saved = await apiFetch<{ sorts?: boolean }>("/api/v1/settings/paths", {
        method: "PUT",
        body: JSON.stringify({ paths: { [change.key]: change.value } }),
      });
      await onSaved();
      pushToast(
        "success",
        saved.sorts
          ? t(
              "Folder saved. RuinedFooocus sorts the models in it into folders for images, video, audio and 3D inside this folder.",
            )
          : t("Folder saved. Your files stay where they are."),
      );
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };
  const choose = async (line: FolderLine, type: "change" | "add") => {
    const folder = await pickServerFolder(remote, line.exists ? line.path : undefined);
    if (folder) await save(line, { type, folder });
  };
  const forAll: FolderLine | null =
    group.by_media && group.several
      ? { key: group.key, media: null, value: "", path: "", origin: "own", exists: false }
      : null;

  return (
    <div
      data-rf-field={group.key}
      className="grid gap-x-4 gap-y-1 py-2 sm:grid-cols-[11rem_minmax(0,1fr)]"
    >
      <div className="pt-1.5">
        <span className="rf-label !text-[var(--rf-text)]">
          {t(FOLDER_LABELS[group.key] ?? group.key)}
        </span>
        {forAll && (
          <button
            type="button"
            onClick={() => void choose(forAll, "add")}
            className="rf-hint block cursor-pointer text-left underline decoration-dotted underline-offset-2 hover:text-[var(--rf-text)]"
          >
            {t("Add a folder for every kind")}
          </button>
        )}
      </div>
      <div className="min-w-0">
        {group.lines.map((line, index) => {
          const can = lineButtons(group, line);
          const first = group.lines[index - 1]?.media !== line.media || !index;
          const kind = line.media
            ? t(MEDIA_LABELS[line.media])
            : line.origin === "old"
              ? t("Older folder")
              : t("Every kind");
          return (
            <div
              key={`${line.key}:${line.value}:${index}`}
              className="flex flex-wrap items-start gap-x-3 sm:flex-nowrap"
            >
              {group.by_media && (
                <span className="w-24 shrink-0 pt-1.5 text-xs leading-5">{first ? kind : ""}</span>
              )}
              <div className="min-w-0 flex-1 basis-48 select-text py-1.5 text-xs leading-5 text-[var(--rf-text-muted)] [overflow-wrap:anywhere]">
                {line.path}
                {line.origin === "own" && !line.exists && (
                  <span className="ml-2">
                    <Badge tone="warning">{t("Not found")}</Badge>
                  </span>
                )}
              </div>
              <div className="flex shrink-0 items-center gap-0.5">
                {can.up && (
                  <IconButton
                    icon={ArrowUp}
                    label={t("Move up: new files go into the first folder")}
                    onClick={() => void save(line, { type: "up" })}
                  />
                )}
                {can.reset && (
                  <IconButton
                    icon={RotateCcw}
                    label={t("Back to RF's own folder. Your files stay.")}
                    onClick={() => void save(line, { type: "reset" })}
                  />
                )}
                {can.remove && (
                  <IconButton
                    icon={X}
                    label={t("Stop using this folder. Its files stay.")}
                    onClick={() => void save(line, { type: "remove" })}
                  />
                )}
                {files.canReveal && line.exists && (
                  <IconButton
                    icon={FolderOpen}
                    label={t("Open this folder")}
                    onClick={() => void files.reveal({ path: line.path, url: "" })}
                  />
                )}
                {can.add && (
                  <IconButton
                    icon={Plus}
                    label={t("Use one more folder for {kind}", { kind })}
                    onClick={() => void choose(line, "add")}
                  />
                )}
                {can.change && (
                  <button
                    type="button"
                    onClick={() => void choose(line, "change")}
                    aria-label={`${t("Change")}: ${line.path}`}
                    className="rf-btn-ghost h-8 cursor-pointer px-2.5 text-[0.8125rem]"
                  >
                    {t("Change")}
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
