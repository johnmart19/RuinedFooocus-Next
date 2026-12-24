import { useState } from "react";
import { FolderOpen, Plus, Trash2 } from "lucide-react";
import { apiFetch, pickFolder } from "@/api/client";
import { FolderRows } from "@/components/settings/FolderRows";
import { FOLDER_LABELS, MAIN_FOLDERS } from "@/components/settings/folders";
import {
  SettingFold,
  SettingGroup,
  SettingRow,
  SettingToggle,
} from "@/components/settings/SettingRow";
import type { PathsPayload, SettingsPayload, UpdateSettings } from "@/components/settings/types";
import { Badge } from "@/components/ui/Badge";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";
import { confirmAction } from "@/lib/ask";
import { useAppStore } from "@/stores/useAppStore";

/** Settings > Profiles & Storage. */
export function ProfileSettings({
  settings,
  paths,
  update,
  reload,
  setNextLaunch,
  setArchive,
}: {
  settings: SettingsPayload | null;
  paths: PathsPayload | null;
  update: UpdateSettings;
  reload: () => Promise<void>;
  setNextLaunch: (name: string) => void;
  setArchive: (folders: string[]) => Promise<void>;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const refreshBootstrap = useAppStore((s) => s.refreshBootstrap);
  const [newName, setNewName] = useState("");
  const [newArchive, setNewArchive] = useState("");
  const vals = settings?.values ?? {};
  const active = settings?.active_profile;
  const nextLaunch = settings?.next_launch_profile || "default";

  const act = async <T,>(action: string, name: string) =>
    apiFetch<T>("/api/v1/settings/profiles", {
      method: "POST",
      body: JSON.stringify({ action, name }),
    });
  const fail = (err: unknown, fallback: string) =>
    pushToast("error", err instanceof Error ? err.message : fallback);

  const switchTo = async (name: string) => {
    try {
      await act("switch", name);
      await reload();
      await refreshBootstrap();
      pushToast("success", t("Now using the profile {name}.", { name }));
    } catch (err) {
      fail(err, t("Failed"));
    }
  };
  const startNext = async (name: string) => {
    try {
      const res = await act<{ next_launch_profile: string }>("use_next_launch", name);
      setNextLaunch(res.next_launch_profile);
      pushToast("info", t("Next launch profile: {name}", { name: res.next_launch_profile }));
    } catch (err) {
      fail(err, "Could not set next launch profile.");
    }
  };
  const remove = async (name: string) => {
    if (
      !(await confirmAction(
        t("Delete profile"),
        t(
          "Delete the profile {name} with its settings, folder list and Chat memories? Models and pictures stay.",
          { name },
        ),
        t("Delete"),
      ))
    )
      return;
    try {
      await act("delete", name);
      await reload();
      pushToast("info", t("Deleted profile: {name}", { name }));
    } catch (err) {
      fail(err, "Could not delete profile.");
    }
  };
  const create = async () => {
    const name = newName.trim();
    if (!name) return;
    try {
      await act("create", name);
      setNewName("");
      await reload();
    } catch (err) {
      fail(err, t("Failed"));
    }
  };

  const archive = paths?.archive_folders ?? [];
  const addArchive = async (folder: string) => {
    if (folder && !archive.includes(folder)) await setArchive([...archive, folder]);
  };

  const folders = Object.entries(
    paths?.resolved_paths || paths?.editable_paths || paths?.model_paths || {},
  );
  const folderRow = ([key, shown]: [string, string]) => (
    <FolderRows
      key={key}
      name={key}
      label={t(FOLDER_LABELS[key] ?? key)}
      shown={shown}
      saved={paths?.paths?.[key]}
      onSave={async (value) => {
        await apiFetch("/api/v1/settings/paths", {
          method: "PUT",
          body: JSON.stringify({ paths: { [key]: value } }),
        });
        await reload();
      }}
    />
  );
  const mainFolders = MAIN_FOLDERS.flatMap((key) => folders.filter(([name]) => name === key));
  const otherFolders = folders.filter(([name]) => !MAIN_FOLDERS.includes(name));

  return (
    <>
      <SettingGroup
        title={t("Settings profiles")}
        description={t(
          "A profile is its own set of settings and folders, for example one for work and one for trying things.",
        )}
      >
        {(settings?.profiles ?? []).map((name) => {
          const isActive = name === active;
          const isNext = name === nextLaunch;
          return (
            <SettingRow
              key={name}
              label={name}
              fit
              aside={
                <>
                  {isActive && <Badge tone="accent">{t("In use")}</Badge>}
                  {isNext && <Badge>{t("Starts next time")}</Badge>}
                </>
              }
            >
              <div className="flex flex-wrap items-center gap-2">
                {!isNext && (
                  <button
                    type="button"
                    onClick={() => void startNext(name)}
                    className="rf-btn-ghost h-8 cursor-pointer px-3 text-[0.8125rem]"
                  >
                    {t("Use on next launch")}
                  </button>
                )}
                {!isActive && (
                  <button
                    type="button"
                    onClick={() => void switchTo(name)}
                    className="rf-btn-secondary h-8 cursor-pointer px-3 text-[0.8125rem]"
                  >
                    {t("Switch to it now")}
                  </button>
                )}
                {name !== "default" && !isActive && (
                  <IconButton
                    icon={Trash2}
                    label={t("Delete the profile {name}", { name })}
                    onClick={() => void remove(name)}
                  />
                )}
              </div>
            </SettingRow>
          );
        })}
        <form
          className="flex flex-wrap items-center gap-2 py-3"
          onSubmit={(event) => {
            event.preventDefault();
            void create();
          }}
        >
          <input
            type="text"
            value={newName}
            onChange={(event) => setNewName(event.target.value)}
            placeholder={t("New profile name")}
            aria-label={t("New profile name")}
            data-rf-field="profiles"
            className="rf-input h-8 w-64 max-w-full px-2.5 text-[0.8125rem]"
          />
          <button
            type="submit"
            disabled={!newName.trim()}
            className="rf-btn-secondary h-8 cursor-pointer px-3 text-[0.8125rem]"
          >
            {t("Create")}
          </button>
          <span className="rf-hint">{t("Starts as a copy of the settings in use.")}</span>
        </form>
      </SettingGroup>

      {paths && (
        <>
          <SettingGroup
            title={t("Model & output folders")}
            description={
              <span className="[overflow-wrap:anywhere]">
                {paths.data_root && t("Active data root: {path}", { path: paths.data_root })}
                {paths.app_root && paths.app_root !== paths.data_root && (
                  <>
                    <br />
                    {t("Project folder: {path}", { path: paths.app_root })}
                  </>
                )}
              </span>
            }
          >
            {mainFolders.map(folderRow)}
            <SettingToggle
              label={t("Sort models into media folders automatically")}
              hint={t(
                "Files in the old flat folders or in folders you chose here move into Images, Video, Audio and 3D folders, inside the same folder. Turn this off if other programs use these folders.",
              )}
              field="models_auto_sort"
              checked={vals.models_auto_sort !== false}
              onChange={(next) => void update({ models_auto_sort: next })}
            />
          </SettingGroup>
          {otherFolders.length > 0 && (
            <SettingFold
              title={t("More folders (VAE, text encoders, ControlNet, upscalers, cache)")}
              fields={otherFolders.map(([name]) => name)}
            >
              {otherFolders.map(folderRow)}
            </SettingFold>
          )}

          <SettingGroup
            title={t("Archive folders")}
            description={t("More folders whose results the Gallery shows.")}
          >
            {archive.map((folder) => (
              <div key={folder} className="flex items-center gap-2 py-2">
                <span className="min-w-0 flex-1 text-[0.8125rem] [overflow-wrap:anywhere]">
                  {folder}
                </span>
                <IconButton
                  icon={Trash2}
                  label={t("Remove folder")}
                  onClick={() => void setArchive(archive.filter((item) => item !== folder))}
                />
              </div>
            ))}
            <form
              className="flex flex-wrap items-center gap-2 py-3"
              onSubmit={async (event) => {
                event.preventDefault();
                const folder = newArchive.trim();
                setNewArchive("");
                await addArchive(folder);
              }}
            >
              <input
                type="text"
                value={newArchive}
                onChange={(event) => setNewArchive(event.target.value)}
                placeholder={"D:\\Pictures\\AI-Archive"}
                aria-label={t("Archive folders")}
                data-rf-field="archive_folders"
                className="rf-input h-8 min-w-0 flex-1 basis-60 px-2.5 text-[0.8125rem]"
              />
              <button
                type="button"
                onClick={async () => void addArchive((await pickFolder()) || "")}
                className="rf-btn-secondary flex h-8 cursor-pointer items-center gap-1.5 px-3 text-[0.8125rem]"
              >
                <FolderOpen className="h-4 w-4" />
                {t("Browse")}
              </button>
              <button
                type="submit"
                disabled={!newArchive.trim()}
                className="rf-btn-secondary flex h-8 cursor-pointer items-center gap-1.5 px-3 text-[0.8125rem]"
              >
                <Plus className="h-4 w-4" />
                {t("Add")}
              </button>
            </form>
          </SettingGroup>
        </>
      )}

      {settings && (
        <SettingGroup>
          <SettingRow
            wide
            label={t("Metadata comment")}
            hint={t("Your own text, saved in the details of every new picture.")}
            field="meta_comment"
          >
            <textarea
              rows={2}
              aria-label={t("Metadata comment")}
              key={String(vals.meta_comment ?? "")}
              defaultValue={String(vals.meta_comment ?? "")}
              onBlur={(event) => {
                if (event.target.value !== String(vals.meta_comment ?? ""))
                  void update({ meta_comment: event.target.value });
              }}
              className="rf-input w-full px-2.5 py-1.5 text-[0.8125rem]"
            />
          </SettingRow>
        </SettingGroup>
      )}
    </>
  );
}
