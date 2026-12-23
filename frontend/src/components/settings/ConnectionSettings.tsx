import { useState } from "react";
import { Plug, Terminal } from "lucide-react";
import { invokeTauri, isTauri, setApiConnection } from "@/api/client";
import type { BackendInfo } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { KeyRow } from "@/components/settings/KeyRow";
import {
  NumberField,
  SettingFold,
  SettingGroup,
  SettingRow,
  SettingToggle,
} from "@/components/settings/SettingRow";
import type { SettingsPayload, UpdateSettings } from "@/components/settings/types";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

/** Settings > Connections & Keys. */
export function ConnectionSettings({
  settings,
  update,
}: {
  settings: SettingsPayload | null;
  update: UpdateSettings;
}) {
  const { t } = useI18n();
  const backend = useAppStore((s) => s.backend);
  const setConsoleOpen = useAppStore((s) => s.setConsoleOpen);
  const refreshBootstrap = useAppStore((s) => s.refreshBootstrap);
  const pushToast = useAppStore((s) => s.pushToast);
  const [url, setUrl] = useState(backend.url || "http://127.0.0.1:7860");
  const [token, setToken] = useState(backend.token || "");
  const vals = settings?.values ?? {};
  const limit = Number(vals.download_speed_limit_mbps ?? 0);

  const connect = async () => {
    try {
      if (isTauri()) {
        const updated = await invokeTauri<BackendInfo>("connect_remote_backend", { url, token });
        useAppStore.setState({ backend: updated });
      }
      setApiConnection(url, token);
      await refreshBootstrap();
      pushToast("success", t("Connected to backend."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Failed to connect.");
    }
  };

  return (
    <>
      <SettingGroup
        title={t("Keys for downloads")}
        description={t(
          "Some models are given only to signed-in people. A key is kept on this PC and sent only to its own site.",
        )}
      >
        <KeyRow
          path="/api/v1/settings/civitai-key"
          field="civitai_key"
          label={t("Civitai API key")}
          hint={t("Create one in your Civitai account settings and paste it here.")}
          placeholder={t("Paste your Civitai API key")}
          savedText={t("Civitai API key saved.")}
          removedText={t("Civitai API key removed.")}
        />
        <div data-section="huggingface-token">
          <KeyRow
            path="/api/v1/settings/huggingface-token"
            field="huggingface_token"
            label={t("Hugging Face token")}
            hint={t(
              "For models such as FLUX.2 Klein 9B: first accept the model's licence on huggingface.co.",
            )}
            placeholder={t("Paste your Hugging Face token")}
            savedText={t("Hugging Face token saved.")}
            removedText={t("Hugging Face token removed.")}
          />
        </div>
      </SettingGroup>

      {settings && (
        <SettingGroup title={t("Downloads")}>
          <SettingRow
            label={t("Downloads at once")}
            hint={t("More wait in the queue. Applies to the next download that starts.")}
            field="download_parallel"
          >
            <RfSelect
              size="sm"
              ariaLabel={t("Downloads at once")}
              value={String(vals.download_parallel ?? 3)}
              onChange={(value) => void update({ download_parallel: Number(value) })}
              options={["1", "2", "3", "4", "5", "6", "7", "8"]}
              className="w-full"
            />
          </SettingRow>
          <SettingRow
            label={t("Speed limit (MB/s, all downloads together)")}
            hint={
              limit > 0
                ? t("Capped at {speed} MB/s; applies to running downloads at once.", {
                    speed: limit,
                  })
                : t("0: uncapped, as fast as the connection allows.")
            }
            field="download_speed_limit_mbps"
          >
            <NumberField
              label={t("Speed limit (MB/s, all downloads together)")}
              min={0}
              max={100000}
              step={1}
              unit="MB/s"
              value={limit}
              onCommit={(value) => void update({ download_speed_limit_mbps: value })}
              onClear={() => void update({ download_speed_limit_mbps: 0 })}
            />
          </SettingRow>
        </SettingGroup>
      )}

      {settings && (
        <SettingGroup title={t("Startup & Server Defaults")} applies="start">
          <SettingToggle
            label={t("Start in offline mode")}
            hint={t("No updates and no downloads until you go online again.")}
            field="startup_offline"
            checked={Boolean(vals.startup_offline)}
            onChange={(next) => void update({ startup_offline: next })}
          />
          <SettingToggle
            label={t("Automatically update RuinedFooocus")}
            hint={t("Gets the newest version from Git at the start. Does nothing while offline.")}
            field="startup_source_updates"
            checked={Boolean(vals.startup_source_updates)}
            onChange={(next) => void update({ startup_source_updates: next })}
          />
          <SettingToggle
            label={t("Skip startup dependency checks")}
            hint={t(
              "Starts with the installed packages as they are. Repairs and new runtimes wait until this is off.",
            )}
            field="startup_skip_dependency_install"
            checked={Boolean(vals.startup_skip_dependency_install)}
            onChange={(next) => void update({ startup_skip_dependency_install: next })}
          />
          <SettingRow
            label={t("Default server port")}
            hint={t("The number after the colon in RF's address. Change it if it is taken.")}
            field="startup_port"
          >
            <NumberField
              label={t("Default server port")}
              min={1}
              max={65535}
              value={Number(vals.startup_port ?? 7860)}
              onCommit={(value) => void update({ startup_port: value })}
            />
          </SettingRow>
        </SettingGroup>
      )}

      <SettingGroup>
        <SettingRow label={t("Backend Console")} fit field="console">
          <button
            type="button"
            onClick={() => setConsoleOpen(true)}
            className="rf-btn-secondary flex h-8 cursor-pointer items-center gap-1.5 px-3 text-[13px]"
          >
            <Terminal className="h-4 w-4" />
            {t("Open Console Logs")}
          </button>
        </SettingRow>
      </SettingGroup>

      <SettingFold
        title={t("Use RuinedFooocus on another PC (backend URL, token)")}
        description={t("This window then shows the other PC's models, pictures and settings.")}
        fields={["backend_url"]}
      >
        <form
          onSubmit={(event) => {
            event.preventDefault();
            void connect();
          }}
        >
          <SettingRow label={t("Backend URL")} field="backend_url">
            <input
              type="url"
              aria-label={t("Backend URL")}
              value={url}
              onChange={(event) => setUrl(event.target.value)}
              className="rf-input h-8 w-full px-2.5 text-[13px]"
            />
          </SettingRow>
          <SettingRow label={t("Session / API Token")}>
            <input
              type="password"
              autoComplete="off"
              aria-label={t("Session / API Token")}
              value={token}
              onChange={(event) => setToken(event.target.value)}
              className="rf-input h-8 w-full px-2.5 text-[13px]"
            />
          </SettingRow>
          <div className="flex justify-end pb-2">
            <button
              type="submit"
              disabled={!url.trim()}
              className="rf-btn-primary flex h-8 cursor-pointer items-center gap-1.5 px-3 text-[13px]"
            >
              <Plug className="h-4 w-4" />
              {t("Connect")}
            </button>
          </div>
        </form>
      </SettingFold>
    </>
  );
}
