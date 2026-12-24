import { useState } from "react";
import { Cpu, RefreshCw } from "lucide-react";
import { apiFetch } from "@/api/client";
import { RfSelect } from "@/components/RfSelect";
import { ChatDiagnostics } from "@/components/settings/ChatDiagnostics";
import { ChatSpeedSettings } from "@/components/settings/ChatSpeedSettings";
import { ComputeSettings } from "@/components/settings/ComputeSettings";
import { ProcessorChoice } from "@/components/settings/ProcessorChoice";
import { ScultaRuntimePanel } from "@/components/settings/ScultaRuntimePanel";
import type { HardwareTab } from "@/components/settings/searchIndex";
import {
  SettingFold,
  SettingGroup,
  SettingRow,
  SettingToggle,
} from "@/components/settings/SettingRow";
import type {
  ChatDiagnosticsPayload,
  HardwarePayload,
  SettingsPayload,
  UpdateSettings,
} from "@/components/settings/types";
import { useI18n } from "@/i18n/useI18n";
import { downloadLabel } from "@/lib/toolDownloads";
import { useAppStore } from "@/stores/useAppStore";

const DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2";

/** Settings > Hardware & Runtime, one tab at a time. */
export function HardwareSettings({
  tab,
  settings,
  hardware,
  diagnostics,
  imagePending,
  update,
  loadHardware,
  loadDiagnostics,
  setHardware,
  setSettings,
}: {
  tab: HardwareTab;
  settings: SettingsPayload;
  hardware: HardwarePayload | null;
  diagnostics: ChatDiagnosticsPayload | null;
  /** The saved image runtime is not the one RF started with. */
  imagePending: boolean;
  update: UpdateSettings;
  loadHardware: (includeUnavailable?: boolean) => Promise<unknown>;
  loadDiagnostics: () => Promise<unknown>;
  setHardware: (next: HardwarePayload) => void;
  setSettings: (next: SettingsPayload) => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [showUnavailable, setShowUnavailable] = useState(false);
  const [busy, setBusy] = useState(false);
  const vals = settings.values;

  const attempt = async (work: () => Promise<unknown>, fallback: string) => {
    setBusy(true);
    try {
      await work();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : fallback);
    } finally {
      setBusy(false);
    }
  };
  const choose = async (action: "select" | "install", id: string) => {
    const next = await apiFetch<HardwarePayload>(
      `/api/v1/hardware/${action}?include_unavailable=${showUnavailable}`,
      { method: "POST", body: JSON.stringify({ target_id: id }) },
    );
    setHardware(next);
    setSettings(await apiFetch<SettingsPayload>("/api/v1/settings"));
    if (next.message) pushToast(action === "select" ? "success" : "info", next.message);
  };
  const refreshChat = () =>
    attempt(async () => {
      await Promise.all([loadHardware(showUnavailable), loadDiagnostics()]);
      pushToast("success", t("Refreshed chat runtime and diagnostics."));
    }, "Could not refresh chat runtime.");

  const refreshButton = (label: string, onClick: () => void) => (
    <button
      type="button"
      disabled={busy}
      onClick={onClick}
      className="rf-btn-ghost flex h-8 cursor-pointer items-center gap-1.5 px-3 text-[0.8125rem]"
    >
      <RefreshCw className={`h-3.5 w-3.5 ${busy ? "animate-spin" : ""}`} />
      {label}
    </button>
  );

  if (tab === "images") return <ComputeSettings settings={settings} update={update} />;

  if (tab === "chat")
    return (
      <>
        <ChatSpeedSettings
          settings={settings}
          hardware={hardware}
          update={update}
          action={refreshButton(t("Refresh chat runtime"), () => void refreshChat())}
        />
        <SettingGroup
          title={t("Documents and RAG")}
          description={t("Embedding model and device used to index attached chat documents.")}
        >
          <SettingRow label={t("Embedding model")} field="rag_embedding_model">
            <RfSelect
              size="sm"
              ariaLabel={t("Embedding model")}
              value={String(
                vals.rag_embedding_model ?? settings.rag_embedding_models?.[0] ?? DEFAULT_ENCODER,
              )}
              onChange={(value) => void update({ rag_embedding_model: value })}
              options={(settings.rag_embedding_models || [DEFAULT_ENCODER]).map((id) => {
                // Not on disk yet: it downloads the first time Chat searches documents.
                const info = settings.rag_embedding_downloads?.[id];
                const name = id.replace("sentence-transformers/", "");
                return {
                  value: id,
                  label:
                    info && !info.installed
                      ? downloadLabel({ label: name, bytes: info.bytes }, t)
                      : name,
                };
              })}
              className="w-full"
            />
          </SettingRow>
          <SettingRow label={t("Embedding device")} field="rag_embedding_device">
            <RfSelect
              size="sm"
              ariaLabel={t("Embedding device")}
              value={String(vals.rag_embedding_device ?? "Auto")}
              onChange={(value) => void update({ rag_embedding_device: value })}
              options={settings.rag_embedding_devices || ["Auto", "CPU"]}
              className="w-full"
            />
          </SettingRow>
        </SettingGroup>
        <SettingFold title={t("Chat model diagnostics")} fields={["chat_diagnostics"]}>
          <ChatDiagnostics data={diagnostics} />
        </SettingFold>
      </>
    );

  if (tab === "tools") {
    const repos = hardware?.native_sources?.repos ?? [];
    return (
      <>
        <SettingGroup title={t("Native component updates")} applies="start">
          <SettingRow
            label={t("Versions of ComfyUI and llama.cpp")}
            hint={t(
              "Tested versions are the safest. A new version that fails RF's checks is undone automatically.",
            )}
            field="native_update_channel"
          >
            <RfSelect
              size="sm"
              ariaLabel={t("Versions of ComfyUI and llama.cpp")}
              value={String(
                vals.native_update_channel ?? hardware?.native_update_channel ?? "stable",
              )}
              onChange={async (value) => {
                await update({ native_update_channel: value });
                await attempt(() => loadHardware(showUnavailable), "Could not load settings.");
              }}
              options={[
                { value: "pinned", label: t("Tested versions") },
                { value: "stable", label: t("Latest stable releases") },
                { value: "latest", label: t("Latest from GitHub") },
              ]}
              className="w-full"
            />
          </SettingRow>
          {repos.map((repo) => (
            <SettingRow key={repo.name} label={repo.name} fit>
              <span className="text-[0.8125rem] text-[var(--rf-text-muted)]">
                {repo.current ? (
                  <>
                    {repo.label}{" "}
                    <span className="font-mono text-xs">({repo.current.slice(0, 10)})</span>
                  </>
                ) : (
                  t("Not installed")
                )}
              </span>
            </SettingRow>
          ))}
        </SettingGroup>
        <ScultaRuntimePanel />
        {hardware && (
          <SettingFold title={t("Raw hardware diagnostics")} fields={["raw_hardware"]}>
            <pre className="max-h-[32rem] overflow-auto py-1 font-mono text-xs">
              {JSON.stringify(hardware, null, 2)}
            </pre>
          </SettingFold>
        )}
      </>
    );
  }

  const adapters = hardware?.adapters ?? [];
  const system = [
    hardware?.os_label,
    hardware?.runtimes?.torch ? `PyTorch ${hardware.runtimes.torch}` : "",
  ]
    .filter(Boolean)
    .join(" · ");
  return (
    <>
      <SettingGroup
        title={t("Detected GPUs & accelerators")}
        description={system || undefined}
        action={refreshButton(
          t("Refresh hardware"),
          () => void attempt(() => loadHardware(showUnavailable), "Could not load settings."),
        )}
      >
        {!hardware ? (
          <p className="rf-hint py-3" role="status">
            {t("Loading...")}
          </p>
        ) : adapters.length ? (
          adapters.map((gpu, index) => (
            <div key={`${gpu.pci_id || ""}-${index}`} className="flex items-center gap-3 py-3">
              <Cpu className="h-5 w-5 shrink-0 text-[var(--rf-text-muted)]" />
              <div className="min-w-0">
                <div className="text-[0.8125rem] font-medium [overflow-wrap:anywhere]">
                  {gpu.name}
                </div>
                <div className="rf-hint">
                  {gpu.vendor_label || gpu.vendor?.toUpperCase() || "GPU"}
                  {gpu.integrated ? ` · ${t("Integrated, shared memory")}` : ""}
                  {gpu.pci_id ? ` · ${gpu.pci_id}` : ""}
                </div>
              </div>
            </div>
          ))
        ) : (
          <p className="rf-hint py-3">{t("No discrete GPU detected (running CPU mode).")}</p>
        )}
        <SettingToggle
          label={t("Use CPU for everything")}
          hint={t(
            "Runs image generation, Chat and background removal on the CPU. Your individual choices are kept.",
          )}
          applies="restart"
          field="cpu_everywhere"
          checked={Boolean(vals.cpu_everywhere)}
          onChange={async (next) => {
            await update({ cpu_everywhere: next });
            await attempt(() => loadHardware(showUnavailable), "Could not load settings.");
          }}
        />
      </SettingGroup>

      {hardware?.support_matrix && (
        <ProcessorChoice
          matrix={hardware.support_matrix}
          platform={hardware.torch_platform}
          imagePending={imagePending}
          busy={busy}
          showUnavailable={showUnavailable}
          onShowUnavailable={(next) => {
            setShowUnavailable(next);
            void attempt(() => loadHardware(next), "Could not load settings.");
          }}
          onSelect={(id) => void attempt(() => choose("select", id), "Could not select backend.")}
          onInstall={(id) =>
            void attempt(() => choose("install", id), "Installation request failed.")
          }
        />
      )}
    </>
  );
}
