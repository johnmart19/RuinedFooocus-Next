import { Check } from "lucide-react";
import { AppliesBadge, SettingGroup, SettingToggle } from "@/components/settings/SettingRow";
import type { Applies } from "@/components/settings/SettingRow";
import type { HardwarePayload, SupportMatrixRow } from "@/components/settings/types";
import { Badge } from "@/components/ui/Badge";
import { useI18n } from "@/i18n/useI18n";

/** Selecting a chat runtime works when a model loads, an image runtime after a restart. */
const APPLIES: Record<string, Applies | undefined> = { image: "restart", chat: "chat" };
const PLATFORMS: Record<string, string> = {
  cpu: "CPU",
  cuda: "CUDA",
  rocm: "ROCm",
  xpu: "XPU",
  openvino: "OpenVINO",
};

/** "Supported on this PC": what runs pictures, Chat and background removal. One option of
 * each is in use; the button beside another one switches to it. */
export function ProcessorChoice({
  matrix,
  platform,
  imagePending,
  busy,
  showUnavailable,
  onShowUnavailable,
  onSelect,
  onInstall,
}: {
  matrix: NonNullable<HardwarePayload["support_matrix"]>;
  /** What pictures run on in this start. */
  platform?: string;
  /** The saved image choice is not the one RF started with. */
  imagePending: boolean;
  busy: boolean;
  showUnavailable: boolean;
  onShowUnavailable: (next: boolean) => void;
  onSelect: (id: string) => void;
  onInstall: (id: string) => void;
}) {
  const { t } = useI18n();
  // "llama.cpp · Automatic (recommended)": each part in the user's language.
  const tParts = (text: string) =>
    text
      .split(" · ")
      .map((part) => t(part))
      .join(" · ");

  const state = (row: SupportMatrixRow) =>
    row.status === "installed" && row.statusLabel === "Ready" ? "" : t(row.statusLabel);

  return (
    <SettingGroup
      title={t("Supported on this PC")}
      description={t(
        "What runs each part of RF. Automatic suits most people; choose another one only when you have a reason.",
      )}
    >
      {matrix.cpuForced && (
        <p className="my-2 rounded-lg border border-[var(--rf-accent)] bg-[var(--rf-accent-soft)] px-3 py-2 text-[0.8125rem]">
          {t("Use CPU for everything is enabled — individual GPU selections are paused.")}
        </p>
      )}
      {matrix.groups.map((group) => {
        const pending = group.id === "image" && imagePending;
        return (
          <div key={group.id} className="py-3" data-rf-field={`matrix-${group.id}`}>
            <div className="flex flex-wrap items-center gap-2 pb-1.5">
              <h3 className="rf-label !text-[var(--rf-text)]">{t(group.title)}</h3>
              {APPLIES[group.id] && <AppliesBadge when={APPLIES[group.id]!} />}
              {group.id === "image" && platform && PLATFORMS[platform] && (
                <span className="rf-hint ml-auto">
                  {t("Running now: {name}", { name: PLATFORMS[platform] })}
                </span>
              )}
            </div>
            <ul className="space-y-0.5">
              {group.rows.map((row) => {
                const details = [row.detail ? t(row.detail) : "", state(row)].filter(Boolean);
                return (
                  <li
                    key={row.id}
                    data-main={row.isMain ? "true" : "false"}
                    data-status={row.status}
                    className={`flex min-h-11 flex-wrap items-center gap-x-3 gap-y-1 rounded-lg px-3 py-1.5 ${
                      row.isMain ? "bg-[var(--rf-accent-soft)]" : "hover:bg-[var(--rf-bg-hover)]"
                    } ${row.status === "unavailable" ? "opacity-75" : ""}`}
                  >
                    <span className="grid h-4 w-4 shrink-0 place-items-center">
                      {row.isMain && <Check className="h-4 w-4 text-[var(--rf-accent-text)]" />}
                    </span>
                    <span className="min-w-0 flex-1 basis-48" title={row.runtimeLabel}>
                      <span className="block text-[0.8125rem] font-medium">
                        {tParts(row.label)}
                        {/* Two runtimes offer CPU and Vulkan: the second is named. */}
                        {row.id.startsWith("xllama:") ? ` (${row.runtimeLabel})` : ""}
                      </span>
                      {details.length > 0 && (
                        <span className="rf-hint block">{details.join(" · ")}</span>
                      )}
                    </span>
                    {row.isMain ? (
                      <Badge tone={matrix.cpuForced ? "neutral" : pending ? "warning" : "accent"}>
                        {matrix.cpuForced
                          ? t("Paused")
                          : pending
                            ? t("After a restart")
                            : t("In use")}
                      </Badge>
                    ) : null}
                    {row.canInstall ? (
                      // Installing selects it as well: one button for both.
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => onInstall(row.id)}
                        className="rf-btn-secondary h-8 cursor-pointer px-3 text-[0.8125rem]"
                      >
                        {row.id.startsWith("image:")
                          ? t(row.installLabel || "Install on restart")
                          : t("Install and use")}
                      </button>
                    ) : !row.isMain && row.canSetMain ? (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => onSelect(row.id)}
                        className="rf-btn-secondary h-8 cursor-pointer px-3 text-[0.8125rem]"
                      >
                        {t("Use this one")}
                      </button>
                    ) : null}
                  </li>
                );
              })}
            </ul>
          </div>
        );
      })}
      <SettingToggle
        label={t("Show unsupported options for other GPUs/OS")}
        field="show_unsupported"
        checked={showUnavailable}
        onChange={onShowUnavailable}
      />
    </SettingGroup>
  );
}
