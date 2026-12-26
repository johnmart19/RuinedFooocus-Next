import type { ReactNode } from "react";
import { RfSelect } from "@/components/RfSelect";
import {
  NumberField,
  SettingFold,
  SettingGroup,
  SettingRow,
  SettingToggle,
  TextField,
} from "@/components/settings/SettingRow";
import type { HardwarePayload, SettingsPayload, UpdateSettings } from "@/components/settings/types";
import { useI18n } from "@/i18n/useI18n";
import { runtimeVendor, type Vendor } from "@/lib/chatSpeed";
import { useAppStore } from "@/stores/useAppStore";

type Row = { drafter: number; mtp: number };

// Mirrors backends/llama/speculation.py: what was measured, per GPU vendor.
const DEFAULTS: Record<Vendor, Row> = {
  amd: { drafter: 3, mtp: 2 },
  nvidia: { drafter: 0, mtp: 2 },
  intel: { drafter: 3, mtp: 2 },
  cpu: { drafter: 3, mtp: 2 },
};
const LABELS: Record<Vendor, string> = {
  amd: "AMD",
  nvidia: "NVIDIA",
  intel: "Intel",
  cpu: "CPU",
};
const CONTEXTS = ["0", "8192", "16384", "32768", "65536", "131072"];

/** Settings > Hardware & Runtime > Chat: context, reasoning, speed, llama.cpp options. */
export function ChatSpeedSettings({
  settings,
  hardware,
  update,
  action,
}: {
  settings: SettingsPayload;
  hardware: HardwarePayload | null;
  update: UpdateSettings;
  action?: ReactNode;
}) {
  const { t } = useI18n();
  const locale = useAppStore((s) => s.locale);
  const vals = settings.values;
  const context = Number(vals.llm_n_ctx ?? 8192);
  const preset = CONTEXTS.includes(String(context)) ? String(context) : "custom";
  const saved = (vals.llm_spec_profiles ?? {}) as Partial<Record<Vendor, Partial<Row>>>;
  const current = runtimeVendor(String(vals.llama_backend ?? "Auto"), hardware?.adapters ?? []);
  const off = vals.llm_speculation === "Off";
  const moe = vals.llama_moe_cache_cpu_share_enabled !== false;
  const layers = Number(vals.llm_n_gpu_layers ?? -1);
  const batch = Number(vals.llm_batch_size ?? 0);
  const reasoning = settings.reasoning_choices;
  // Seen on the closed fold: what is not on its default.
  const advanced = [
    layers !== -1 && `${t("Model layers on the graphics card (GPU layers)")}: ${layers}`,
    batch > 0 && `${t("Text read at once (batch size)")}: ${batch}`,
    (vals.llm_kv_cache_type ?? "Auto") !== "Auto" &&
      `${t("KV cache precision")}: ${String(vals.llm_kv_cache_type)}`,
    (vals.llm_flash_attn ?? "Auto") !== "Auto" &&
      `${t("Flash attention")}: ${t(String(vals.llm_flash_attn))}`,
    !moe && `${t("Enable MoE CPU cache sharing")}: ${t("Off")}`,
    String(vals.llama_server_args ?? ""),
  ]
    .filter(Boolean)
    .join(" · ");

  const setRow = (vendor: Vendor, key: keyof Row, value: number) =>
    void update({
      llm_spec_profiles: {
        ...saved,
        [vendor]: { ...DEFAULTS[vendor], ...saved[vendor], [key]: value },
      },
    });

  /** A row whose control is a list. */
  const choice = (
    key: string,
    label: string,
    hint: string | undefined,
    options: Array<string | { value: string; label: string }>,
    value = String(vals[key] ?? "Auto"),
    save: (value: string) => unknown = (next) => next,
  ) => (
    <SettingRow key={key} label={label} hint={hint} field={key}>
      <RfSelect
        size="sm"
        ariaLabel={label}
        value={value}
        onChange={(next) => void update({ [key]: save(next) })}
        options={options}
        className="w-full"
      />
    </SettingRow>
  );

  return (
    <>
      <SettingGroup title={t("Local chat runtime (llama.cpp)")} applies="chat" action={action}>
        {choice(
          "llm_n_ctx",
          t("Context window"),
          context === 0
            ? t(
                "Auto sizes the context from the model's layers and the free VRAM when it loads; the backend console shows the result.",
              )
            : t(
                "How much of a chat the model can see at once. A larger one takes more graphics memory.",
              ),
          [
            { value: "0", label: t("Auto: largest that fits the GPU") },
            ...CONTEXTS.slice(1).map((n) => ({
              value: n,
              label: t("{count} tokens", { count: Number(n).toLocaleString(locale) }),
            })),
            { value: "custom", label: t("Custom...") },
          ],
          preset,
          (value) => (value === "custom" ? 24576 : Number(value)),
        )}
        {preset === "custom" && (
          <SettingRow label={t("Custom context (tokens)")}>
            <NumberField
              label={t("Custom context (tokens)")}
              min={4096}
              step={1024}
              value={context}
              onCommit={(value) => void update({ llm_n_ctx: value })}
            />
          </SettingRow>
        )}
        {context === 0 && (
          <SettingRow
            label={t("VRAM left free (MiB)")}
            hint={t("Graphics memory the automatic context leaves for other programs.")}
            field="llm_vram_margin_mb"
          >
            <NumberField
              label={t("VRAM left free (MiB)")}
              min={256}
              max={16384}
              step={256}
              value={vals.llm_vram_margin_mb == null ? null : Number(vals.llm_vram_margin_mb)}
              placeholder={t("Auto")}
              onCommit={(value) => void update({ llm_vram_margin_mb: value })}
              onClear={() => void update({ llm_vram_margin_mb: null })}
            />
          </SettingRow>
        )}
        {choice(
          "llm_mmap",
          t("Loading chat models"),
          t(
            "Fast copies a model straight to the graphics card, about a third quicker. With less than 64 GB of RAM it can slow the whole PC down. Gentle reads it from the disk as it is needed. Auto chooses for each model.",
          ),
          [
            { value: "Auto", label: t("Auto") },
            { value: "Disabled", label: t("Fast (64 GB RAM or more)") },
            { value: "Enabled", label: t("Gentle (little RAM, slower)") },
          ],
        )}
        <SettingToggle
          label={t("Use GGUF model sampling defaults")}
          hint={t("Temperature and similar values as the model's maker recommends them.")}
          field="llm_use_model_defaults"
          checked={vals.llm_use_model_defaults !== false}
          onChange={(next) => void update({ llm_use_model_defaults: next })}
        />
      </SettingGroup>

      <SettingGroup
        title={t("Reasoning defaults")}
        description={t(
          "Whether a model thinks before it answers. More thinking gives better answers and takes longer. Auto leaves it to the model.",
        )}
      >
        {choice(
          "llm_chat_reasoning_mode",
          t("Chat reasoning mode"),
          undefined,
          reasoning?.chat_mode || ["Auto", "Off", "On"],
        )}
        {choice(
          "llm_chat_reasoning_effort",
          t("Chat reasoning effort"),
          undefined,
          reasoning?.chat_effort || ["Auto", "Low", "Medium", "High"],
        )}
        {choice(
          "llm_rewrite_reasoning_mode",
          t("Prompt rewrite reasoning mode"),
          undefined,
          reasoning?.rewrite_mode || ["Auto", "Off", "On"],
        )}
        {choice(
          "llm_rewrite_reasoning_effort",
          t("Prompt rewrite reasoning effort"),
          undefined,
          reasoning?.rewrite_effort || ["Auto", "Low", "Medium", "High"],
        )}
      </SettingGroup>

      <SettingGroup title={t("Pictures made in Chat")}>
        {choice(
          "llm_review_rounds",
          t("Review rounds"),
          t("When Chat checks its picture and finds a mistake, it can try again this often."),
          [
            { value: "0", label: t("Review only") },
            { value: "1", label: t("1 more try") },
            { value: "2", label: t("{count} more tries", { count: 2 }) },
            { value: "3", label: t("{count} more tries", { count: 3 }) },
          ],
          String(vals.llm_review_rounds ?? 2),
          Number,
        )}
      </SettingGroup>

      <SettingFold
        title={t("Faster answers (speculative decoding)")}
        summary={off ? t("Off") : t("On")}
        description={t(
          "A small helper guesses the next words and the chat model checks them, so quality stays the same.",
        )}
        applies="chat"
        fields={["llm_speculation", "llm_ngram_speculation", "llm_spec_profiles"]}
      >
        <SettingToggle
          label={t("Speculative decoding")}
          hint={t("Uses the model's built-in helper (MTP) or its drafter, when it has one.")}
          field="llm_speculation"
          checked={!off}
          onChange={(next) => void update({ llm_speculation: next ? "Auto" : "Off" })}
        />
        {!off && (
          <SettingToggle
            label={t("Reuse text from the conversation (n-gram)")}
            hint={t("Faster when an answer repeats much of your text, such as rewrites and edits.")}
            field="llm_ngram_speculation"
            checked={vals.llm_ngram_speculation === "On"}
            onChange={(next) => void update({ llm_ngram_speculation: next ? "On" : "Off" })}
          />
        )}
        {!off && (
          <SettingRow
            wide
            label={t("Tokens guessed per step, by GPU (0 = the drafter's own depth)")}
            hint={t(
              "How far ahead the helper guesses. Find fastest in Chat measures the best number for each model on this PC.",
            )}
            field="llm_spec_profiles"
          >
            <table className="text-[0.8125rem]">
              <thead>
                <tr className="text-left text-xs text-[var(--rf-text-dim)]">
                  <th className="pr-6 font-normal">{t("GPU")}</th>
                  <th className="pr-6 font-normal">{t("Drafter")}</th>
                  <th className="font-normal">{t("Built-in MTP")}</th>
                </tr>
              </thead>
              <tbody>
                {(Object.keys(DEFAULTS) as Vendor[]).map((vendor) => {
                  const row = { ...DEFAULTS[vendor], ...saved[vendor] };
                  return (
                    <tr key={vendor}>
                      <td className="py-1 pr-6">
                        {LABELS[vendor]}
                        {vendor === current && (
                          <span className="ml-1.5 text-[var(--rf-accent-text)]">
                            {t("(this PC)")}
                          </span>
                        )}
                      </td>
                      {(["drafter", "mtp"] as const).map((key) => (
                        <td key={key} className="py-1 pr-6">
                          <NumberField
                            label={`${LABELS[vendor]} ${key === "mtp" ? t("Built-in MTP") : t("Drafter")}`}
                            min={key === "mtp" ? 1 : 0}
                            max={key === "mtp" ? 8 : 32}
                            value={row[key]}
                            onCommit={(value) => setRow(vendor, key, value)}
                            className="w-20"
                          />
                        </td>
                      ))}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </SettingRow>
        )}
      </SettingFold>

      <SettingFold
        title={t("Advanced llama.cpp options")}
        summary={advanced || t("Auto")}
        applies="chat"
        fields={[
          "llm_n_gpu_layers",
          "llm_batch_size",
          "llm_kv_cache_type",
          "llm_flash_attn",
          "llama_moe_cache_cpu_share_enabled",
          "llama_moe_cache_cpu_share",
          "llama_server_args",
        ]}
      >
        <SettingRow
          label={t("Model layers on the graphics card (GPU layers)")}
          hint={t("Empty: as many as fit. 0 runs the whole model on the processor.")}
          field="llm_n_gpu_layers"
        >
          <NumberField
            label={t("Model layers on the graphics card (GPU layers)")}
            min={-1}
            max={256}
            value={layers === -1 ? null : layers}
            placeholder={t("Auto")}
            onCommit={(value) => void update({ llm_n_gpu_layers: value })}
            onClear={() => void update({ llm_n_gpu_layers: -1 })}
          />
        </SettingRow>
        <SettingRow
          label={t("Text read at once (batch size)")}
          hint={t(
            "Tokens of your message the model reads in one step. More reads long texts faster and takes more memory.",
          )}
          field="llm_batch_size"
        >
          <NumberField
            label={t("Text read at once (batch size)")}
            min={0}
            max={16384}
            step={128}
            value={batch || null}
            placeholder={t("Auto")}
            onCommit={(value) => void update({ llm_batch_size: value })}
            onClear={() => void update({ llm_batch_size: 0 })}
          />
        </SettingRow>
        {choice(
          "llm_kv_cache_type",
          t("KV cache precision"),
          t("How exactly the model remembers the chat. q8_0 and q4_0 fit a longer one."),
          ["Auto", "f16", "q8_0", "q4_0"],
        )}
        {choice(
          "llm_flash_attn",
          t("Flash attention"),
          t("A quicker calculation that needs less memory. Auto lets llama.cpp decide."),
          ["Auto", "On", "Off"],
        )}
        <SettingToggle
          label={t("Enable MoE CPU cache sharing")}
          hint={t(
            "For mixture-of-experts models too large for the card: the processor calculates part of them once the GPU cache is full. Works only with --moe-cache-mib in the extra arguments.",
          )}
          field="llama_moe_cache_cpu_share_enabled"
          checked={moe}
          onChange={(next) => void update({ llama_moe_cache_cpu_share_enabled: next })}
        />
        {moe && (
          <SettingRow
            label={t("MoE CPU cache share (0-1)")}
            hint={t("The processor's part of that work: 0.5 is half.")}
            field="llama_moe_cache_cpu_share"
          >
            <NumberField
              label={t("MoE CPU cache share (0-1)")}
              min={0}
              max={1}
              step={0.05}
              value={Number(vals.llama_moe_cache_cpu_share ?? 0.5)}
              onCommit={(value) => void update({ llama_moe_cache_cpu_share: value })}
            />
          </SettingRow>
        )}
        <SettingRow
          wide
          label={t("Extra llama.cpp arguments")}
          hint={t("Added to the llama.cpp command. They win over the settings on this page.")}
          field="llama_server_args"
        >
          <TextField
            mono
            label={t("Extra llama.cpp arguments")}
            value={String(vals.llama_server_args ?? "")}
            placeholder={t("Optional, e.g. --reasoning off")}
            onCommit={(value) => void update({ llama_server_args: value })}
          />
        </SettingRow>
      </SettingFold>
    </>
  );
}
