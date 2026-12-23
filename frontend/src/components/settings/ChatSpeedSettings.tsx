import React from "react";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { useI18n } from "@/i18n/useI18n";
import { RfSelect } from "@/components/RfSelect";

import { runtimeVendor, type Adapter, type Vendor } from "@/lib/chatSpeed";

type Row = { drafter: number; mtp: number };

// Mirrors backends/llama/speculation.py: what was measured, per GPU vendor.
const DEFAULTS: Record<Vendor, Row> = {
  amd: { drafter: 3, mtp: 2 },
  nvidia: { drafter: 0, mtp: 2 },
  intel: { drafter: 3, mtp: 2 },
  apple: { drafter: 3, mtp: 2 },
  cpu: { drafter: 3, mtp: 2 },
};
const LABELS: Record<Vendor, string> = {
  amd: "AMD",
  nvidia: "NVIDIA",
  intel: "Intel",
  apple: "Apple",
  cpu: "CPU",
};
/** llama.cpp options most people leave on Auto, with the choices each takes. */
const ADVANCED = [
  { key: "llm_flash_attn", label: "Flash attention", values: ["Auto", "On", "Off"] },
  {
    key: "llm_kv_cache_type",
    label: "KV cache precision",
    values: ["Auto", "f16", "q8_0", "q4_0"],
  },
] as const;
const CONTEXTS = ["0", "8192", "16384", "32768", "65536", "131072"];

/** Settings > Hardware & Runtime: context window and speculative decoding. */
export const ChatSpeedSettings: React.FC<{
  vals: Record<string, unknown>;
  update: (values: Record<string, unknown>) => void;
  adapters: Adapter[];
}> = ({ vals, update, adapters }) => {
  const { t } = useI18n();
  const context = Number(vals.llm_n_ctx ?? 8192);
  const preset = CONTEXTS.includes(String(context)) ? String(context) : "custom";
  const saved = (vals.llm_spec_profiles ?? {}) as Partial<Record<Vendor, Partial<Row>>>;
  const current = runtimeVendor(String(vals.llama_backend ?? "Auto"), adapters);
  const off = vals.llm_speculation === "Off";

  const setRow = (vendor: Vendor, key: keyof Row, value: number) =>
    update({
      llm_spec_profiles: {
        ...saved,
        [vendor]: { ...DEFAULTS[vendor], ...saved[vendor], [key]: value },
      },
    });

  return (
    <div className="pt-2 border-t border-[var(--rf-border)] space-y-3">
      <div className="text-xs font-semibold text-[var(--rf-text-muted)]">
        {t("Context and speed")}
      </div>
      <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-3">
        <div>
          <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
            {t("Context window")}
          </label>
          <RfSelect
            size="sm"
            value={preset}
            onChange={(value) => update({ llm_n_ctx: value === "custom" ? 24576 : Number(value) })}
            options={[
              { value: "0", label: t("Auto: largest that fits the GPU") },
              ...CONTEXTS.slice(1).map((n) => ({
                value: n,
                label: t("{count} tokens", { count: Number(n).toLocaleString() }),
              })),
              { value: "custom", label: t("Custom...") },
            ]}
            className="w-full"
          />
        </div>
        {preset === "custom" && (
          <div>
            <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
              {t("Custom context (tokens)")}
            </label>
            <input
              type="number"
              min={4096}
              step={1024}
              value={context}
              onChange={(e) => update({ llm_n_ctx: Math.max(4096, Number(e.target.value)) })}
              className="rf-input w-full px-2.5 py-1.5 text-xs"
            />
          </div>
        )}
        {context === 0 && (
          <div>
            <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
              {t("VRAM left free (MiB)")}
            </label>
            <input
              type="number"
              min={256}
              max={16384}
              step={256}
              value={vals.llm_vram_margin_mb == null ? "" : Number(vals.llm_vram_margin_mb)}
              placeholder={t("Auto")}
              onChange={(e) =>
                update({ llm_vram_margin_mb: e.target.value ? Number(e.target.value) : null })
              }
              className="rf-input w-full px-2.5 py-1.5 text-xs"
            />
          </div>
        )}
        <div>
          <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
            {t("Speculative decoding")}
          </label>
          <RfSelect
            size="sm"
            value={off ? "Off" : "Auto"}
            onChange={(value) => update({ llm_speculation: value })}
            options={[
              { value: "Auto", label: t("Auto: the model's MTP head or its drafter") },
              { value: "Off", label: t("Off") },
            ]}
            className="w-full"
          />
        </div>
        <div>
          <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
            {t("Loading chat models")}
          </label>
          <RfSelect
            size="sm"
            value={String(vals.llm_mmap ?? "Auto")}
            onChange={(value) => update({ llm_mmap: value })}
            options={[
              { value: "Auto", label: t("Auto") },
              { value: "Disabled", label: t("Fast (64 GB RAM or more)") },
              // Only for profiles that chose it before.
              ...(vals.llm_mmap === "Enabled" ? [{ value: "Enabled", label: t("Enabled") }] : []),
            ]}
            className="w-full"
          />
        </div>
        <div>
          <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
            {t("Review rounds")}
          </label>
          <RfSelect
            size="sm"
            value={String(vals.llm_review_rounds ?? 2)}
            onChange={(value) => update({ llm_review_rounds: Number(value) })}
            options={[
              { value: "0", label: t("Review only") },
              { value: "1", label: t("1 more try") },
              { value: "2", label: t("{count} more tries", { count: 2 }) },
              { value: "3", label: t("{count} more tries", { count: 3 }) },
            ]}
            className="w-full"
          />
        </div>
        {!off && (
          <div>
            <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
              {t("Reuse text from the conversation (n-gram)")}
            </label>
            <RfSelect
              size="sm"
              value={vals.llm_ngram_speculation === "On" ? "On" : "Off"}
              onChange={(value) => update({ llm_ngram_speculation: value })}
              options={[
                { value: "Off", label: t("Off") },
                { value: "On", label: t("On: faster rewrites and edits") },
              ]}
              className="w-full"
            />
          </div>
        )}
      </div>
      <p className="text-[0.6875rem] text-[var(--rf-text-dim)]">
        {t("Fast (64 GB RAM or more)")}:{" "}
        {t(
          "Copies chat models straight to the graphics card instead of mapping their files: about a third faster here (17 GB in 8 s instead of 11 s). For PCs with 64 GB of RAM or more and an NVMe drive; with less RAM it can slow the whole PC down. Models used before stay in free RAM either way. Applies when a model loads again.",
        )}
      </p>
      <p className="text-[0.6875rem] text-[var(--rf-text-dim)]">
        {context === 0
          ? t(
              "Auto sizes the context from the model's layers and the free VRAM when it loads; the backend console shows the result.",
            )
          : t("A larger context takes more VRAM; the model loads again when this changes.")}
      </p>
      {!off && (
        <div className="space-y-1.5">
          <div className="text-[0.6875rem] text-[var(--rf-text-muted)]">
            {t("Tokens guessed per step, by GPU (0 = the drafter's own depth)")}
          </div>
          <table className="text-xs">
            <thead>
              <tr className="text-[var(--rf-text-dim)]">
                <th className="text-left font-normal pr-4">{t("GPU")}</th>
                <th className="text-left font-normal pr-4">{t("Drafter")}</th>
                <th className="text-left font-normal">{t("Built-in MTP")}</th>
              </tr>
            </thead>
            <tbody>
              {(Object.keys(DEFAULTS) as Vendor[])
                .filter((v) => v !== "apple")
                .map((vendor) => {
                  const row = { ...DEFAULTS[vendor], ...saved[vendor] };
                  return (
                    <tr key={vendor}>
                      <td className="pr-4 py-0.5">
                        {LABELS[vendor]}
                        {vendor === current && (
                          <span className="ml-1.5 text-[var(--rf-accent)]">{t("(this PC)")}</span>
                        )}
                      </td>
                      {(["drafter", "mtp"] as const).map((key) => (
                        <td key={key} className="pr-4 py-0.5">
                          <input
                            type="number"
                            aria-label={`${LABELS[vendor]} ${key}`}
                            min={key === "mtp" ? 1 : 0}
                            max={key === "mtp" ? 8 : 32}
                            value={row[key]}
                            onChange={(e) => setRow(vendor, key, Number(e.target.value))}
                            className="rf-input w-16 px-2 py-0.5 text-xs"
                          />
                        </td>
                      ))}
                    </tr>
                  );
                })}
            </tbody>
          </table>
          <p className="text-[0.6875rem] text-[var(--rf-text-dim)]">
            {t(
              "Measured on an RX 7900 XTX: Muse Glimmer 1.5 with its drafter ran 98 tokens/s guessing 3 and 61 guessing 15; Qwen4 with its MTP head 190 tokens/s, 132 without; gpt-oss-20b ran fastest without a drafter. Find fastest in Chat measures each model on this PC. The model checks every guessed token, so quality stays the same; now and then a close word choice differs.",
            )}
          </p>
        </div>
      )}
      <CollapsibleSection title={t("Advanced llama.cpp options")}>
        <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {ADVANCED.map(({ key, label, values }) => (
            <div key={key}>
              <span className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                {t(label)}
              </span>
              <RfSelect
                size="sm"
                value={String(vals[key] ?? "Auto")}
                onChange={(value) => update({ [key]: value })}
                options={values.map((value) => ({ value, label: t(value) }))}
                className="w-full"
              />
            </div>
          ))}
        </div>
        <label className="block">
          <span className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
            {t("Extra llama.cpp arguments")}
          </span>
          <input
            type="text"
            defaultValue={String(vals.llama_server_args ?? "")}
            onBlur={(e) => {
              if (e.target.value !== String(vals.llama_server_args ?? ""))
                update({ llama_server_args: e.target.value.trim() });
            }}
            placeholder={t("Optional, e.g. --reasoning off")}
            className="rf-input w-full px-2.5 py-1.5 text-xs font-mono"
          />
        </label>
        <p className="text-[0.6875rem] text-[var(--rf-text-dim)]">
          {t(
            "A smaller KV cache precision fits a longer context in the same VRAM. The model loads again when one of these changes.",
          )}
        </p>
      </CollapsibleSection>
    </div>
  );
};
