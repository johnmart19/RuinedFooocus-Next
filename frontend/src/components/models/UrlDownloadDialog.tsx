import { useState } from "react";
import { apiFetch } from "@/api/client";
import { ModelDialog } from "@/components/models/ModelDialog";
import { RfSelect } from "@/components/RfSelect";
import { Field } from "@/components/ui/Field";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

// Kept while the window is open: closing the dialog by accident loses nothing.
let typed = { url: "", filename: "", folder: "" };

const isCivitai = (address: URL) =>
  ["civitai.com", "civitai.red"].includes(address.hostname) &&
  /^\/(?:models\/|api\/download\/models\/)/.test(address.pathname);

/** The name to save as; empty for a Civitai page, whose file the server finds. */
function nameFromUrl(url: string): string {
  try {
    const address = new URL(url);
    return isCivitai(address) ? "" : decodeURIComponent(address.pathname.split("/").pop() || "");
  } catch {
    return "model.safetensors";
  }
}

/** Download any model file by its address, into the folder of its type. */
export function UrlDownloadDialog({ media, onClose }: { media: string; onClose: () => void }) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [form, setForm] = useState(() => ({
    ...typed,
    folder: typed.folder || (media === "chat" ? "llm" : "checkpoints"),
  }));
  const [starting, setStarting] = useState(false);
  const update = (patch: Partial<typeof form>) => {
    typed = { ...form, ...patch };
    setForm(typed);
  };

  const start = async () => {
    const url = form.url.trim();
    if (!url || starting) return;
    setStarting(true);
    try {
      const result = await apiFetch<{ download: { filename: string } }>(
        "/api/v1/models/downloads",
        {
          method: "POST",
          body: JSON.stringify({
            url,
            filename: form.filename.trim() || nameFromUrl(url) || undefined,
            path_key: form.folder,
            media: media === "chat" ? null : media,
          }),
        },
      );
      pushToast("info", t("Started download: {name}", { name: result.download.filename }));
      typed = { url: "", filename: "", folder: "" };
      onClose();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Could not start URL download."));
      setStarting(false);
    }
  };

  return (
    <ModelDialog
      title={t("Download model from URL")}
      onClose={onClose}
      footer={
        <>
          <button
            type="button"
            onClick={onClose}
            className="rf-btn-secondary min-h-9 cursor-pointer px-3 text-xs"
          >
            {t("Cancel")}
          </button>
          <button
            type="button"
            disabled={!form.url.trim() || starting}
            onClick={() => void start()}
            className="rf-btn-primary min-h-9 cursor-pointer px-4 text-xs"
          >
            {t("Start download")}
          </button>
        </>
      }
    >
      <Field
        label={t("Direct file URL")}
        hint={t("A Civitai model page works too: its file is found for you.")}
      >
        <input
          type="url"
          data-autofocus
          aria-label={t("Direct file URL")}
          value={form.url}
          onChange={(e) => update({ url: e.target.value })}
          onKeyDown={(e) => e.key === "Enter" && void start()}
          placeholder="https://huggingface.co/.../resolve/main/model.safetensors"
          className="rf-input min-h-9 w-full px-3 text-sm"
        />
      </Field>
      <div className="grid gap-4 sm:grid-cols-2">
        <Field label={t("Save folder")}>
          <RfSelect
            ariaLabel={t("Save folder")}
            value={form.folder}
            onChange={(folder) => update({ folder })}
            options={[
              { value: "checkpoints", label: t("Checkpoints") },
              { value: "diffusion_models", label: t("Diffusion Models / UNET") },
              { value: "loras", label: t("LoRAs") },
              { value: "controlnet", label: t("ControlNets") },
              { value: "vae", label: t("VAE") },
              { value: "clip", label: t("Text Encoders (CLIP)") },
              { value: "upscalers", label: t("Upscalers") },
              { value: "embeddings", label: t("Embeddings") },
              { value: "llm", label: t("Chat models (GGUF)") },
              { value: "vision", label: t("Vision Projectors (GGUF)") },
              { value: "workflows", label: t("Workflow files (JSON or ZIP)") },
            ]}
            className="w-full"
          />
        </Field>
        <Field label={t("Filename (optional)")}>
          <input
            type="text"
            aria-label={t("Filename (optional)")}
            value={form.filename}
            onChange={(e) => update({ filename: e.target.value })}
            placeholder={t("Auto from URL")}
            className="rf-input min-h-[38px] w-full px-3 text-sm"
          />
        </Field>
      </div>
    </ModelDialog>
  );
}
