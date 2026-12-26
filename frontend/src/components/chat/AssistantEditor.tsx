import { useState } from "react";
import { Image as ImageIcon, Trash2 } from "lucide-react";
import { apiFetch } from "@/api/client";
import type { AssistantItem } from "@/api/types";
import { ChatDialog } from "@/components/chat/ChatDialog";
import { Field } from "@/components/ui/Field";
import { useI18n } from "@/i18n/useI18n";
import { confirmAction } from "@/lib/ask";
import { useAppStore } from "@/stores/useAppStore";

/** Make an assistant, or change one: its name, instructions and picture. */
export function AssistantEditor({
  assistant,
  picture,
  startup,
  onStartup,
  onSaved,
  onDeleted,
  onClose,
}: {
  /** The one to change; none makes a new one. */
  assistant: AssistantItem | null;
  picture: string;
  /** The assistant new chats begin with. */
  startup: string;
  onStartup: (identity: string) => Promise<void>;
  onSaved: (identity: string) => Promise<void>;
  onDeleted: () => Promise<void>;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [name, setName] = useState(assistant?.name ?? "");
  const [system, setSystem] = useState(assistant?.system ?? "");
  const [avatar, setAvatar] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const identity = assistant?.identity ?? null;
  const changed =
    name !== (assistant?.name ?? "") || system !== (assistant?.system ?? "") || Boolean(avatar);

  const save = async () => {
    if (!name.trim() || saving) return;
    setSaving(true);
    try {
      const res = await apiFetch<{ identity: string }>("/api/v1/chat/assistants", {
        method: "POST",
        body: JSON.stringify({ identity, name: name.trim(), system, avatar_data: avatar }),
      });
      await onSaved(res.identity);
      pushToast("success", t("Saved assistant."));
      onClose();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Could not save assistant."));
      setSaving(false);
    }
  };

  const remove = async () => {
    if (!identity?.startsWith("user:")) return;
    if (
      !(await confirmAction(
        t("Delete assistant"),
        t("Delete the assistant {name} and what it remembers? This cannot be undone.", { name }),
        t("Delete"),
      ))
    )
      return;
    try {
      await apiFetch(`/api/v1/chat/assistants/${encodeURIComponent(identity)}`, {
        method: "DELETE",
      });
      await onDeleted();
      pushToast("success", t("Deleted assistant."));
      onClose();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Could not delete assistant."));
    }
  };

  return (
    <ChatDialog
      title={identity ? t("Edit assistant") : t("Create new assistant")}
      onClose={onClose}
      keepOnOutsideClick={changed}
      footer={
        <>
          {identity?.startsWith("user:") && (
            <button
              type="button"
              onClick={() => void remove()}
              className="rf-btn-danger mr-auto inline-flex h-9 cursor-pointer items-center gap-1.5 px-3 text-[0.8125rem]"
            >
              <Trash2 className="h-4 w-4" />
              {t("Delete")}
            </button>
          )}
          <button
            type="button"
            onClick={onClose}
            className="rf-btn-secondary h-9 cursor-pointer px-4 text-[0.8125rem]"
          >
            {t("Cancel")}
          </button>
          <button
            type="button"
            disabled={!name.trim() || saving}
            onClick={() => void save()}
            className="rf-btn-primary h-9 cursor-pointer px-5 text-[0.8125rem]"
          >
            {saving ? t("Saving...") : t("Save")}
          </button>
        </>
      }
    >
      <div className="space-y-4 overflow-y-auto p-5">
        <Field label={t("Name")}>
          <input
            type="text"
            aria-label={t("Name")}
            autoFocus
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder={t("My Creative Assistant")}
            className="rf-input w-full px-3 py-2 text-sm"
          />
        </Field>
        <Field label={t("System instructions")}>
          <textarea
            rows={7}
            aria-label={t("System instructions")}
            value={system}
            onChange={(e) => setSystem(e.target.value)}
            placeholder={t(
              "For example: You are a patient language teacher. Correct my mistakes and answer briefly.",
            )}
            className="rf-input w-full px-3 py-2 text-sm leading-relaxed"
          />
        </Field>
        <Field label={t("Avatar (optional)")}>
          <div className="flex items-center gap-3">
            {(avatar || (identity && picture)) && (
              <img src={avatar || picture} alt="" className="h-12 w-12 rounded-xl object-cover" />
            )}
            <label className="rf-btn-secondary flex h-8 cursor-pointer items-center gap-1.5 px-3 text-[0.8125rem] focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[var(--rf-accent)]">
              <ImageIcon className="h-4 w-4" />
              {t("Choose a picture")}
              <input
                type="file"
                accept="image/*"
                className="sr-only"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = "";
                  if (!file) return;
                  const reader = new FileReader();
                  reader.onload = () => {
                    if (typeof reader.result === "string") setAvatar(reader.result);
                  };
                  reader.readAsDataURL(file);
                }}
              />
            </label>
          </div>
        </Field>
        {identity && (
          <label className="flex cursor-pointer items-center gap-2 text-[0.8125rem]">
            <input
              type="checkbox"
              checked={startup === identity}
              onChange={(e) => void onStartup(e.target.checked ? identity : "__normal__")}
            />
            <span>{t("Use for new chats at startup")}</span>
          </label>
        )}
      </div>
    </ChatDialog>
  );
}
