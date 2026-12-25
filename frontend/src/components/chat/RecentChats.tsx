import { useState } from "react";
import { History, Trash2 } from "lucide-react";
import { ChatPopover } from "@/components/chat/ChatPopover";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";
import { dateTime } from "@/lib/dateTime";
import { useAppStore } from "@/stores/useAppStore";
import { confirmAction } from "@/lib/ask";
import { deleteChat, loadChats, type SavedChat } from "@/lib/chatHistory";

/** The saved conversations: open one, or delete it. */
export function RecentChats<M>({
  currentId,
  disabled,
  onOpen,
  onDeletedCurrent,
}: {
  currentId: string;
  disabled: boolean;
  onOpen: (chat: SavedChat<M>) => void;
  onDeletedCurrent: () => void;
}) {
  const { t } = useI18n();
  const locale = useAppStore((s) => s.locale);
  const [chats, setChats] = useState<SavedChat<M>[]>([]);
  return (
    <ChatPopover
      icon={History}
      label={t("Recent chats")}
      text={t("Recent chats")}
      textClassName="hidden xl:inline"
      role="menu"
      align="right"
      disabled={disabled}
      onOpen={() => setChats(loadChats<M>())}
    >
      {(close) =>
        chats.length === 0 ? (
          <p className="px-2.5 py-2 text-[0.8125rem] text-[var(--rf-text-muted)]">
            {t("No saved chats yet.")}
          </p>
        ) : (
          chats.map((chat) => (
            <div
              key={chat.id}
              className={`flex items-center gap-1 rounded-lg pr-1 ${
                chat.id === currentId
                  ? "bg-[var(--rf-accent-soft)]"
                  : "hover:bg-[var(--rf-bg-hover)]"
              }`}
            >
              <button
                type="button"
                role="menuitem"
                aria-current={chat.id === currentId || undefined}
                onClick={() => {
                  onOpen(chat);
                  close();
                }}
                className="min-w-0 flex-1 cursor-pointer rounded-lg px-2.5 py-2 text-left"
              >
                <span className="block truncate text-[0.8125rem]">
                  {chat.title || t("New chat")}
                </span>
                <span className="rf-hint block">{dateTime(new Date(chat.updated), locale)}</span>
              </button>
              <IconButton
                icon={Trash2}
                label={t("Delete {name}", { name: chat.title || t("New chat") })}
                className="hover:text-[var(--rf-danger)]!"
                onClick={async () => {
                  const name = chat.title || t("New chat");
                  if (
                    !(await confirmAction(
                      t("Delete {name}", { name }),
                      t("Delete {name}? This cannot be undone.", { name }),
                      t("Delete"),
                    ))
                  ) {
                    return;
                  }
                  deleteChat(chat.id);
                  setChats(loadChats<M>());
                  if (chat.id === currentId) onDeletedCurrent();
                }}
              />
            </div>
          ))
        )
      }
    </ChatPopover>
  );
}
