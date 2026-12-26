import type { ComponentType } from "react";
import {
  AudioLines,
  Box,
  Image as ImageIcon,
  Lightbulb,
  Mail,
  MessageSquare,
  ScanEye,
  UtensilsCrossed,
  Video,
} from "lucide-react";
import { EmptyState } from "@/components/ui/EmptyState";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

/** An empty chat: what it can do and four messages to start from, matching the
 * abilities that are on. Without a chat model, the way to one. */
export function ChatStart({
  noModel,
  makes,
  visionOn,
  canMakePictures,
  onExample,
  onAttachPicture,
}: {
  noModel: boolean;
  makes: string[];
  visionOn: boolean;
  /** An image model is installed: the first example is a picture, also while that is off. */
  canMakePictures: boolean;
  /** ``media``: what the example has Chat make. */
  onExample: (text: string, media?: string) => void;
  onAttachPicture: () => void;
}) {
  const { t } = useI18n();
  const openModels = useAppStore((s) => s.openModels);
  if (noModel) {
    return (
      <EmptyState
        icon={MessageSquare}
        title={t("No chat model is installed yet")}
        description={t("Chat needs a model on this PC. The Models page helps you choose one.")}
      >
        <button
          type="button"
          onClick={() => openModels("chat", true)}
          className="rf-btn-primary h-10 cursor-pointer px-4 text-sm"
        >
          {t("Find a model")}
        </button>
      </EmptyState>
    );
  }

  type Example = {
    icon: ComponentType<{ className?: string }>;
    text: string;
    show: boolean;
    media?: string;
    needsPicture?: boolean;
  };
  const examples: Example[] = [
    {
      icon: ImageIcon,
      text: t("Make a picture of a lighthouse in a storm at night"),
      show: makes.includes("image") || canMakePictures,
      media: "image",
    },
    {
      icon: Video,
      text: t("Make a short video of waves rolling onto a beach"),
      show: makes.includes("video"),
    },
    {
      icon: Box,
      text: t("Make a 3D model of a small wooden chair"),
      show: makes.includes("3d"),
    },
    {
      icon: AudioLines,
      text: t("Make calm piano music for reading"),
      show: makes.includes("audio") && makes.length < 4,
    },
    {
      icon: Lightbulb,
      text: t("Explain in simple words how a rainbow forms"),
      show: true,
    },
    { icon: ScanEye, text: t("Describe this picture"), show: visionOn, needsPicture: true },
    {
      icon: Mail,
      text: t("Write a friendly email that moves our meeting to Friday"),
      show: true,
    },
    {
      icon: UtensilsCrossed,
      text: t("Give me five dinner ideas with rice and eggs"),
      show: true,
    },
  ];

  return (
    <div className="mx-auto w-full max-w-2xl">
      <EmptyState
        icon={MessageSquare}
        title={t("Start a conversation")}
        description={t(
          "Chat runs on this PC. It writes, explains, and reads documents and pictures. Below the message box you choose what else it can make.",
        )}
      />
      <div className="grid gap-2 sm:grid-cols-2">
        {examples
          .filter((example) => example.show)
          .slice(0, 4)
          .map(({ icon: Icon, text, media, needsPicture }) => (
            <button
              key={text}
              type="button"
              onClick={() => {
                onExample(text, media);
                if (needsPicture) onAttachPicture();
              }}
              className="rf-card flex min-h-14 cursor-pointer items-center gap-3 px-4 py-3 text-left text-sm"
            >
              <Icon className="h-4 w-4 shrink-0 text-[var(--rf-text-dim)]" />
              <span>{text}</span>
            </button>
          ))}
      </div>
    </div>
  );
}
