import { Wand2 } from "lucide-react";
import { ChatPopover, SwitchRow } from "@/components/chat/ChatPopover";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

/** What this chat may do when asked, each an on/off switch with its explanation. The
 * button names what is on. The model is told these names too (server/routes/chat.py). */
export function ChatAbilities({
  makes,
  onToggleMedia,
  installed,
  imageDraft,
  onToggleDraft,
  visionOn,
  onToggleVision,
  textOnlyModel,
  reviewOn,
  reviewAllowed,
  onToggleReview,
}: {
  makes: string[];
  onToggleMedia: (media: string) => void;
  /** Whether a model for this kind is installed; true while that is not known yet. */
  installed: (media: string) => boolean;
  imageDraft: boolean;
  onToggleDraft: () => void;
  visionOn: boolean;
  onToggleVision: () => void;
  textOnlyModel: boolean;
  reviewOn: boolean;
  reviewAllowed: boolean;
  onToggleReview: () => void;
}) {
  const { t } = useI18n();
  const openModels = useAppStore((s) => s.openModels);
  // The names of Video and 3D say it all.
  const media: Array<[string, string, string?]> = [
    ["image", t("Image"), t("New pictures, and changes to yours")],
    ["video", t("Video")],
    ["3d", t("3D")],
    ["audio", t("Audio"), t("Speech, music and sounds")],
  ];
  const on = media
    .filter(([kind]) => makes.includes(kind) && installed(kind))
    .map(([, name]) => name);

  return (
    <ChatPopover
      icon={Wand2}
      label={t("What Chat may do")}
      text={on.length ? t("Can make: {list}", { list: on.join(", ") }) : t("Can make: text only")}
      variant="ghost"
      width="w-[23rem]"
      up
    >
      {() => (
        <>
          <h2 className="rf-heading px-2.5 pb-1 pt-1.5">{t("What Chat may do")}</h2>
          <p className="rf-hint px-2.5 pb-1">
            {t("Switch on what Chat may make when you ask for it.")}
          </p>
          {media
            .filter(([kind]) => installed(kind))
            .map(([kind, name, hint]) => (
              <div key={kind}>
                <SwitchRow
                  label={name}
                  hint={hint}
                  checked={makes.includes(kind)}
                  onChange={() => onToggleMedia(kind)}
                />
                {kind === "image" && makes.includes("image") && (
                  <div className="ml-4 border-l border-[var(--rf-border)] pl-1">
                    <SwitchRow
                      label={t("Draft only")}
                      hint={t(
                        "Write the image prompt for the Images page without making the picture",
                      )}
                      checked={imageDraft}
                      onChange={onToggleDraft}
                    />
                  </div>
                )}
              </div>
            ))}
          {media.some(([kind]) => !installed(kind)) && (
            <p className="rf-hint px-2.5 pb-1.5 pt-1">
              {t("With a model of its own, Chat can also make:")}{" "}
              {media
                .filter(([kind]) => !installed(kind))
                .map(([kind, name]) => (
                  <button
                    key={kind}
                    type="button"
                    title={t("Find a model")}
                    onClick={() => openModels(kind === "image" ? "images" : kind, true)}
                    className="mr-2 cursor-pointer text-[var(--rf-accent-text)] hover:underline"
                  >
                    {name}
                  </button>
                ))}
            </p>
          )}
          <hr className="mx-2.5 my-1.5 border-[var(--rf-border)]" />
          <SwitchRow
            label={t("Vision")}
            hint={
              textOnlyModel
                ? t(
                    "Attached pictures are read by the Vision model, then passed to this text-only model",
                  )
                : t("Let the chat model read attached pictures")
            }
            checked={visionOn}
            onChange={onToggleVision}
          />
          <SwitchRow
            label={t("Review")}
            hint={
              reviewAllowed
                ? t(
                    "After making a picture, video or 3D model, Chat looks at it and says whether it fits your request.",
                  )
                : t("Turn on Image, Video or 3D first: Review checks what Chat made.")
            }
            checked={reviewAllowed && reviewOn}
            disabled={!reviewAllowed}
            onChange={onToggleReview}
          />
        </>
      )}
    </ChatPopover>
  );
}
