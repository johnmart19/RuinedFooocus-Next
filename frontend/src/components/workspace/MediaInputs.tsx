import { Fragment } from "react";
import type { MediaSettings } from "@/api/types";
import { MediaDropZone } from "@/components/ui/MediaDropZone";
import type { InputKind } from "@/components/workspace/stageInputs";
import { useI18n } from "@/i18n/useI18n";
import {
  inputFieldHint,
  takesEndImage,
  type DerivedCapabilities,
  type WorkspaceDraft,
} from "@/lib/workspaceCapabilities";

const FIELDS = { image: "startImage", video: "inputVideo", audio: "inputAudio" } as const;

/** The files a video, audio or 3D model starts from. The empty stage shows them large;
 * once a result is there, the settings do. */
export function MediaInputs({
  kinds,
  media,
  caps,
  draft,
  onUpdateDraft,
}: {
  kinds: InputKind[];
  media: MediaSettings;
  caps: DerivedCapabilities;
  draft: WorkspaceDraft;
  onUpdateDraft: (patch: Partial<WorkspaceDraft>) => void;
}) {
  const { t } = useI18n();
  const required = {
    image: caps.requiresMediaImage,
    video: caps.requiresMediaVideo,
    audio: caps.requiresMediaAudio,
  };
  const labels = {
    image: media.kind === "3d" || required.image ? t("Input image") : t("Start image"),
    video: t("Input video"),
    audio: t("Input audio"),
  };
  return (
    <>
      {kinds.map((kind) => {
        const hint = inputFieldHint(media, kind);
        return (
          <Fragment key={kind}>
            <MediaDropZone
              kind={kind}
              label={labels[kind]}
              accept={`${kind}/*`}
              field={FIELDS[kind]}
              pickFromGallery
              hint={hint ? t(hint) : null}
              required={required[kind]}
              value={draft[FIELDS[kind]]}
              onChange={(next) =>
                onUpdateDraft({
                  [FIELDS[kind]]: next,
                  // An end image alone has no use.
                  ...(kind === "image" && !next ? { endImage: null } : {}),
                })
              }
            />
            {kind === "image" && takesEndImage(caps, draft) && (
              <MediaDropZone
                kind="image"
                label={t("End image")}
                accept="image/*"
                field="endImage"
                pickFromGallery
                required={caps.requiresEndImage}
                hint={
                  caps.requiresEndImage
                    ? t("The clip ends on this picture.")
                    : `${t("Optional.")} ${t("The clip ends on this picture.")}`
                }
                value={draft.endImage ?? null}
                onChange={(endImage) => onUpdateDraft({ endImage })}
              />
            )}
          </Fragment>
        );
      })}
    </>
  );
}
