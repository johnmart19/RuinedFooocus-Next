import type { MediaSettings } from "@/api/types";
import { MediaDropZone } from "@/components/ui/MediaDropZone";
import type { InputKind } from "@/components/workspace/stageInputs";
import { useI18n } from "@/i18n/useI18n";
import {
  inputFieldHint,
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
          <MediaDropZone
            key={kind}
            kind={kind}
            label={labels[kind]}
            accept={`${kind}/*`}
            field={FIELDS[kind]}
            pickFromGallery
            hint={hint ? t(hint) : null}
            required={required[kind]}
            value={draft[FIELDS[kind]]}
            onChange={(next) => onUpdateDraft({ [FIELDS[kind]]: next })}
          />
        );
      })}
    </>
  );
}
