import { useEffect, useState } from "react";
import { AudioLines, Box, Film, Loader2, Paintbrush } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";
import {
  handoffKind,
  hasSoundtrack,
  sendImageTo,
  soundtrackToAudio,
  textureMesh,
  type HandoffFile,
  useHandoffTargets,
} from "@/lib/handoff";
import { useAppStore } from "@/stores/useAppStore";

/**
 * The buttons that carry a result to the next workspace, named the same
 * everywhere: Make 3D and Animate for a picture, Texture for a mesh, Audio →
 * Process for a video with a soundtrack. Each shows only when its target can work.
 */
export function HandoffActions({
  file,
  kind,
  buttonClassName,
  iconClassName = "w-3.5 h-3.5",
}: {
  file: HandoffFile;
  /** "image", "video" or "3d"; guessed from the file name when left out. */
  kind?: string;
  buttonClassName: string;
  iconClassName?: string;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const targets = useHandoffTargets();
  const what = handoffKind(file, kind);
  const [soundtrack, setSoundtrack] = useState<{ path: string; has: boolean } | null>(null);
  const [extracting, setExtracting] = useState(false);

  useEffect(() => {
    if (what !== "video") return;
    let alive = true;
    void hasSoundtrack(file.path).then((has) => alive && setSoundtrack({ path: file.path, has }));
    return () => {
      alive = false;
    };
  }, [what, file.path]);

  if (what === "image") {
    return (
      <>
        {targets.make3d && (
          <button
            type="button"
            onClick={() => sendImageTo("3d", file)}
            className={buttonClassName}
            title={t("Make a 3D model from this picture (3D → Generate)")}
          >
            <Box className={iconClassName} />
            <span>{t("Make 3D")}</span>
          </button>
        )}
        {targets.animate && (
          <button
            type="button"
            onClick={() => sendImageTo("video", file)}
            className={buttonClassName}
            title={t("Make a video that starts from this picture (Video → Generate)")}
          >
            <Film className={iconClassName} />
            <span>{t("Animate")}</span>
          </button>
        )}
      </>
    );
  }
  if (what === "mesh") {
    return (
      <button
        type="button"
        onClick={() => textureMesh(file)}
        className={buttonClassName}
        title={t("Paint textures on this 3D model (3D → Process)")}
      >
        <Paintbrush className={iconClassName} />
        <span>{t("Texture")}</span>
      </button>
    );
  }
  if (what === "video" && soundtrack?.path === file.path && soundtrack.has) {
    return (
      <button
        type="button"
        disabled={extracting}
        onClick={async () => {
          setExtracting(true);
          try {
            await soundtrackToAudio(file);
          } catch (err) {
            pushToast(
              "error",
              t("Could not extract the soundtrack: {reason}", {
                reason: err instanceof Error ? err.message : String(err),
              }),
            );
          } finally {
            setExtracting(false);
          }
        }}
        className={buttonClassName}
        title={t("Extract this video's soundtrack and open it in Audio → Process")}
      >
        {extracting ? (
          <Loader2 className={`${iconClassName} animate-spin`} />
        ) : (
          <AudioLines className={iconClassName} />
        )}
        <span>{t("Audio → Process")}</span>
      </button>
    );
  }
  return null;
}
