import { RfSelect } from "@/components/RfSelect";
import { Field } from "@/components/ui/Field";
import { useI18n } from "@/i18n/useI18n";
import { fileTitle } from "@/lib/chatModelNames";
import { formatSize } from "@/lib/formatSize";

export type ImageDetail = "standard" | "high";

export interface VisionReviewerOption {
  value: string;
  label: string;
  kind: string;
  /** A captioner: whether its model is here, and what its first-use download takes. */
  installed?: boolean;
  bytes?: number | null;
  vram_bytes?: number | null;
}

/** How attached pictures reach the chat model. */
export function PictureSettings({
  visionOn,
  seesPictures,
  textOnlyModel,
  reviewers,
  reviewer,
  onReviewer,
  detail,
  onDetail,
}: {
  visionOn: boolean;
  /** The chosen chat model reads pictures itself. */
  seesPictures: boolean;
  textOnlyModel: boolean;
  reviewers: VisionReviewerOption[];
  reviewer: string;
  onReviewer: (value: string) => void;
  detail: ImageDetail;
  onDetail: (value: ImageDetail) => void;
}) {
  const { t } = useI18n();
  return (
    <>
      <Field
        label={t("Vision fallback")}
        hint={
          !visionOn
            ? t("Vision is off: attached pictures are not read, only passed to tools.")
            : seesPictures
              ? t("Not needed now: this chat model reads pictures itself.")
              : textOnlyModel
                ? t("This chat model cannot see. The model chosen here describes pictures to it.")
                : t("Describes pictures to a chat model that cannot see them itself.")
        }
      >
        <RfSelect
          size="sm"
          ariaLabel={t("Vision fallback")}
          value={reviewer}
          onChange={onReviewer}
          disabled={!visionOn}
          searchable={false}
          options={[
            {
              value: "auto",
              label: t("Auto"),
              detail: t("An installed vision model, else Florence-2"),
            },
            ...reviewers
              .filter((r) => r.value !== "auto")
              .map((r) =>
                r.kind === "vlm"
                  ? { value: r.value, label: fileTitle(r.value), detail: t("Vision model") }
                  : {
                      value: r.value,
                      label: r.label,
                      // Not downloaded yet: what its first use downloads.
                      detail:
                        r.installed !== false
                          ? undefined
                          : r.bytes == null
                            ? t("Download")
                            : t("Download ({size})", { size: formatSize(r.bytes) }),
                    },
              ),
          ]}
          className="w-full"
        />
      </Field>
      <Field label={t("Image detail")}>
        <RfSelect
          size="sm"
          ariaLabel={t("Image detail")}
          value={detail}
          onChange={(val) => onDetail(val as ImageDetail)}
          searchable={false}
          options={[
            { value: "standard", label: t("Standard (1024 px)") },
            { value: "high", label: t("High detail (2048 px)") },
          ]}
          className="w-full"
        />
      </Field>
    </>
  );
}
