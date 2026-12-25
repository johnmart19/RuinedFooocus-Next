import { useEffect, useEffectEvent, useState } from "react";
import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

export interface PictureReaderState {
  /** The chat model's own picture reader: here, to be had, not made, or not known (offline). */
  state: "installed" | "available" | "none" | "unknown";
  reader: { filename: string; bytes: number | null } | null;
  /** An installed vision model that can describe pictures to the chat model. */
  helper: string | null;
}

const KEY = "rf.chat.pictureHelper";

/** The chat models whose pictures another model describes, by the user's choice. */
const helped = (): string[] => {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(KEY) || "[]");
    return Array.isArray(saved) ? saved.filter((name) => typeof name === "string") : [];
  } catch {
    return [];
  }
};

/** What a chat model can see with, asked when it matters (``wanted``), and its download. */
export function usePictureReader(model: string, wanted: boolean, onReady: () => void) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [known, setKnown] = useState<{ model: string; is: PictureReaderState; round: number }>();
  const [round, setRound] = useState(0);
  const [helpers, setHelpers] = useState(helped);
  const is = known?.model === model ? known.is : null;
  const file = is?.reader?.filename;
  const download = useAppStore((s) =>
    file
      ? Object.values(s.downloads)
          .filter((item) => item.filename === file)
          .at(-1)
      : undefined,
  );
  const status = download?.status;

  useEffect(() => {
    if (!model || !wanted) return;
    let current = true;
    apiFetch<PictureReaderState>(`/api/v1/chat/reader?model=${encodeURIComponent(model)}`)
      .then((reply) => {
        if (current) setKnown({ model, is: reply, round });
      })
      .catch(() => {}); // Without an answer nothing is asked.
    return () => {
      current = false;
    };
  }, [model, wanted, round]);

  const arrived = useEffectEvent(() => {
    if (is?.state !== "available") return;
    setRound((n) => n + 1);
    onReady();
    pushToast("success", t("{name} is ready.", { name: file ?? "" }));
  });
  useEffect(() => {
    // oxlint-disable-next-line react/set-state-in-effect -- a finished download changes what the model can do
    if (status === "completed") arrived();
  }, [status]);

  const install = async () => {
    try {
      await apiFetch("/api/v1/chat/reader/download", {
        method: "POST",
        body: JSON.stringify({ model }),
      });
    } catch (error) {
      pushToast("error", error instanceof Error ? error.message : t("Failed"));
    }
  };
  const useHelper = () => {
    const next = [...new Set([...helpers, model])];
    localStorage.setItem(KEY, JSON.stringify(next));
    setHelpers(next);
  };
  return {
    is,
    /** Percent of the running download, else null. */
    percent:
      status === "downloading"
        ? Math.round((download?.progress ?? 0) * 100)
        : (known?.round ?? round) < round // It is here; the new state is on its way.
          ? 100
          : null,
    helperChosen: helpers.includes(model),
    install,
    useHelper,
  };
}
