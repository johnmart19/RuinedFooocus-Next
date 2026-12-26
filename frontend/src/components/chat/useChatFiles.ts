import { useRef, useState, type ClipboardEvent, type DragEvent } from "react";
import { apiFetch, uploadMedia } from "@/api/client";
import type { GalleryItem } from "@/api/types";
import { useI18n } from "@/i18n/useI18n";
import { ask } from "@/lib/ask";
import { chatFileKind, documentLimit, MAX_DOCUMENTS } from "@/lib/chatFiles";
import { carriesFiles } from "@/lib/fileDrop";
import { formatSize } from "@/lib/formatSize";
import { useAppStore } from "@/stores/useAppStore";

export interface AttachedDocument {
  path: string;
  /** The file's own name, shown and cited: uploads are stored under a random one. */
  name: string;
}

/** The pictures and documents that go with the next message, and the ways to add them. */
export function useChatFiles() {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [pictures, setPictures] = useState<string[]>([]);
  const [pictureNames, setPictureNames] = useState<Record<string, string>>({});
  const [documents, setDocuments] = useState<AttachedDocument[]>([]);
  // The files being uploaded or opened: Send waits, or the message would go without them.
  const [waiting, setWaiting] = useState<File[]>([]);
  const waitingCount = useRef(0);

  /** Upload a file for the message; a refused one (empty, too large) says why. */
  const upload = async (
    file: File,
    readable?: (path: string, name: string) => Promise<string | null>,
  ) => {
    waitingCount.current += 1;
    setWaiting((current) => [...current, file]);
    try {
      const { path } = await uploadMedia(file);
      return readable ? await readable(path, file.name) : path;
    } catch (err) {
      pushToast("error", err instanceof Error ? t(err.message) : t("Failed"));
      return null;
    } finally {
      waitingCount.current -= 1;
      setWaiting((current) => current.filter((item) => item !== file));
    }
  };

  /** The path to read a document from: a protected PDF asks for its password first. */
  const readablePath = async (path: string, name: string) => {
    if (!/\.pdf$/i.test(name)) return path;
    let password: string | null = null;
    for (let wrong = false; ; wrong = true) {
      try {
        const found = await apiFetch<{ locked: boolean; path?: string }>(
          "/api/v1/chat/documents/unlock",
          { method: "POST", body: JSON.stringify({ path, password }) },
        );
        if (!found.locked) return found.path ?? path;
      } catch {
        return path; // Damaged or too large: the reply says why.
      }
      password = await ask({
        title: t("This PDF is protected"),
        text: wrong ? t("That password is not right. Try again.") : name,
        field: { label: t("Password"), value: "", secret: true },
        actions: [{ value: "open", label: t("Open"), tone: "primary" }],
      });
      if (password === null) return null;
    }
  };

  const addPicture = (path: string) =>
    setPictures((current) => (current.includes(path) ? current : [...current, path]));

  /** Files chosen, dropped or pasted, one after the other: two protected PDFs ask in turn. */
  const add = async (files: File[]) => {
    let room = MAX_DOCUMENTS - documents.length;
    for (const file of files) {
      const kind = chatFileKind(file);
      if (!kind) {
        pushToast(
          "error",
          t("Chat cannot read {name}: attach a picture, PDF, Word (.docx) or text file.", {
            name: file.name,
          }),
        );
      } else if (kind === "picture") {
        const path = await upload(file);
        if (!path) continue;
        setPictureNames((current) => ({ ...current, [path]: file.name }));
        addPicture(path);
      } else if (room <= 0) {
        pushToast(
          "warning",
          t("Chat reads up to {count} documents at a time. Remove one to add another.", {
            count: MAX_DOCUMENTS,
          }),
        );
        return;
      } else if (file.size > documentLimit(file.name)) {
        pushToast(
          "error",
          t("{name} is too large: at most {size}.", {
            name: file.name,
            size: formatSize(documentLimit(file.name)),
          }),
        );
      } else {
        const path = await upload(file, readablePath);
        if (!path) continue;
        room -= 1;
        setDocuments((current) => [...current, { path, name: file.name }]);
      }
    }
  };

  const addLatestPicture = async () => {
    try {
      const res = await apiFetch<{ items: GalleryItem[] }>(
        "/api/v1/gallery?page_size=1&kind=image",
      );
      const first = res.items?.[0];
      if (!first?.path) {
        pushToast("warning", t("No generated images in Gallery yet."));
        return;
      }
      addPicture(first.path);
    } catch (err) {
      pushToast(
        "error",
        err instanceof Error ? err.message : t("Could not load latest Gallery image."),
      );
    }
  };

  // Entering a child leaves its parent: count both.
  const [dragging, setDragging] = useState(false);
  const depth = useRef(0);
  /** For the whole conversation. Handled here, a picture does not open in the Editor, as one
   * dropped anywhere else does. */
  const dropHandlers = {
    onDragEnter: (event: DragEvent) => {
      if (!carriesFiles(event.dataTransfer?.types)) return;
      event.preventDefault();
      depth.current += 1;
      setDragging(true);
    },
    onDragOver: (event: DragEvent) => {
      if (!carriesFiles(event.dataTransfer?.types)) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = "copy";
    },
    onDragLeave: () => {
      depth.current = Math.max(0, depth.current - 1);
      if (depth.current === 0) setDragging(false);
    },
    onDrop: (event: DragEvent) => {
      if (!carriesFiles(event.dataTransfer?.types)) return;
      event.preventDefault();
      event.stopPropagation();
      depth.current = 0;
      setDragging(false);
      void add(Array.from(event.dataTransfer.files));
    },
  };
  const onPaste = (event: ClipboardEvent) => {
    // Word and Excel put a picture of copied text beside the text: the text is meant.
    if (event.clipboardData.types.includes("text/plain")) return;
    const files = Array.from(event.clipboardData.files);
    if (!files.length) return;
    event.preventDefault();
    void add(files);
  };

  return {
    pictures,
    pictureNames,
    documents,
    /** Names of the files still on their way, or "". */
    attaching: waiting.map((file) => file.name).join(", "),
    /** The same, also from a function that began before the last render. */
    isAttaching: () => waitingCount.current > 0,
    add,
    addPicture,
    addLatestPicture,
    removePicture: (path: string) =>
      setPictures((current) => current.filter((item) => item !== path)),
    removeDocument: (path: string) =>
      setDocuments((current) => current.filter((item) => item.path !== path)),
    /** The pictures went with a message; documents stay for the next questions. */
    clearPictures: () => setPictures([]),
    clear: () => {
      setPictures([]);
      setDocuments([]);
    },
    dragging,
    dropHandlers,
    onPaste,
  };
}
