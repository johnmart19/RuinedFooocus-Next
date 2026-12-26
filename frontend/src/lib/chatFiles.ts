import { acceptsFile } from "./fileDrop.ts";

/** What Chat reads: the lists its file inputs, drops and pasted files go by. */
export const PICTURE_FILES = "image/*";
export const DOCUMENT_FILES = ".txt,.md,.pdf,.docx,.csv,.json";

/** The server's limits (features/chat/attachments.py), told before the message is sent. */
export const MAX_DOCUMENTS = 4;
const MAX_TEXT_BYTES = 256 * 1024;
const MAX_DOCUMENT_BYTES = 64 * 1024 ** 2;

export function chatFileKind(file: { name: string; type: string }): "picture" | "document" | null {
  if (acceptsFile(DOCUMENT_FILES, file)) return "document";
  return acceptsFile(PICTURE_FILES, file) ? "picture" : null;
}

/** The most bytes a document of this name may have. */
export const documentLimit = (name: string) =>
  /\.(pdf|docx)$/i.test(name) ? MAX_DOCUMENT_BYTES : MAX_TEXT_BYTES;
