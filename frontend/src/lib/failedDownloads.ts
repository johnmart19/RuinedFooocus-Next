/** A download that failed: the file and the server's words. */
export interface FailedDownload {
  name: string;
  error: string;
}

/** A failure message on the screen and the files it speaks for. */
export interface FailureNote {
  toast: string;
  files: FailedDownload[];
}

/** The error without what differs from file to file: its name, and how much room it needs. */
const reason = ({ name, error }: FailedDownload) =>
  (name ? error.replaceAll(name, "") : error).replace(/\d+(\.\d+)? GB/g, "GB");

/** The files a new failure is told with: those still on the screen that failed for the
 * same reason, then this one. */
export function failedTogether(notes: FailureNote[], failed: FailedDownload) {
  const note = notes.find(({ files }) => reason(files[0]) === reason(failed));
  const others = note?.files.filter((file) => file.name !== failed.name) ?? [];
  return { note, files: [...others, failed] };
}

/** One message for files that failed for the same reason: up to three names, and the
 * reason once, without the lines about a single file. */
export function failureWords(files: FailedDownload[]): FailedDownload {
  const [first] = files;
  if (files.length === 1) return first;
  const more = files.length - 3;
  const names = files.slice(0, 3).map((file) => file.name);
  const name = names.join(", ") + (more > 0 ? ` +${more}` : "");
  const [head, ...rest] = first.error.split("\n");
  const shared = rest.filter((line) => !first.name || !line.includes(first.name));
  const said = first.name ? head.replaceAll(first.name, () => name) : head;
  return { name, error: [said, ...shared].join("\n") };
}
