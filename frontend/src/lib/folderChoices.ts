/** One folder in use, from /api/v1/settings/paths. */
export interface FolderLine {
  /** The setting it is saved in: path_loras for every media, path_loras_video for one. */
  key: string;
  media: string | null;
  /** As it is saved. */
  value: string;
  /** The folder on the server's disk. */
  path: string;
  /** default: RF's own folder; own: chosen; inside: a media folder in one chosen for every
   * media; old: the flat folder of earlier versions. */
  origin: "default" | "own" | "inside" | "old";
  exists: boolean;
}

export interface FolderGroup {
  key: string;
  by_media: boolean;
  /** The setting for every media takes more than one folder. */
  several: boolean;
  values: string[];
  changed: boolean;
  lines: FolderLine[];
}

/** A changed setting; null brings the default back. */
export type FolderChange = { key: string; value: string | string[] | null };

export type FolderAction =
  | { type: "change" | "add"; folder: string }
  | { type: "remove" }
  | { type: "up" }
  | { type: "reset" };

/** The folders of the line's setting that can be changed one by one. */
export function savedValues(group: FolderGroup, line: FolderLine): string[] {
  if (!line.media) return group.values;
  return group.lines
    .filter((item) => item.key === line.key && item.origin !== "inside")
    .map((item) => item.value);
}

/** What to save for an action on a line; null when nothing changes. */
export function folderChange(
  group: FolderGroup,
  line: FolderLine,
  action: FolderAction,
): FolderChange | null {
  const values = savedValues(group, line);
  const index = values.indexOf(line.value);
  const list = Boolean(line.media) || group.several;
  if (action.type === "reset") return { key: line.key, value: null };
  if (action.type === "add" || action.type === "change") {
    if (!action.folder || action.folder === line.path || values.includes(action.folder))
      return null;
    if (!list) return { key: line.key, value: action.folder };
    // The media folder inside a shared folder stays in use: the choice goes ahead of it.
    if (action.type === "add" || index < 0)
      return { key: line.key, value: [...values, action.folder] };
    return { key: line.key, value: values.map((v, i) => (i === index ? action.folder : v)) };
  }
  if (action.type === "remove") {
    const left = values.filter((_, i) => i !== index);
    return { key: line.key, value: left.length ? left : null };
  }
  if (index < 1) return null;
  const next = [...values];
  [next[index - 1], next[index]] = [next[index], next[index - 1]];
  return { key: line.key, value: next };
}

/** The buttons a line has. */
export function lineButtons(group: FolderGroup, line: FolderLine) {
  const values = savedValues(group, line);
  const index = values.indexOf(line.value);
  const siblings = group.lines.filter((item) => item.key === line.key && item.media === line.media);
  const last = siblings[siblings.length - 1] === line;
  const editable = line.origin !== "old";
  return {
    change: editable,
    add: editable && last && Boolean(line.media),
    up: editable && line.origin !== "inside" && values.length > 1 && index > 0,
    remove: line.origin !== "inside" && editable && values.length > 1,
    // RF's own folder again, for a single choice: with several, x removes one.
    reset: line.origin === "own" && values.length === 1,
  };
}
