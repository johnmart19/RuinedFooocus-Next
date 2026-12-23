/** What the Editor keeps over a reload: the open picture, the chosen action, its text and
 * its painted area. In sessionStorage, as the other workspaces' drafts: prompt text ends
 * with the window. */
const KEY = "rf_editor";

export interface EditorDraft {
  sessionId?: string;
  /** The simple start's task; null: all tools are shown. */
  task?: string | null;
  action?: string;
  actionCategory?: string;
  prompt?: string;
  negativePrompt?: string;
  checkpoint?: string;
  strength?: number;
  /** null: RF decides (a small change for "slightly", else the full one). */
  editStrength?: number | null;
  keepRest?: boolean;
  inpaintDenoise?: number;
  inpaintMaskGrow?: number;
  outpaint?: { top: number; bottom: number; left: number; right: number; feather: number };
  mask?: string | null;
}

export const readEditorDraft = (): EditorDraft => {
  try {
    const saved: unknown = JSON.parse(sessionStorage.getItem(KEY) || "{}");
    return saved && typeof saved === "object" && !Array.isArray(saved) ? saved : {};
  } catch {
    return {};
  }
};

export const saveEditorDraft = (draft: EditorDraft): void => {
  for (const kept of [draft, { ...draft, mask: null }]) {
    try {
      sessionStorage.setItem(KEY, JSON.stringify(kept));
      return;
    } catch {
      // Full: a large painted area is the part to leave out.
    }
  }
};
