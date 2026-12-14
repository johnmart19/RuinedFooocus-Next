import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import type { GalleryItem } from "@/api/types";

/** Where the Gallery was left: kept while the window is open, so leaving for
 * another page and coming back shows the same search, page, scroll and selection. */
export interface GalleryView {
  query: string;
  folder: string;
  kind: string;
  sort: string;
  page: number;
  scrollTop: number;
  selected: GalleryItem | null;
}

interface GalleryStore extends GalleryView {
  setView: (patch: Partial<GalleryView>) => void;
}

export const useGalleryStore = create<GalleryStore>()(
  persist(
    (set) => ({
      query: "",
      folder: "",
      kind: "",
      sort: "newest",
      page: 1,
      scrollTop: 0,
      selected: null,
      setView: (patch) => set(patch),
    }),
    {
      name: "rf_gallery",
      version: 1,
      // Session only, like drafts: prompts are not kept after the window closes.
      storage: createJSONStorage(() => sessionStorage),
      partialize: ({ setView: _setView, ...view }) => view,
    },
  ),
);
