import { useState } from "react";
import { mediaUrl } from "@/api/client";
import type { GalleryItem } from "@/api/types";
import { AudioPreview } from "@/components/media/AudioPreview";
import { MediaImage, MediaMissing } from "@/components/media/MediaImage";
import { MidiPlayer } from "@/components/media/MidiPlayer";
import { Model3DPreview } from "@/components/media/Model3DPreview";

/** Where a result is shown: beside the grid, filling the page, or in the slideshow. */
type Place = "drawer" | "stage" | "slideshow";

const PICTURE: Record<Place, string> = {
  drawer: "w-full max-h-64 object-contain rounded-lg bg-[var(--rf-bg-input)]",
  stage: "w-full h-full object-contain",
  slideshow: "max-h-full max-w-full object-contain",
};
const MISSING: Record<Place, string> = {
  drawer: "w-full min-h-48 rounded-lg bg-[var(--rf-bg-input)]",
  stage: "w-full h-full",
  slideshow: "rounded-xl bg-[var(--rf-bg-panel)] px-10 py-8",
};
const PLAYER: Record<Place, { audio: string; midi: string; model: string }> = {
  drawer: { audio: "", midi: "", model: "" },
  stage: { audio: "w-full max-w-4xl p-6", midi: "w-full max-w-xl p-6", model: "w-full h-full" },
  slideshow: { audio: "w-full max-w-2xl", midi: "w-full max-w-md", model: "w-full max-w-2xl" },
};

/** One result, played or shown by its kind; a file that cannot be loaded says so. */
export function ItemView({ item, place, alt }: { item: GalleryItem; place: Place; alt: string }) {
  const [broken, setBroken] = useState("");
  const player = PLAYER[place];
  if (item.kind === "video") {
    if (broken === item.path) return <MediaMissing kind="video" className={MISSING[place]} />;
    return (
      <video
        key={item.path}
        src={mediaUrl(item.image_url)}
        poster={place === "drawer" && item.thumbnail_url ? mediaUrl(item.thumbnail_url) : undefined}
        controls={place !== "slideshow"}
        autoPlay={place !== "drawer"}
        muted={place === "slideshow"}
        loop
        playsInline
        aria-label={alt}
        onError={() => setBroken(item.path)}
        className={PICTURE[place]}
      />
    );
  }
  if (item.kind === "audio")
    return (
      <div className={player.audio}>
        <AudioPreview
          key={item.path}
          url={item.image_url}
          filename={item.filename}
          bare={place !== "slideshow"}
          autoPlay={place === "slideshow"}
        />
      </div>
    );
  if (item.kind === "midi")
    return (
      <div className={player.midi}>
        <MidiPlayer url={item.image_url} filename={item.filename} />
      </div>
    );
  if (item.kind === "3d")
    return (
      <div className={player.model}>
        <Model3DPreview
          key={item.path}
          path={item.path}
          url={item.image_url}
          filename={item.filename}
          fill={place === "stage"}
        />
      </div>
    );
  return (
    <MediaImage
      src={mediaUrl(item.image_url)}
      alt={alt}
      className={PICTURE[place]}
      missingClassName={MISSING[place]}
    />
  );
}
