// Capture the tile the browser actually received the click on. A Gallery
// refresh or metadata reply can replace Gradio's selected index afterwards.
if (!window.ruinedFooocusGallerySelection) {
  let caption = null;
  window.ruinedFooocusGallerySelection = {
    read: () => caption,
    clear: () => {
      caption = null;
    },
  };
  document.addEventListener(
    "click",
    (event) => {
      const tile = event.target?.closest?.("#output-browser button.thumbnail-item");
      if (!tile) return;
      const image = tile.querySelector("img");
      caption = image?.getAttribute("alt") || image?.getAttribute("title") || null;
    },
    true,
  );
}
