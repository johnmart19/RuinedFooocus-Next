/** Mask pixels from a result: a cutout selects by its transparency, any other picture
 * (a segment, a matte, a face mask) by its brightness. Half or more counts. Changes ``rgba`` in place. */
export const maskPixels = (rgba: Uint8ClampedArray): Uint8ClampedArray => {
  let cutout = false;
  for (let i = 3; i < rgba.length; i += 4) {
    if (rgba[i] < 250) {
      cutout = true;
      break;
    }
  }
  for (let i = 0; i < rgba.length; i += 4) {
    const light = 0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2];
    rgba[i + 3] = (cutout ? rgba[i + 3] : light) >= 128 ? 255 : 0;
    rgba[i] = rgba[i + 1] = rgba[i + 2] = 255;
  }
  return rgba;
};

/** A picture as a mask PNG (white, selected where it is opaque), as the brush makes them. */
export const maskFromImage = async (url: string): Promise<string> => {
  const image = new Image();
  image.crossOrigin = "anonymous";
  image.src = url;
  await image.decode();
  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const pen = canvas.getContext("2d");
  if (!pen) throw new Error("No canvas");
  pen.drawImage(image, 0, 0);
  const pixels = pen.getImageData(0, 0, canvas.width, canvas.height);
  maskPixels(pixels.data);
  pen.putImageData(pixels, 0, 0);
  return canvas.toDataURL("image/png");
};
