type Vec = [number, number, number];

const dot = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec, b: Vec): Vec => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const unit = (a: Vec): Vec => {
  const length = Math.hypot(...a);
  return [a[0] / length, a[1] / length, a[2] / length];
};

/** How far a camera has to stand from the middle of a box of this size, looking at it
 * from ``direction`` (y up), so that all eight corners are in view. ``halfAngle`` is the
 * tangent of half the view angle; ``margin`` leaves some room around. The longest side
 * alone is not enough: a cube's near corners reached out of the picture. */
export function fitDistance(size: Vec, direction: Vec, halfAngle: number, margin = 1.12): number {
  const toCamera = unit(direction);
  const right = unit(cross([0, 1, 0], toCamera));
  const up = cross(toCamera, right);
  let distance = 0;
  for (const x of [-0.5, 0.5])
    for (const y of [-0.5, 0.5])
      for (const z of [-0.5, 0.5]) {
        const corner: Vec = [x * size[0], y * size[1], z * size[2]];
        const reach = Math.max(Math.abs(dot(corner, right)), Math.abs(dot(corner, up)));
        // A corner towards the camera looks larger: it needs that much more distance.
        distance = Math.max(distance, dot(corner, toCamera) + (reach * margin) / halfAngle);
      }
  return distance;
}
