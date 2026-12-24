/**
 * three.js viewer for 3D results. Loaded on demand (dynamic import) so the main
 * bundle does not carry three.js; Spark (Gaussian splats) loads only for splats.
 */
import {
  ACESFilmicToneMapping,
  Box3,
  DirectionalLight,
  DoubleSide,
  HemisphereLight,
  type Material,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  Object3D,
  PerspectiveCamera,
  Points,
  PointsMaterial,
  SRGBColorSpace,
  Scene,
  Texture,
  Vector3,
  WebGLRenderer,
} from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { DRACOLoader } from "three/addons/loaders/DRACOLoader.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { ThreeMFLoader } from "three/addons/loaders/3MFLoader.js";
import { fitDistance } from "@/lib/fitView";

/** Splat formats Spark reads; a PLY is a splat when it carries Gaussian properties. */
const SPLAT_FORMATS = new Set(["spz", "splat", "ksplat", "sog"]);

export type MeshFormat = "glb" | "obj" | "stl" | "ply";

/** A loaded mesh written as another format with three.js's exporters. */
async function exportMesh(root: Object3D, format: MeshFormat): Promise<Uint8Array> {
  const text = (value: string) => new TextEncoder().encode(value);
  if (format === "glb") {
    const { GLTFExporter } = await import("three/addons/exporters/GLTFExporter.js");
    const result = await new GLTFExporter().parseAsync(root, { binary: true });
    return new Uint8Array(result as ArrayBuffer);
  }
  if (format === "obj") {
    const { OBJExporter } = await import("three/addons/exporters/OBJExporter.js");
    return text(new OBJExporter().parse(root));
  }
  if (format === "stl") {
    const { STLExporter } = await import("three/addons/exporters/STLExporter.js");
    const view = new STLExporter().parse(root, { binary: true }) as DataView;
    return new Uint8Array(view.buffer, view.byteOffset, view.byteLength);
  }
  const { PLYExporter } = await import("three/addons/exporters/PLYExporter.js");
  return new Promise((resolve) =>
    new PLYExporter().parse(
      root,
      (result) =>
        resolve(typeof result === "string" ? text(result) : new Uint8Array(result as ArrayBuffer)),
      { binary: true },
    ),
  );
}

export interface Viewer {
  /** What the model is made of, e.g. 12 triangles or 262,144 splats. */
  count: { value: number; unit: "triangles" | "points" | "splats" };
  reset(): void;
  dispose(): void;
  /** Meshes only: the model in another format (splats have no mesh to export). */
  exportAs?: (format: MeshFormat) => Promise<Uint8Array>;
  /** A still picture of the model from the starting view, as a WebP data URL. */
  snapshot(): string;
  /** The GPU ran out of memory uploading the model or its textures (it then draws
   * plain grey): ComfyUI may still hold the VRAM from a generation. */
  memoryFull: boolean;
  /** Painted: textures exactly as painted, unlit (as ComfyUI renders them); lit:
   * the file's own materials under the viewer's lights. */
  setShading(mode: Shading): void;
}

/**
 * Image-to-3D textures already carry the picture's shading; lighting them again
 * doubles it and turns small bumps (a face) into dark blotches. Painted shows them
 * as made; untextured parts keep their lighting, or they would be flat silhouettes.
 */
export type Shading = "painted" | "lit";

/** A texture of one tone (an optimized model without paint carries plain gray). */
function isPlain(texture: Texture | null): boolean {
  const image = texture?.image as CanvasImageSource | undefined;
  if (!image) return false;
  try {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 24;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    if (!context) return false;
    context.drawImage(image, 0, 0, 24, 24);
    const { data } = context.getImageData(0, 0, 24, 24);
    for (const channel of [0, 1, 2]) {
      const tones: number[] = [];
      for (let i = channel; i < data.length; i += 4) {
        if (data[i - channel + 3] > 128) tones.push(data[i]);
      }
      if (Math.max(...tones) - Math.min(...tones) > 14) return false;
    }
    return true;
  } catch {
    return false; // A compressed texture can't be drawn: shown as made.
  }
}

function paintedMaterial(material: Material): Material {
  const source = material as MeshStandardMaterial;
  if (!source.map && !source.vertexColors) return material;
  // Without its lighting a plain model would be a flat silhouette.
  if (!source.vertexColors && isPlain(source.map)) return material;
  return new MeshBasicMaterial({
    map: source.map ?? null,
    color: source.color?.clone(),
    vertexColors: source.vertexColors,
    transparent: source.transparent,
    opacity: source.opacity,
    alphaTest: source.alphaTest,
    side: source.side,
    toneMapped: false,
  });
}

function isGaussianPly(bytes: ArrayBuffer): boolean {
  const head = new TextDecoder().decode(bytes.slice(0, 4096));
  const end = head.indexOf("end_header");
  return end > 0 && /property \w+ (f_dc_0|scale_0|rot_0)\b/.test(head.slice(0, end));
}

function meshFromGeometry(geometry: ReturnType<PLYLoader["parse"]>, pointCloud: boolean): Object3D {
  const hasColors = Boolean(geometry.getAttribute("color"));
  const color = hasColors ? 0xffffff : 0xd08a50;
  if (pointCloud) {
    return new Points(
      geometry,
      new PointsMaterial({ size: 0.01, sizeAttenuation: true, vertexColors: hasColors, color }),
    );
  }
  if (!geometry.getAttribute("normal")) geometry.computeVertexNormals();
  return new Mesh(
    geometry,
    new MeshStandardMaterial({
      color,
      vertexColors: hasColors,
      roughness: 0.6,
      metalness: 0.05,
      side: DoubleSide,
    }),
  );
}

let draco: DRACOLoader | null = null;

/** A glTF loader that also opens compressed files (meshopt, Draco), as Tripo, Meshy
 * and glTF-Transform write them. Draco's decoder is in public/draco. */
function gltfLoader(): GLTFLoader {
  if (!draco) {
    draco = new DRACOLoader();
    draco.setDecoderPath(`${import.meta.env.BASE_URL}draco/`);
    draco.setDecoderConfig({ type: "wasm" });
  }
  return new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).setDRACOLoader(draco);
}

async function loadMesh(bytes: ArrayBuffer, ext: string, url: string): Promise<Object3D> {
  if (ext === "glb" || ext === "gltf") {
    const base = url.slice(0, url.lastIndexOf("/") + 1);
    return (await gltfLoader().parseAsync(bytes, base)).scene;
  }
  if (ext === "obj") return new OBJLoader().parse(new TextDecoder().decode(bytes));
  // 3MF (3D printing): Z-up like the printer's bed; three.js shows it Y-up.
  if (ext === "3mf") {
    const group = new ThreeMFLoader().parse(bytes);
    group.rotation.x = -Math.PI / 2;
    return group;
  }
  if (ext === "ply") {
    const geometry = new PLYLoader().parse(bytes);
    return meshFromGeometry(geometry, !geometry.index);
  }
  return meshFromGeometry(new STLLoader().parse(bytes), false);
}

function describe(root: Object3D): Viewer["count"] {
  let triangles = 0;
  let points = 0;
  root.traverse((node) => {
    const mesh = node as Mesh;
    if (!mesh.geometry?.attributes?.position) return;
    const vertices = mesh.geometry.attributes.position.count;
    if ((node as Points).isPoints) points += vertices;
    else if (mesh.isMesh) triangles += (mesh.geometry.index?.count ?? vertices) / 3;
  });
  return triangles > 0
    ? { value: Math.round(triangles), unit: "triangles" }
    : { value: points, unit: "points" };
}

function disposeTree(root: Object3D) {
  root.traverse((node) => {
    const mesh = node as Mesh;
    if (!mesh.geometry || !mesh.material) return;
    mesh.geometry.dispose();
    for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
      for (const value of Object.values(material)) {
        if (value instanceof Texture) value.dispose();
      }
      material.dispose();
    }
  });
}

/** Render ``url`` into ``canvas`` with orbit controls; resolves once the model shows. */
export async function mountViewer(
  canvas: HTMLCanvasElement,
  url: string,
  ext: string,
  isCancelled: () => boolean,
  shading: Shading = "painted",
): Promise<Viewer | null> {
  let bytes: ArrayBuffer;
  try {
    const response = await fetch(url);
    if (!response.ok) return null;
    bytes = await response.arrayBuffer();
  } catch {
    return null;
  }
  if (isCancelled()) return null;
  const splat = SPLAT_FORMATS.has(ext) || (ext === "ply" && isGaussianPly(bytes));

  // Spark recommends no antialiasing for splats.
  const renderer = new WebGLRenderer({ canvas, antialias: !splat, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.toneMapping = splat ? renderer.toneMapping : ACESFilmicToneMapping;

  const scene = new Scene();
  scene.add(new HemisphereLight(0xffffff, 0x404050, 2));
  const sun = new DirectionalLight(0xffffff, 2);
  sun.position.set(3, 5, 4);
  scene.add(sun);

  const fieldOfView = 45;
  const halfAngle = Math.tan((Math.PI * fieldOfView) / 360);
  const camera = new PerspectiveCamera(fieldOfView, 1, 0.01, 100);
  camera.position.set(1.8, 1.2, 2.4);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;

  const resize = () => {
    const width = canvas.clientWidth || 1;
    const height = canvas.clientHeight || 1;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    // Frame against the shorter side, preserving the user's orbit and zoom
    // when the inspector leaves a tall, narrow canvas.
    camera.fov = (360 / Math.PI) * Math.atan(halfAngle / Math.min(1, camera.aspect));
    camera.updateProjectionMatrix();
  };
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  resize();

  const cleanups: Array<() => void> = [];
  const dispose = () => {
    observer.disconnect();
    renderer.setAnimationLoop(null);
    controls.dispose();
    for (const cleanup of cleanups) cleanup();
    renderer.dispose();
    // Give the WebGL context back now: browsers keep about 16, and the Gallery opens
    // a new viewer (and renders card pictures) for every model looked at.
    renderer.forceContextLoss();
  };

  let box: Box3;
  let count: Viewer["count"];
  let mesh: Object3D | null = null;
  try {
    if (splat) {
      const { SparkRenderer, SplatMesh } = await import("@sparkjsdev/spark");
      const spark = new SparkRenderer({ renderer });
      scene.add(spark);
      const splats = new SplatMesh({ fileBytes: bytes });
      await splats.initialized;
      // Splat files store y down; turn them upright like Spark's examples.
      splats.quaternion.set(1, 0, 0, 0);
      scene.add(splats);
      splats.updateMatrixWorld(true);
      box = splats.getBoundingBox(true).applyMatrix4(splats.matrixWorld);
      count = { value: splats.packedSplats?.numSplats ?? 0, unit: "splats" };
      cleanups.push(() => {
        splats.dispose();
        spark.dispose();
      });
    } else {
      const root = await loadMesh(bytes, ext, url);
      mesh = root;
      scene.add(root);
      box = new Box3().setFromObject(root);
      count = describe(root);
      cleanups.push(() => disposeTree(root));
    }
  } catch {
    dispose();
    return null;
  }
  if (isCancelled()) {
    dispose();
    return null;
  }

  // Frame the model (three.js webgl_loader_gltf example).
  const emptyBox = box.isEmpty();
  const size = emptyBox ? new Vector3(1, 1, 1) : box.getSize(new Vector3());
  const center = emptyBox ? new Vector3() : box.getCenter(new Vector3());
  const rawMax = Math.max(size.x, size.y, size.z);
  if (!(Number.isFinite(rawMax) && rawMax > 0)) size.set(1, 1, 1);
  const from = new Vector3(0.6, 0.4, 0.8).normalize();
  const distance = fitDistance(size.toArray(), from.toArray(), halfAngle);
  const home = center.clone().add(from.multiplyScalar(distance));
  camera.near = distance / 100;
  camera.far = distance * 100;
  camera.updateProjectionMatrix();
  controls.minDistance = distance / 10;
  controls.maxDistance = distance * 10;
  const reset = () => {
    controls.target.copy(center);
    camera.position.copy(home);
    controls.update();
  };
  reset();

  // Each mesh's own materials, and their painted (unlit) copies, made once.
  const own = new Map<Mesh, Material | Material[]>();
  const painted = new Map<Mesh, Material | Material[]>();
  let current: Shading = shading;
  const setShading = (mode: Shading) => {
    current = mode;
    mesh?.traverse((child) => {
      const part = child as Mesh;
      if (!part.isMesh) return;
      if (!own.has(part)) own.set(part, part.material);
      const original = own.get(part)!;
      if (mode === "lit") {
        part.material = original;
        return;
      }
      if (!painted.has(part)) {
        painted.set(
          part,
          Array.isArray(original) ? original.map(paintedMaterial) : paintedMaterial(original),
        );
      }
      part.material = painted.get(part)!;
    });
  };
  setShading(shading);
  // First, before the model is freed: put its own materials back (freed with it).
  cleanups.unshift(() => {
    setShading("lit");
    for (const [part, copy] of painted) {
      const originals = [own.get(part)].flat();
      for (const material of [copy].flat()) {
        if (!originals.includes(material)) material.dispose();
      }
    }
  });

  // One frame now uploads the mesh and textures; a full GPU shows as OUT_OF_MEMORY.
  const gl = renderer.getContext();
  gl.getError();
  renderer.render(scene, camera);
  const memoryFull = gl.isContextLost() || gl.getError() === gl.OUT_OF_MEMORY;

  renderer.setAnimationLoop(() => {
    controls.update();
    renderer.render(scene, camera);
  });
  // Exports carry the file's own materials, whatever the view shows.
  const exportAs = mesh
    ? async (format: MeshFormat) => {
        const shown = current;
        setShading("lit");
        try {
          return await exportMesh(mesh as Object3D, format);
        } finally {
          setShading(shown);
        }
      }
    : undefined;
  // Render and read in one go: the drawing buffer is kept until the frame ends.
  const snapshot = () => {
    renderer.render(scene, camera);
    return canvas.toDataURL("image/webp", 0.85);
  };
  return { count, reset, dispose, exportAs, snapshot, memoryFull, setShading };
}
