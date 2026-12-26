/**
 * three.js viewer for 3D results. Loaded on demand (dynamic import) so the main
 * bundle does not carry three.js; Spark (Gaussian splats) loads only for splats.
 */
import {
  ACESFilmicToneMapping,
  AmbientLight,
  type AnimationClip,
  AnimationMixer,
  Box3,
  Clock,
  DirectionalLight,
  DoubleSide,
  HemisphereLight,
  type Material,
  Mesh,
  MeshLambertMaterial,
  MeshStandardMaterial,
  Object3D,
  PCFSoftShadowMap,
  PMREMGenerator,
  PerspectiveCamera,
  PlaneGeometry,
  Points,
  PointsMaterial,
  SRGBColorSpace,
  Scene,
  ShadowMaterial,
  Texture,
  Vector3,
  WebGLRenderer,
} from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { DRACOLoader } from "three/addons/loaders/DRACOLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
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

export type LightPreset = "neutral" | "warm" | "cool" | "rim";

export interface StudioRenderOptions {
  width: number;
  height: number;
  background: "dark" | "light" | "transparent";
  shading?: Shading;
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
  /** High-resolution studio PNG render from the current camera angle. */
  renderPng(options: StudioRenderOptions): Promise<Uint8Array>;
  /** The GPU ran out of memory uploading the model or its textures (it then draws
   * plain grey): ComfyUI may still hold the VRAM from a generation. */
  memoryFull: boolean;
  /** The movements the file carries, by name. */
  animations: string[];
  /** Play one of them, or null for the still pose. */
  play(name: string | null): void;
  /** Painted: the texture's own colours under soft light; lit: PBR studio lighting + reflections + floor shadow;
   * clay: matte clay sculpt; wireframe: topology overlay. */
  setShading(mode: Shading): void;
  /** Switch the 3-point studio lighting mood (neutral, warm, cool, rim). */
  setLightPreset(preset: LightPreset): void;
}

/**
 * Image-to-3D textures already carry the picture's shading; lighting them fully again
 * doubles it and turns small bumps (a face) into dark blotches. Painted shows them in
 * their own colours, with just enough soft light to see the shape; lit uses 3-point studio lights + RoomEnvironment IBL + floor shadow;
 * clay strips colour to inspect the 3D surface geometry cleanly; wireframe shows topology.
 */
export type Shading = "painted" | "lit" | "clay" | "wireframe";

const LIGHT_PRESETS: Record<
  LightPreset,
  {
    hemiSky: number;
    hemiGround: number;
    hemiInt: number;
    keyColor: number;
    keyInt: number;
    fillColor: number;
    fillInt: number;
    rimColor: number;
    rimInt: number;
    exposure: number;
  }
> = {
  neutral: {
    hemiSky: 0xffffff,
    hemiGround: 0x2b303a,
    hemiInt: 0.65,
    keyColor: 0xfff8f0,
    keyInt: 2.2,
    fillColor: 0xdbe8ff,
    fillInt: 0.9,
    rimColor: 0xffffff,
    rimInt: 1.3,
    exposure: 1.05,
  },
  warm: {
    hemiSky: 0xfff5e6,
    hemiGround: 0x332820,
    hemiInt: 0.65,
    keyColor: 0xffe4bc,
    keyInt: 2.5,
    fillColor: 0xfff0d8,
    fillInt: 0.85,
    rimColor: 0xffcfa0,
    rimInt: 1.5,
    exposure: 1.08,
  },
  cool: {
    hemiSky: 0xeef6ff,
    hemiGround: 0x202836,
    hemiInt: 0.7,
    keyColor: 0xeef6ff,
    keyInt: 2.3,
    fillColor: 0xc2dcff,
    fillInt: 1.0,
    rimColor: 0xd6ebff,
    rimInt: 1.45,
    exposure: 1.05,
  },
  rim: {
    hemiSky: 0xd8e2f0,
    hemiGround: 0x14171f,
    hemiInt: 0.35,
    keyColor: 0xfff2e0,
    keyInt: 1.4,
    fillColor: 0x708cb8,
    fillInt: 0.45,
    rimColor: 0xffffff,
    rimInt: 2.8,
    exposure: 1.1,
  },
};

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
  return new MeshLambertMaterial({
    map: source.map ?? null,
    color: source.color?.clone(),
    emissive: source.emissive?.clone(),
    emissiveMap: source.emissiveMap ?? null,
    emissiveIntensity: Math.min(source.emissiveIntensity ?? 1, 1),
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

/** Every picture on the model sharp where it is seen at a flat angle. */
function sharpen(root: Object3D, anisotropy: number) {
  root.traverse((node) => {
    for (const material of [(node as Mesh).material ?? []].flat()) {
      for (const value of Object.values(material)) {
        if (value instanceof Texture) value.anisotropy = anisotropy;
      }
    }
  });
}

async function loadMesh(
  bytes: ArrayBuffer,
  ext: string,
  url: string,
  clips: AnimationClip[],
): Promise<Object3D> {
  if (ext === "glb" || ext === "gltf") {
    const base = url.slice(0, url.lastIndexOf("/") + 1);
    const file = await gltfLoader().parseAsync(bytes, base);
    clips.push(...file.animations);
    return file.scene;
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

/** Show a file's ``bytes`` in ``canvas`` with orbit controls; resolves once the model
 * shows. ``url``: where the file is, for the pictures a glTF keeps beside it. */
export async function mountViewer(
  canvas: HTMLCanvasElement,
  bytes: ArrayBuffer,
  url: string,
  ext: string,
  isCancelled: () => boolean,
  shading: Shading = "painted",
): Promise<Viewer | null> {
  const splat = SPLAT_FORMATS.has(ext) || (ext === "ply" && isGaussianPly(bytes));

  // Spark recommends no antialiasing for splats.
  let renderer: WebGLRenderer;
  try {
    renderer = new WebGLRenderer({
      canvas,
      antialias: !splat,
      alpha: true,
      preserveDrawingBuffer: true,
    });
  } catch {
    return null;
  }
  // Fine when it stands still (thin hair and straps flicker otherwise), coarse while it is
  // turned: beside a generation the graphics card has little time for the view.
  const fine = Math.min(Math.max(window.devicePixelRatio, splat ? 1 : 1.5), 2);
  const coarse = Math.min(window.devicePixelRatio, 1);
  let ratio = fine;
  renderer.setPixelRatio(ratio);
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.toneMapping = splat ? renderer.toneMapping : ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  if (!splat) {
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = PCFSoftShadowMap;
    // The model does not move: its shadow is drawn when the light or the view changes.
    renderer.shadowMap.autoUpdate = false;
  }

  const scene = new Scene();
  const cleanups: Array<() => void> = [];

  // Studio IBL reflections (RoomEnvironment) + 3-point studio lights. The reflections are
  // made when first needed: painted models show without them, and sooner.
  const addReflections = () => {
    if (splat || scene.environment) return;
    const pmrem = new PMREMGenerator(renderer);
    const room = new RoomEnvironment();
    const envTarget = pmrem.fromScene(room, 0.04);
    scene.environment = envTarget.texture;
    room.dispose();
    pmrem.dispose();
    cleanups.push(() => {
      scene.environment = null;
      envTarget.dispose();
    });
  };
  const hemi = new HemisphereLight(0xffffff, 0x2b303a, 0.65);
  scene.add(hemi);
  // Only for "painted": nearly the texture's own colours, a little darker where it turns away.
  const plain = new AmbientLight(0xffffff, 0);
  scene.add(plain);
  const keyLight = new DirectionalLight(0xfff8f0, 2.2);
  keyLight.position.set(2.4, 3.6, 2.8);
  keyLight.castShadow = !splat;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.bias = -0.0004;
  keyLight.shadow.normalBias = 0.02;
  scene.add(keyLight);
  scene.add(keyLight.target);
  const fillLight = new DirectionalLight(0xdbe8ff, 0.9);
  fillLight.position.set(-2.6, 2.0, 2.0);
  scene.add(fillLight);
  const rimLight = new DirectionalLight(0xffffff, 1.3);
  rimLight.position.set(0.0, 2.8, -3.0);
  scene.add(rimLight);

  const fieldOfView = 45;
  const halfAngle = Math.tan((Math.PI * fieldOfView) / 360);
  const camera = new PerspectiveCamera(fieldOfView, 1, 0.01, 100);
  camera.position.set(1.8, 1.2, 2.4);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.12;
  // One click of the wheel is a seventh closer, not a twentieth, and towards the mouse.
  controls.zoomSpeed = 3;
  controls.zoomToCursor = true;

  // Drawn again only when something changed: a large model drawn 60 times a second takes
  // the graphics card from a running generation.
  let changed = true;
  let lastMove = -Infinity;
  // The wheel moves the camera at once, outside the drawing loop: its own check of the
  // controls then finds nothing new, and the zoom was seen only with the next turn.
  controls.addEventListener("change", () => {
    changed = true;
    lastMove = performance.now();
  });
  const resize = () => {
    changed = true;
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
  const clips: AnimationClip[] = [];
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
      const root = await loadMesh(bytes, ext, url, clips);
      sharpen(root, Math.min(8, renderer.capabilities.getMaxAnisotropy()));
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
  // From the front and a little to the side: a character's face is seen at once
  // (core/mesh_poster.py draws the card from here too).
  const from = new Vector3(0.35, 0.18, 0.9).normalize();
  const distance = fitDistance(size.toArray(), from.toArray(), halfAngle, 1.02);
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

  // Fit 3-point studio lights and soft shadow-catcher floor to the model's bounds.
  const maxDim = Math.max(size.x, size.y, size.z, 0.5);
  let shadowFloor: Mesh | null = null;
  if (mesh && !splat) {
    mesh.traverse((child) => {
      const part = child as Mesh;
      if (!part.isMesh) return;
      part.castShadow = true;
      part.receiveShadow = true;
    });
    keyLight.position.set(
      center.x + maxDim * 1.4,
      center.y + maxDim * 2.1,
      center.z + maxDim * 1.6,
    );
    keyLight.target.position.copy(center);
    keyLight.target.updateMatrixWorld();
    const frustum = maxDim * 1.1;
    keyLight.shadow.camera.left = -frustum;
    keyLight.shadow.camera.right = frustum;
    keyLight.shadow.camera.top = frustum;
    keyLight.shadow.camera.bottom = -frustum;
    keyLight.shadow.camera.near = maxDim * 0.1;
    keyLight.shadow.camera.far = maxDim * 8.0;
    keyLight.shadow.camera.updateProjectionMatrix();
    fillLight.position.set(
      center.x - maxDim * 1.6,
      center.y + maxDim * 1.1,
      center.z + maxDim * 1.2,
    );
    rimLight.position.set(center.x, center.y + maxDim * 1.5, center.z - maxDim * 1.8);

    const floorGeo = new PlaneGeometry(maxDim * 6, maxDim * 6);
    floorGeo.rotateX(-Math.PI / 2);
    const floorMat = new ShadowMaterial({ opacity: 0.34 });
    shadowFloor = new Mesh(floorGeo, floorMat);
    shadowFloor.position.set(center.x, box.min.y - 0.0005, center.z);
    shadowFloor.receiveShadow = true;
    scene.add(shadowFloor);
    cleanups.push(() => {
      floorGeo.dispose();
      floorMat.dispose();
    });
  }

  // Each mesh's own materials, painted (unlit) copies, clay sculpt, and wireframe.
  const own = new Map<Mesh, Material | Material[]>();
  const painted = new Map<Mesh, Material | Material[]>();
  const clayMat = new MeshStandardMaterial({
    color: 0xd6d2cc,
    roughness: 0.62,
    metalness: 0.0,
    side: DoubleSide,
  });
  const wireMat = new MeshStandardMaterial({
    color: 0xd8dce6,
    roughness: 0.7,
    metalness: 0.05,
    wireframe: true,
    side: DoubleSide,
  });
  let mood: LightPreset = "neutral";
  const setLights = () => {
    const p = LIGHT_PRESETS[mood] ?? LIGHT_PRESETS.neutral;
    if (current === "painted") {
      // three.js divides by pi: an ambient light of pi shows a texture exactly as it is.
      plain.intensity = Math.PI * 0.72;
      hemi.intensity = 0;
      for (const [light, share] of [
        [keyLight, 0.36],
        [fillLight, 0.12],
        [rimLight, 0.2],
      ] as const) {
        light.color.setHex(0xffffff);
        light.intensity = Math.PI * share;
      }
      keyLight.castShadow = false;
      return;
    }
    plain.intensity = 0;
    keyLight.castShadow = !splat;
    hemi.color.setHex(p.hemiSky);
    hemi.groundColor.setHex(p.hemiGround);
    hemi.intensity = p.hemiInt;
    keyLight.color.setHex(p.keyColor);
    keyLight.intensity = p.keyInt;
    fillLight.color.setHex(p.fillColor);
    fillLight.intensity = p.fillInt;
    rimLight.color.setHex(p.rimColor);
    rimLight.intensity = p.rimInt;
    renderer.toneMappingExposure = p.exposure;
  };
  const setLightPreset = (preset: LightPreset) => {
    mood = preset;
    setLights();
    changed = true;
  };
  let current: Shading = shading;
  const setShading = (mode: Shading) => {
    current = mode;
    changed = true;
    setLights();
    renderer.shadowMap.needsUpdate = mode === "lit" || mode === "clay";
    if (mode !== "painted") addReflections();
    if (shadowFloor) shadowFloor.visible = mode === "lit" || mode === "clay";
    mesh?.traverse((child) => {
      const part = child as Mesh;
      if (!part.isMesh) return;
      if (!own.has(part)) own.set(part, part.material);
      const original = own.get(part)!;
      if (mode === "lit") {
        part.material = original;
        return;
      }
      if (mode === "clay") {
        part.material = clayMat;
        return;
      }
      if (mode === "wireframe") {
        part.material = wireMat;
        return;
      }
      if (!painted.has(part)) {
        painted.set(
          part,
          Array.isArray(original) ? original.map(paintedMaterial) : paintedMaterial(original),
        );
      }
      part.material = painted.get(part)!;
      if ([part.material].flat().some((m) => m instanceof MeshStandardMaterial)) addReflections();
    });
  };
  setShading(shading);
  // First, before the model is freed: put its own materials back (freed with it).
  cleanups.unshift(() => {
    for (const [part, material] of own) part.material = material;
    clayMat.dispose();
    wireMat.dispose();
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

  const mixer = mesh && clips.length ? new AnimationMixer(mesh) : null;
  const clock = new Clock();
  let playing = false;
  const play = (name: string | null) => {
    const clip = clips.find((one) => one.name === name);
    mixer?.stopAllAction();
    playing = Boolean(mixer && clip);
    if (mixer && clip) mixer.clipAction(clip).play();
    clock.getDelta();
    changed = true;
    renderer.shadowMap.needsUpdate = true;
  };
  if (mixer) cleanups.unshift(() => mixer.stopAllAction());

  renderer.setAnimationLoop(() => {
    if (playing && mixer) {
      // After a hidden tab it goes on where it was, not minutes later.
      mixer.update(Math.min(clock.getDelta(), 0.1));
      renderer.shadowMap.needsUpdate = current !== "painted";
      changed = true;
    }
    const moving = controls.update();
    const now = performance.now();
    if (playing) lastMove = now;
    const wanted = now - lastMove < 150 ? coarse : fine;
    if (wanted !== ratio) {
      ratio = wanted;
      renderer.setPixelRatio(ratio);
      changed = true;
    }
    // Splats are sorted by distance over several frames.
    if (!moving && !changed && !splat) return;
    changed = false;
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
  // High-resolution studio PNG render from the current camera angle without
  // creating a second WebGL context.
  const renderPng = async (opts: StudioRenderOptions): Promise<Uint8Array> => {
    const prevWidth = canvas.clientWidth || 1;
    const prevHeight = canvas.clientHeight || 1;
    const prevRatio = renderer.getPixelRatio();
    const prevBg = scene.background;
    const prevShading = current;
    const targetShading = opts.shading ?? (current === "painted" ? "lit" : current);
    const maxTex = renderer.capabilities.maxTextureSize || 4096;
    const targetW = Math.min(Math.max(64, Math.round(opts.width)), maxTex);
    const targetH = Math.min(Math.max(64, Math.round(opts.height)), maxTex);
    try {
      setShading(targetShading);
      // Always render transparent WebGL first, then composite onto a Tripo-style
      // radial studio backdrop for dark/light presets.
      scene.background = null;
      renderer.setClearAlpha(0);
      renderer.setPixelRatio(1);
      renderer.setSize(targetW, targetH, false);
      camera.aspect = targetW / targetH;
      camera.fov = (360 / Math.PI) * Math.atan(halfAngle / Math.min(1, camera.aspect));
      camera.updateProjectionMatrix();
      controls.update();
      renderer.render(scene, camera);

      let outCanvas: HTMLCanvasElement = canvas;
      if (opts.background !== "transparent") {
        const comp = document.createElement("canvas");
        comp.width = targetW;
        comp.height = targetH;
        const ctx = comp.getContext("2d");
        if (ctx) {
          const grad = ctx.createRadialGradient(
            targetW * 0.5,
            targetH * 0.42,
            targetW * 0.05,
            targetW * 0.5,
            targetH * 0.5,
            Math.max(targetW, targetH) * 0.72,
          );
          if (opts.background === "light") {
            grad.addColorStop(0, "#f7f8fa");
            grad.addColorStop(0.68, "#e2e5ec");
            grad.addColorStop(1, "#cfd4df");
          } else {
            grad.addColorStop(0, "#2c2f38");
            grad.addColorStop(0.65, "#17191f");
            grad.addColorStop(1, "#0d0f13");
          }
          ctx.fillStyle = grad;
          ctx.fillRect(0, 0, targetW, targetH);
          ctx.drawImage(canvas, 0, 0, targetW, targetH);
          outCanvas = comp;
        }
      }
      const blob = await new Promise<Blob>((resolve, reject) => {
        outCanvas.toBlob(
          (b) => (b ? resolve(b) : reject(new Error("Could not encode PNG render."))),
          "image/png",
        );
      });
      return new Uint8Array(await blob.arrayBuffer());
    } finally {
      scene.background = prevBg;
      renderer.setClearAlpha(0);
      setShading(prevShading);
      renderer.setPixelRatio(prevRatio);
      renderer.setSize(prevWidth, prevHeight, false);
      camera.aspect = prevWidth / prevHeight;
      camera.fov = (360 / Math.PI) * Math.atan(halfAngle / Math.min(1, camera.aspect));
      camera.updateProjectionMatrix();
      renderer.render(scene, camera);
    }
  };
  return {
    count,
    animations: clips.map((clip) => clip.name),
    play,
    reset,
    dispose,
    exportAs,
    snapshot,
    renderPng,
    memoryFull,
    setShading,
    setLightPreset,
  };
}
