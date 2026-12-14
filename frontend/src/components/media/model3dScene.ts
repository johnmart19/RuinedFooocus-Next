/**
 * three.js viewer for 3D results. Loaded on demand (dynamic import) so the main
 * bundle does not carry three.js.
 */
import {
  ACESFilmicToneMapping,
  Box3,
  DirectionalLight,
  DoubleSide,
  HemisphereLight,
  Mesh,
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
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";

/** File types this viewer opens; other 3D outputs get a download card. */
export const VIEWABLE_3D = ["glb", "gltf", "obj", "ply", "stl"] as const;

export interface Viewer {
  triangles: number;
  reset(): void;
  dispose(): void;
}

async function loadObject(url: string, ext: string): Promise<Object3D> {
  if (ext === "glb" || ext === "gltf") return (await new GLTFLoader().loadAsync(url)).scene;
  if (ext === "obj") return new OBJLoader().loadAsync(url);
  const geometry =
    ext === "ply" ? await new PLYLoader().loadAsync(url) : await new STLLoader().loadAsync(url);
  if (!geometry.getAttribute("normal")) geometry.computeVertexNormals();
  const hasColors = Boolean(geometry.getAttribute("color"));
  if (ext === "ply" && !geometry.index) {
    // A PLY without faces is a point cloud (or a Gaussian splat's centres).
    return new Points(
      geometry,
      new PointsMaterial({
        size: 0.01,
        sizeAttenuation: true,
        vertexColors: hasColors,
        color: hasColors ? 0xffffff : 0xd08a50,
      }),
    );
  }
  const material = new MeshStandardMaterial({
    color: hasColors ? 0xffffff : 0xd08a50,
    vertexColors: hasColors,
    roughness: 0.6,
    metalness: 0.05,
    side: DoubleSide,
  });
  return new Mesh(geometry, material);
}

function countTriangles(root: Object3D): number {
  let total = 0;
  root.traverse((node) => {
    const mesh = node as Mesh;
    if (!mesh.isMesh) return;
    const geometry = mesh.geometry;
    total += (geometry.index ? geometry.index.count : geometry.attributes.position.count) / 3;
  });
  return Math.round(total);
}

function disposeTree(root: Object3D) {
  root.traverse((node) => {
    const mesh = node as Mesh;
    if (!mesh.geometry) return;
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
): Promise<Viewer | null> {
  const renderer = new WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.toneMapping = ACESFilmicToneMapping;

  const scene = new Scene();
  scene.add(new HemisphereLight(0xffffff, 0x404050, 2));
  const sun = new DirectionalLight(0xffffff, 2);
  sun.position.set(3, 5, 4);
  scene.add(sun);

  const camera = new PerspectiveCamera(45, 1, 0.01, 100);
  camera.position.set(1.8, 1.2, 2.4);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;

  const resize = () => {
    const width = canvas.clientWidth || 1;
    const height = canvas.clientHeight || 1;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  };
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  resize();

  let root: Object3D | null = null;
  const dispose = () => {
    observer.disconnect();
    renderer.setAnimationLoop(null);
    controls.dispose();
    if (root) disposeTree(root);
    renderer.dispose();
  };

  try {
    root = await loadObject(url, ext);
  } catch {
    dispose();
    return null;
  }
  if (isCancelled()) {
    dispose();
    return null;
  }
  scene.add(root);

  // Frame the model (three.js webgl_loader_gltf example).
  const box = new Box3().setFromObject(root);
  const size = box.getSize(new Vector3());
  const center = box.getCenter(new Vector3());
  const maxSize = Math.max(size.x, size.y, size.z) || 1;
  const distance = (1.4 * maxSize) / (2 * Math.tan((Math.PI * camera.fov) / 360));
  const home = center.clone().add(new Vector3(0.6, 0.4, 0.8).normalize().multiplyScalar(distance));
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

  renderer.setAnimationLoop(() => {
    controls.update();
    renderer.render(scene, camera);
  });
  return { triangles: countTriangles(root), reset, dispose };
}
