import { useEffect, useRef, useState } from "react";
import { Box, Download, RotateCcw } from "lucide-react";

import { mediaUrl } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";

interface ParsedMesh {
  vertices: Float32Array;
  triangles: Uint32Array;
  vertexCount: number;
  triangleCount: number;
}

function parseGlbMesh(buffer: ArrayBuffer): ParsedMesh | null {
  if (buffer.byteLength < 20) return null;
  const view = new DataView(buffer);
  const magic = view.getUint32(0, true);
  if (magic !== 0x46546c67) return null; // "glTF"

  let offset = 12;
  let jsonText = "";
  let binChunk: ArrayBuffer | null = null;
  while (offset + 8 <= buffer.byteLength) {
    const chunkLen = view.getUint32(offset, true);
    const chunkType = view.getUint32(offset + 4, true);
    const dataStart = offset + 8;
    const dataEnd = Math.min(buffer.byteLength, dataStart + chunkLen);
    if (chunkType === 0x4e4f534a) {
      jsonText = new TextDecoder().decode(new Uint8Array(buffer, dataStart, dataEnd - dataStart));
    } else if (chunkType === 0x004e4942) {
      binChunk = buffer.slice(dataStart, dataEnd);
    }
    offset = dataStart + chunkLen;
  }
  if (!jsonText || !binChunk) return null;

  let gltf: {
    meshes?: Array<{
      primitives?: Array<{
        attributes?: Record<string, number>;
        indices?: number;
        mode?: number;
      }>;
    }>;
    accessors?: Array<{
      bufferView?: number;
      byteOffset?: number;
      componentType?: number;
      count?: number;
      type?: string;
    }>;
    bufferViews?: Array<{
      byteOffset?: number;
      byteLength?: number;
      byteStride?: number;
    }>;
  };
  try {
    gltf = JSON.parse(jsonText);
  } catch {
    return null;
  }

  const binView = new DataView(binChunk);
  const posList: number[] = [];
  const triList: number[] = [];

  for (const mesh of gltf.meshes || []) {
    for (const prim of mesh.primitives || []) {
      if (prim.mode !== undefined && prim.mode !== 4) continue;
      const posIdx = prim.attributes?.POSITION;
      if (posIdx === undefined) continue;
      const posAcc = gltf.accessors?.[posIdx];
      if (!posAcc || posAcc.componentType !== 5126 || posAcc.type !== "VEC3" || !posAcc.count) {
        continue;
      }
      const posBv =
        posAcc.bufferView !== undefined ? gltf.bufferViews?.[posAcc.bufferView] : undefined;
      if (!posBv) continue;
      const bvOffset = posBv.byteOffset ?? 0;
      const accOffset = posAcc.byteOffset ?? 0;
      const stride = Math.max(12, posBv.byteStride ?? 12);
      const baseVertex = posList.length / 3;

      for (let i = 0; i < posAcc.count; i++) {
        const ptr = bvOffset + accOffset + i * stride;
        if (ptr + 12 > binChunk.byteLength) break;
        posList.push(
          binView.getFloat32(ptr, true),
          binView.getFloat32(ptr + 4, true),
          binView.getFloat32(ptr + 8, true),
        );
      }

      if (prim.indices !== undefined) {
        const idxAcc = gltf.accessors?.[prim.indices];
        const idxBv =
          idxAcc?.bufferView !== undefined ? gltf.bufferViews?.[idxAcc.bufferView] : undefined;
        if (idxAcc && idxBv && idxAcc.count) {
          const idxStart = (idxBv.byteOffset ?? 0) + (idxAcc.byteOffset ?? 0);
          const compSize =
            idxAcc.componentType === 5125 ? 4 : idxAcc.componentType === 5123 ? 2 : 1;
          const idxStride = Math.max(compSize, idxBv.byteStride ?? compSize);
          for (let i = 0; i + 2 < idxAcc.count; i += 3) {
            const readIndex = (k: number) => {
              const p = idxStart + k * idxStride;
              if (p + compSize > binChunk.byteLength) return 0;
              if (idxAcc.componentType === 5125) return binView.getUint32(p, true);
              if (idxAcc.componentType === 5123) return binView.getUint16(p, true);
              return binView.getUint8(p);
            };
            triList.push(
              baseVertex + readIndex(i),
              baseVertex + readIndex(i + 1),
              baseVertex + readIndex(i + 2),
            );
          }
        }
      } else {
        const vertCount = posList.length / 3 - baseVertex;
        for (let i = 0; i + 2 < vertCount; i += 3) {
          triList.push(baseVertex + i, baseVertex + i + 1, baseVertex + i + 2);
        }
      }
    }
  }

  if (posList.length < 9 || triList.length < 3) return null;

  // Normalize mesh to unit sphere centered at origin.
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;
  for (let i = 0; i < posList.length; i += 3) {
    const x = posList[i];
    const y = posList[i + 1];
    const z = posList[i + 2];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const radius = Math.max(1e-5, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.5);
  const vertices = new Float32Array(posList.length);
  for (let i = 0; i < posList.length; i += 3) {
    vertices[i] = (posList[i] - cx) / radius;
    vertices[i + 1] = (posList[i + 1] - cy) / radius;
    vertices[i + 2] = (posList[i + 2] - cz) / radius;
  }

  return {
    vertices,
    triangles: new Uint32Array(triList),
    vertexCount: posList.length / 3,
    triangleCount: triList.length / 3,
  };
}

/** Interactive zero-dependency GLB 3D preview with drag orbit, wheel zoom, and download fallback. */
export function Model3DPreview({
  url,
  filename,
  className = "",
}: {
  url: string;
  filename?: string;
  className?: string;
}) {
  const { t } = useI18n();
  const resolved = mediaUrl(url);
  const isGlb = (filename || url).toLowerCase().split("?")[0].endsWith(".glb");
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [fetched, setFetched] = useState<{ url: string; mesh: ParsedMesh | null } | null>(null);
  const [orbit, setOrbit] = useState({ yaw: 0.65, pitch: 0.35, zoom: 1.0 });
  const dragRef = useRef<{ x: number; y: number; yaw: number; pitch: number } | null>(null);

  const status: "loading" | "ready" | "fallback" = !isGlb
    ? "fallback"
    : fetched?.url !== resolved
      ? "loading"
      : fetched.mesh
        ? "ready"
        : "fallback";
  const mesh = isGlb && fetched?.url === resolved ? fetched.mesh : null;

  useEffect(() => {
    if (!isGlb) return;
    let cancelled = false;
    fetch(resolved)
      .then((res) => (res.ok ? res.arrayBuffer() : Promise.reject(new Error("fetch failed"))))
      .then((buf) => {
        if (!cancelled) {
          setFetched({ url: resolved, mesh: parseGlbMesh(buf) });
        }
      })
      .catch(() => {
        if (!cancelled) {
          setFetched({ url: resolved, mesh: null });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [resolved, isGlb]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !mesh || status !== "ready") return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const cosY = Math.cos(orbit.yaw);
    const sinY = Math.sin(orbit.yaw);
    const cosP = Math.cos(orbit.pitch);
    const sinP = Math.sin(orbit.pitch);
    const scale = Math.min(w, h) * 0.42 * orbit.zoom;
    const cx = w * 0.5;
    const cy = h * 0.5;

    const { vertices, triangles, vertexCount, triangleCount } = mesh;
    const projX = new Float32Array(vertexCount);
    const projY = new Float32Array(vertexCount);
    const projZ = new Float32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) {
      const vx = vertices[i * 3];
      const vy = vertices[i * 3 + 1];
      const vz = vertices[i * 3 + 2];
      const rx = vx * cosY - vz * sinY;
      const rz = vx * sinY + vz * cosY;
      const ry = vy * cosP - rz * sinP;
      const tz = vy * sinP + rz * cosP;
      const persp = 3.2 / Math.max(0.5, 3.2 - tz);
      projX[i] = cx + rx * scale * persp;
      projY[i] = cy - ry * scale * persp;
      projZ[i] = tz;
    }

    const maxDraw = 6000;
    const step = Math.max(1, Math.floor(triangleCount / maxDraw));
    const list: Array<{ idx: number; depth: number; light: number }> = [];
    for (let tIdx = 0; tIdx < triangleCount; tIdx += step) {
      const a = triangles[tIdx * 3];
      const b = triangles[tIdx * 3 + 1];
      const c = triangles[tIdx * 3 + 2];
      const ax = projX[a];
      const ay = projY[a];
      const bx = projX[b];
      const by = projY[b];
      const cxp = projX[c];
      const cyp = projY[c];
      // Screen-space winding & simple directional lighting
      const cross = (bx - ax) * (cyp - ay) - (by - ay) * (cxp - ax);
      const nx =
        (vertices[b * 3 + 1] - vertices[a * 3 + 1]) * (vertices[c * 3 + 2] - vertices[a * 3 + 2]) -
        (vertices[b * 3 + 2] - vertices[a * 3 + 2]) * (vertices[c * 3 + 1] - vertices[a * 3 + 1]);
      const ny =
        (vertices[b * 3 + 2] - vertices[a * 3 + 2]) * (vertices[c * 3] - vertices[a * 3]) -
        (vertices[b * 3] - vertices[a * 3]) * (vertices[c * 3 + 2] - vertices[a * 3 + 2]);
      const nz =
        (vertices[b * 3] - vertices[a * 3]) * (vertices[c * 3 + 1] - vertices[a * 3 + 1]) -
        (vertices[b * 3 + 1] - vertices[a * 3 + 1]) * (vertices[c * 3] - vertices[a * 3]);
      const nLen = Math.hypot(nx, ny, nz) || 1;
      const light = Math.max(
        0.22,
        Math.min(1, 0.45 + 0.55 * Math.abs((nx * 0.4 + ny * 0.6 + nz * 0.7) / nLen)),
      );
      if (cross <= 0 || triangleCount <= 500) {
        list.push({ idx: tIdx, depth: (projZ[a] + projZ[b] + projZ[c]) / 3, light });
      }
    }
    list.sort((u, v) => u.depth - v.depth);

    for (const tri of list) {
      const a = triangles[tri.idx * 3];
      const b = triangles[tri.idx * 3 + 1];
      const c = triangles[tri.idx * 3 + 2];
      const r = Math.round(215 * tri.light + 30);
      const g = Math.round(135 * tri.light + 28);
      const bl = Math.round(70 * tri.light + 25);
      ctx.beginPath();
      ctx.moveTo(projX[a], projY[a]);
      ctx.lineTo(projX[b], projY[b]);
      ctx.lineTo(projX[c], projY[c]);
      ctx.closePath();
      ctx.fillStyle = `rgb(${r},${g},${bl})`;
      ctx.fill();
      ctx.strokeStyle = "rgba(255,255,255,0.16)";
      ctx.lineWidth = 0.75;
      ctx.stroke();
    }
  }, [mesh, status, orbit]);

  if (status === "fallback") {
    const ext = (filename || url).split(".").pop()?.toUpperCase() || "3D";
    return (
      <div
        className={`rf-panel rounded-xl p-6 flex flex-col items-center justify-center gap-3 text-center ${className}`}
        data-media-preview="3d"
      >
        <Box className="w-10 h-10 text-[var(--rf-accent)]" />
        <div className="space-y-0.5">
          <div className="text-xs font-semibold truncate max-w-xs">{filename || t("3D model")}</div>
          <div className="text-[0.6875rem] text-[var(--rf-text-muted)]">{ext}</div>
        </div>
        <a
          href={resolved}
          download={filename}
          className="rf-btn-secondary px-3 py-1.5 text-xs inline-flex items-center gap-1.5"
        >
          <Download className="w-3.5 h-3.5" />
          <span>{t("Download")}</span>
        </a>
      </div>
    );
  }

  return (
    <div
      className={`rf-panel rounded-xl p-2 space-y-2 w-full ${className}`}
      data-media-preview="3d"
    >
      <div className="relative flex items-center justify-center bg-[var(--rf-bg-input)] rounded-lg overflow-hidden">
        <canvas
          ref={canvasRef}
          width={560}
          height={360}
          onMouseDown={(e) => {
            dragRef.current = { x: e.clientX, y: e.clientY, yaw: orbit.yaw, pitch: orbit.pitch };
          }}
          onMouseMove={(e) => {
            if (!dragRef.current) return;
            const dx = e.clientX - dragRef.current.x;
            const dy = e.clientY - dragRef.current.y;
            setOrbit((prev) => ({
              ...prev,
              yaw: dragRef.current!.yaw + dx * 0.01,
              pitch: Math.max(-1.45, Math.min(1.45, dragRef.current!.pitch + dy * 0.01)),
            }));
          }}
          onMouseUp={() => {
            dragRef.current = null;
          }}
          onMouseLeave={() => {
            dragRef.current = null;
          }}
          onWheel={(e) => {
            e.preventDefault();
            setOrbit((prev) => ({
              ...prev,
              zoom: Math.max(0.4, Math.min(3.5, prev.zoom * (e.deltaY > 0 ? 0.92 : 1.08))),
            }));
          }}
          className="w-full max-h-[22rem] cursor-grab active:cursor-grabbing"
        />
        {status === "loading" && (
          <div className="absolute inset-0 flex items-center justify-center text-xs text-[var(--rf-text-muted)]">
            {t("Loading 3D preview...")}
          </div>
        )}
      </div>
      <div className="flex items-center justify-between gap-2 px-1 text-[0.6875rem] text-[var(--rf-text-muted)]">
        <span className="truncate">
          {mesh
            ? `${filename || t("3D model")} · ${mesh.triangleCount.toLocaleString()} tris`
            : filename || t("3D model")}
        </span>
        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={() => setOrbit({ yaw: 0.65, pitch: 0.35, zoom: 1.0 })}
            className="rf-btn-secondary px-2 py-0.5 text-[0.6875rem] inline-flex items-center gap-1 cursor-pointer"
          >
            <RotateCcw className="w-3 h-3" />
            <span>{t("Reset view")}</span>
          </button>
          <a
            href={resolved}
            download={filename}
            className="rf-btn-secondary px-2 py-0.5 text-[0.6875rem] inline-flex items-center gap-1"
          >
            <Download className="w-3 h-3" />
            <span>{t("Download")}</span>
          </a>
        </div>
      </div>
    </div>
  );
}
