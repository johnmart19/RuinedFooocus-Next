import React, { useEffect, useEffectEvent, useRef, useState } from "react";
import { useI18n } from "@/i18n/useI18n";
import { IconButton } from "@/components/ui/IconButton";
import {
  Eraser,
  Minus,
  Paintbrush,
  Plus,
  RotateCcw,
  Eye,
  EyeOff,
  ZoomIn,
  ZoomOut,
} from "lucide-react";

export type CanvasMode = "view" | "mask" | "paint" | "points" | "boxes";

/** A rectangle in source-image pixels (SAM box prompt). */
export interface SegmentBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface SegmentPoint {
  x: number;
  y: number;
  positive: boolean;
}

interface EditorCanvasProps {
  imageUrl: string;
  originalUrl?: string;
  mode: CanvasMode;
  onExportMask: (dataUrl: string | null) => void;
  /** A mask PNG the canvas starts with, as if it had been painted. */
  startMask?: string | null;
  onApplyPaint: (dataUrl: string) => Promise<void>;
  points?: SegmentPoint[];
  onChangePoints?: (points: SegmentPoint[]) => void;
  boxes?: SegmentBox[];
  onChangeBoxes?: (boxes: SegmentBox[]) => void;
}

const NO_POINTS: NonNullable<EditorCanvasProps["points"]> = [];
const NO_BOXES: NonNullable<EditorCanvasProps["boxes"]> = [];

const TOOL = "rf-btn-ghost flex h-8 cursor-pointer items-center gap-1.5 px-2 text-xs";

const MASK_COLOR = "rgba(249, 115, 22, 0.72)";

/** The painted area as a white PNG that is opaque where something is painted, or null. */
const paintedMask = (painted: HTMLCanvasElement): string | null => {
  const copy = document.createElement("canvas");
  copy.width = painted.width;
  copy.height = painted.height;
  const ctx = copy.getContext("2d");
  if (!ctx) return null;
  ctx.drawImage(painted, 0, 0);
  const pixels = ctx.getImageData(0, 0, copy.width, copy.height);
  // A whole pixel at a time (0: nothing painted there): this runs after every stroke.
  const whole = new Uint32Array(pixels.data.buffer);
  let any = false;
  for (let i = 0; i < whole.length; i += 1) {
    if (whole[i] !== 0) {
      any = true;
      whole[i] = 0xffffffff;
    }
  }
  ctx.putImageData(pixels, 0, 0);
  return any ? copy.toDataURL("image/png") : null;
};

export const EditorCanvas: React.FC<EditorCanvasProps> = ({
  imageUrl,
  originalUrl,
  mode,
  onExportMask,
  startMask = null,
  onApplyPaint,
  points = NO_POINTS,
  onChangePoints,
  boxes = NO_BOXES,
  onChangeBoxes,
}) => {
  const baseCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const drawCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [imgDims, setImgDims] = useState<{ width: number; height: number }>({
    width: 1024,
    height: 1024,
  });
  const [brushSize, setBrushSize] = useState(32);
  const [brushColor, setBrushColor] = useState("#ffffff");
  const [eraser, setEraser] = useState(false);
  const [pointPolarity, setPointPolarity] = useState<boolean>(true);
  const [compareBefore, setCompareBefore] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [hasStrokes, setHasStrokes] = useState(false);
  const [applying, setApplying] = useState(false);

  const { t } = useI18n();
  const drawingRef = useRef(false);
  // The box being dragged out, from its first corner to the pointer.
  const [draftBox, setDraftBox] = useState<{
    x0: number;
    y0: number;
    x1: number;
    y1: number;
  } | null>(null);
  const lastPtRef = useRef<{ x: number; y: number } | null>(null);

  // The original is only looked at: it can have another size, and what is drawn belongs to
  // the picture being edited.
  const comparing = compareBefore && Boolean(originalUrl);
  const activeUrl = comparing && originalUrl ? originalUrl : imageUrl;

  // Reports the cleared mask without making the parent's callback an effect trigger.
  const exportMask = useEffectEvent((dataUrl: string | null) => onExportMask(dataUrl));

  // Follows the pointer: how much one stroke covers.
  const brushRef = useRef<HTMLDivElement | null>(null);
  const showBrush = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const ring = brushRef.current;
    if (!ring) return;
    const rect = e.currentTarget.getBoundingClientRect();
    ring.style.left = `${e.clientX - rect.left}px`;
    ring.style.top = `${e.clientY - rect.top}px`;
    ring.style.width = ring.style.height = `${(brushSize / 1024) * rect.width}px`;
    ring.style.display = "block";
  };
  const hideBrush = () => {
    if (brushRef.current) brushRef.current.style.display = "none";
  };

  // The picture drawn on the canvas: a mask is drawn only over the one it belongs to.
  const drawnRef = useRef("");
  // Once per mask, after the picture it belongs to has set the canvas size.
  const seededRef = useRef<string | null>(null);
  const seedMask = useEffectEvent(() => {
    if (!startMask || seededRef.current === startMask) return;
    seededRef.current = startMask;
    const mask = new Image();
    mask.onload = () => {
      const draw = drawCanvasRef.current;
      const ctx = draw?.getContext("2d");
      if (!draw || !ctx) return;
      ctx.globalCompositeOperation = "source-over";
      ctx.drawImage(mask, 0, 0, draw.width, draw.height);
      ctx.globalCompositeOperation = "source-in";
      ctx.fillStyle = MASK_COLOR;
      ctx.fillRect(0, 0, draw.width, draw.height);
      ctx.globalCompositeOperation = "source-over";
      setHasStrokes(true);
      onExportMask(paintedMask(draw));
    };
    mask.src = startMask;
  });

  useEffect(() => {
    if (!activeUrl) return;
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled) return;
      const w = img.naturalWidth || 1024;
      const h = img.naturalHeight || 1024;
      setImgDims({ width: w, height: h });

      const base = baseCanvasRef.current;
      const draw = drawCanvasRef.current;
      if (base) {
        base.width = w;
        base.height = h;
        const ctx = base.getContext("2d");
        ctx?.clearRect(0, 0, w, h);
        ctx?.drawImage(img, 0, 0, w, h);
      }
      if (draw && activeUrl === imageUrl && (draw.width !== w || draw.height !== h)) {
        draw.width = w;
        draw.height = h;
        draw.getContext("2d")?.clearRect(0, 0, w, h);
        setHasStrokes(false);
        exportMask(null);
      }
      drawnRef.current = activeUrl;
      seedMask();
    };
    img.src = activeUrl;
    return () => {
      cancelled = true;
    };
  }, [activeUrl, imageUrl]);

  const clearOverlay = () => {
    const draw = drawCanvasRef.current;
    if (!draw) return;
    draw.getContext("2d")?.clearRect(0, 0, draw.width, draw.height);
    setHasStrokes(false);
    onExportMask(null);
  };

  // A new revision (an applied edit) starts with an empty mask; toggling the Original view
  // and coming back from another page (which runs every effect again) keep the strokes.
  const clearedFor = useRef("");
  useEffect(() => {
    if (clearedFor.current === imageUrl) return;
    clearedFor.current = imageUrl;
    clearOverlay();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imageUrl]);

  // A mask given while its picture is already shown (an uploaded one).
  useEffect(() => {
    if (startMask && drawnRef.current === imageUrl) seedMask();
  }, [startMask, imageUrl]);

  const clampToImage = (pt: { x: number; y: number }) => ({
    x: Math.max(0, Math.min(imgDims.width, Math.round(pt.x))),
    y: Math.max(0, Math.min(imgDims.height, Math.round(pt.y))),
  });
  const boxFromDraft = (d: { x0: number; y0: number; x1: number; y1: number }): SegmentBox => ({
    x: Math.min(d.x0, d.x1),
    y: Math.min(d.y0, d.y1),
    width: Math.abs(d.x1 - d.x0),
    height: Math.abs(d.y1 - d.y0),
  });

  const getCoords = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = drawCanvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * canvas.width,
      y: ((e.clientY - rect.top) / rect.height) * canvas.height,
    };
  };

  const strokeSegment = (from: { x: number; y: number }, to: { x: number; y: number }) => {
    const canvas = drawCanvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = brushSize * (canvas.width / 1024);
    if (eraser) {
      ctx.globalCompositeOperation = "destination-out";
      ctx.strokeStyle = "rgba(0,0,0,1)";
    } else if (mode === "mask") {
      ctx.globalCompositeOperation = "source-over";
      ctx.strokeStyle = MASK_COLOR;
    } else {
      ctx.globalCompositeOperation = "source-over";
      ctx.strokeStyle = brushColor;
    }
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    ctx.restore();
  };

  const finishStroke = () => {
    if (!drawingRef.current) return;
    drawingRef.current = false;
    lastPtRef.current = null;
    setHasStrokes(true);
    if (mode === "mask" && drawCanvasRef.current) {
      onExportMask(paintedMask(drawCanvasRef.current));
    }
  };

  const handleFlattenPaint = async () => {
    const base = baseCanvasRef.current;
    const draw = drawCanvasRef.current;
    if (!base || !draw) return;
    const merged = document.createElement("canvas");
    merged.width = base.width;
    merged.height = base.height;
    const mctx = merged.getContext("2d");
    if (!mctx) return;
    mctx.drawImage(base, 0, 0);
    mctx.drawImage(draw, 0, 0);
    const dataUrl = merged.toDataURL("image/png");
    // The new picture clears the strokes; after a failure they are still there.
    setApplying(true);
    try {
      await onApplyPaint(dataUrl);
    } finally {
      setApplying(false);
    }
  };

  return (
    <div className="flex-1 min-h-0 flex flex-col gap-2">
      {/* Canvas Toolbar */}
      <div className="rf-panel rounded-xl p-1.5 flex flex-wrap items-center justify-between gap-1.5 text-xs">
        <div className="flex flex-wrap items-center gap-1">
          {mode === "points" && (
            <>
              <button
                type="button"
                aria-pressed={pointPolarity}
                onClick={() => setPointPolarity(true)}
                className={TOOL}
              >
                <Plus className="w-3.5 h-3.5 text-[var(--rf-success)]" />
                <span>{t("Include")}</span>
              </button>
              <button
                type="button"
                aria-pressed={!pointPolarity}
                onClick={() => setPointPolarity(false)}
                className={TOOL}
              >
                <Minus className="w-3.5 h-3.5 text-[var(--rf-danger)]" />
                <span>{t("Exclude")}</span>
              </button>
              <button
                type="button"
                onClick={() => onChangePoints?.(points.slice(0, -1))}
                disabled={points.length === 0}
                className={TOOL}
              >
                {t("Undo point")}
              </button>
              <button
                type="button"
                onClick={() => onChangePoints?.([])}
                disabled={points.length === 0}
                className={TOOL}
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>
                  {t("Clear")} ({points.length})
                </span>
              </button>
              <span className="rf-hint">{t("Left-click: include • Right-click: exclude")}</span>
            </>
          )}
          {mode === "boxes" && (
            <>
              <button
                type="button"
                onClick={() => onChangeBoxes?.(boxes.slice(0, -1))}
                disabled={boxes.length === 0}
                className={TOOL}
              >
                {t("Undo box")}
              </button>
              <button
                type="button"
                onClick={() => onChangeBoxes?.([])}
                disabled={boxes.length === 0}
                className={TOOL}
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>
                  {t("Clear")} ({boxes.length})
                </span>
              </button>
              <span className="rf-hint">
                {t("Drag on the image to draw a box around each object.")}
              </span>
            </>
          )}
          {(mode === "mask" || mode === "paint") && (
            <>
              <button
                type="button"
                aria-pressed={!eraser}
                onClick={() => setEraser(false)}
                className={TOOL}
              >
                <Paintbrush className="w-3.5 h-3.5" />
                <span>{t("Brush")}</span>
              </button>
              <button
                type="button"
                aria-pressed={eraser}
                onClick={() => setEraser(true)}
                className={TOOL}
              >
                <Eraser className="w-3.5 h-3.5" />
                <span>{t("Eraser")}</span>
              </button>
              <div className="flex items-center gap-1.5 px-2">
                <span className="text-[var(--rf-text-muted)]">{t("Size")}</span>
                <input
                  type="range"
                  min={4}
                  max={160}
                  value={brushSize}
                  onChange={(e) => setBrushSize(Number(e.target.value))}
                  aria-label={t("Brush size")}
                  className="w-20"
                />
                <span className="w-7 text-right tabular-nums">{brushSize}</span>
              </div>
              {mode === "paint" && (
                <input
                  type="color"
                  value={brushColor}
                  onChange={(e) => setBrushColor(e.target.value)}
                  className="w-8 h-8 rounded cursor-pointer border border-[var(--rf-border)] bg-transparent"
                  aria-label={t("Brush color")}
                  title={t("Brush color")}
                />
              )}
              <button type="button" onClick={clearOverlay} disabled={!hasStrokes} className={TOOL}>
                <RotateCcw className="w-3.5 h-3.5" />
                <span>{t("Clear")}</span>
              </button>
              {mode === "paint" && (
                <button
                  type="button"
                  onClick={() => void handleFlattenPaint()}
                  disabled={!hasStrokes || applying || comparing}
                  className="rf-btn-primary h-8 px-3 cursor-pointer"
                >
                  {t("Apply painting")}
                </button>
              )}
            </>
          )}
          {mode === "view" && (
            <span className="rf-hint px-1.5 tabular-nums">
              {imgDims.width} × {imgDims.height}
            </span>
          )}
        </div>

        <div className="flex items-center gap-0.5">
          {originalUrl && (
            <button
              type="button"
              aria-pressed={compareBefore}
              // Nothing to compare before the first change.
              disabled={originalUrl === imageUrl && !compareBefore}
              title={t(
                originalUrl === imageUrl ? "Nothing has been changed yet." : "Original image",
              )}
              onClick={() => setCompareBefore(!compareBefore)}
              className={TOOL}
            >
              {compareBefore ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
              <span>{t("Original")}</span>
            </button>
          )}
          <IconButton
            icon={ZoomOut}
            label={t("Zoom out")}
            onClick={() => setZoom((z) => Math.max(0.25, z - 0.15))}
          />
          <button
            type="button"
            title={t("Show the whole picture")}
            onClick={() => setZoom(1)}
            className="rf-btn-ghost h-8 w-12 cursor-pointer text-center tabular-nums"
          >
            {Math.round(zoom * 100)}%
          </button>
          <IconButton
            icon={ZoomIn}
            label={t("Zoom in")}
            onClick={() => setZoom((z) => Math.min(3, z + 0.15))}
          />
        </div>
      </div>

      {/* Canvas Viewport */}
      <div className="rf-panel rounded-xl flex-1 min-h-64 overflow-auto flex p-4 bg-[var(--rf-bg-input)] [container-type:size]">
        <div
          // 100% shows the whole picture. "m-auto", as a centred box larger than its frame
          // loses its top and left: no scrolling reached them.
          className="relative shrink-0 m-auto shadow-2xl border border-[var(--rf-border)]"
          style={{
            width: `calc(${zoom} * min(${imgDims.width}px, 100cqw, 100cqh * ${imgDims.width / imgDims.height}))`,
            aspectRatio: `${imgDims.width} / ${imgDims.height}`,
          }}
        >
          <canvas ref={baseCanvasRef} className="w-full h-full block rounded-sm" />
          <canvas
            ref={drawCanvasRef}
            onContextMenu={(e) => {
              if (mode === "points") e.preventDefault();
            }}
            onPointerDown={(e) => {
              if (mode === "view" || comparing) return;
              // The right button excludes a point; elsewhere it draws nothing.
              if (e.button !== 0 && mode !== "points") return;
              if (mode === "points") {
                e.preventDefault();
                const pt = getCoords(e);
                const x = Math.max(0, Math.min(imgDims.width - 1, Math.round(pt.x)));
                const y = Math.max(0, Math.min(imgDims.height - 1, Math.round(pt.y)));
                const isRightClick = e.button === 2 || e.altKey;
                const positive = isRightClick ? false : pointPolarity;
                onChangePoints?.([...points, { x, y, positive }]);
                return;
              }
              if (mode === "boxes") {
                e.currentTarget.setPointerCapture(e.pointerId);
                const pt = clampToImage(getCoords(e));
                setDraftBox({ x0: pt.x, y0: pt.y, x1: pt.x, y1: pt.y });
                return;
              }
              e.currentTarget.setPointerCapture(e.pointerId);
              drawingRef.current = true;
              const pt = getCoords(e);
              lastPtRef.current = pt;
              strokeSegment(pt, pt);
            }}
            onPointerLeave={hideBrush}
            onPointerMove={(e) => {
              if (mode === "mask" || mode === "paint") showBrush(e);
              if (mode === "boxes") {
                if (!draftBox) return;
                const pt = clampToImage(getCoords(e));
                setDraftBox({ ...draftBox, x1: pt.x, y1: pt.y });
                return;
              }
              if (!drawingRef.current || mode === "view" || mode === "points") return;
              const pt = getCoords(e);
              if (lastPtRef.current) {
                strokeSegment(lastPtRef.current, pt);
              }
              lastPtRef.current = pt;
            }}
            onPointerUp={() => {
              if (mode === "boxes") {
                if (draftBox) {
                  const box = boxFromDraft(draftBox);
                  if (box.width >= 2 && box.height >= 2) onChangeBoxes?.([...boxes, box]);
                }
                setDraftBox(null);
                return;
              }
              finishStroke();
            }}
            onPointerCancel={() => {
              setDraftBox(null);
              finishStroke();
            }}
            className={`absolute inset-0 w-full h-full touch-none ${
              mode === "view" || comparing ? "pointer-events-none" : "cursor-crosshair"
            }`}
          />
          {(mode === "mask" || mode === "paint") && (
            <div className="pointer-events-none absolute inset-0 overflow-hidden">
              <div
                ref={brushRef}
                className="absolute hidden -translate-x-1/2 -translate-y-1/2 rounded-full border border-white shadow-[0_0_0_1px_rgba(0,0,0,0.6)]"
              />
            </div>
          )}
          {mode === "boxes" && !comparing && (boxes.length > 0 || draftBox) && (
            <div className="absolute inset-0 pointer-events-none">
              {[...boxes, ...(draftBox ? [boxFromDraft(draftBox)] : [])].map((box, idx) => (
                <div
                  key={idx}
                  style={{
                    left: `${(box.x / Math.max(1, imgDims.width)) * 100}%`,
                    top: `${(box.y / Math.max(1, imgDims.height)) * 100}%`,
                    width: `${(box.width / Math.max(1, imgDims.width)) * 100}%`,
                    height: `${(box.height / Math.max(1, imgDims.height)) * 100}%`,
                  }}
                  className="absolute border-2 border-white shadow-[0_0_0_1px_rgba(0,0,0,0.6)] bg-white/10"
                />
              ))}
            </div>
          )}
          {mode === "points" && !comparing && points.length > 0 && (
            <div className="absolute inset-0 pointer-events-none">
              {points.map((pt, idx) => (
                <div
                  key={idx}
                  style={{
                    left: `${(pt.x / Math.max(1, imgDims.width)) * 100}%`,
                    top: `${(pt.y / Math.max(1, imgDims.height)) * 100}%`,
                  }}
                  className={`absolute -translate-x-1/2 -translate-y-1/2 grid h-5 w-5 place-items-center rounded-full border-2 border-white bg-black/70 text-white shadow ${
                    pt.positive ? "" : "border-dashed"
                  }`}
                >
                  {pt.positive ? <Plus className="h-3 w-3" /> : <Minus className="h-3 w-3" />}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
