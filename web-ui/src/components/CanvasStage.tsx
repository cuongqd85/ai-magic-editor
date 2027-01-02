import React, { useCallback, useEffect, useRef, useState } from "react";
import { Eraser, Eye, Maximize2, MoveHorizontal, Search, Undo2, ZoomIn, ZoomOut } from "lucide-react";
import type {
  BatchBoxEntry,
  Box4,
  DocumentState,
  InpaintDrawMode,
  ProToolAction,
  ShapeItem,
  StudioMode,
  TextOperation,
} from "../types";
import { apiUrl } from "../api";

interface CanvasStageProps {
  doc: DocumentState | null;
  mode: StudioMode;
  zoomPct: number;
  onZoomChange: (pct: number) => void;
  focusBox: Box4 | null;
  pickingFocus: boolean;
  onTogglePickFocus: () => void;
  onSetFocusBox: (box: Box4 | null) => void;
  showCompare: boolean;
  onToggleCompare: () => void;
  previewDataUrl: string | null;
  previewViewTab: "after" | "split" | "map";
  onChangePreviewTab: (t: "after" | "split" | "map") => void;
  // Mode: command
  cmdDrawRoi: boolean;
  cmdRoiBox: Box4 | null;
  onChangeCmdRoi: (box: Box4 | null) => void;
  cmdOperations: TextOperation[];
  cmdScannedRegions: TextOperation[];
  cmdPlacementOverlay: {
    active: boolean;
    center_x: number;
    center_y: number;
    target_width: number;
  } | null;
  onDragCmdPlacement: (cx: number, cy: number) => void;
  // Mode: text (batch)
  batchBoxes: BatchBoxEntry[];
  selectedBoxId: string | null;
  onSelectBox: (id: string | null) => void;
  onAddBatchBox: (box: Box4) => void;
  onUpdateBatchBoxRect: (id: string, box: Box4) => void;
  // Mode: inpaint
  inpaintTool: InpaintDrawMode;
  inpaintBrushSize: number;
  onMaskChange: (dataUrl: string | null) => void;
  maskClearSignal: number;
  // Mode: composite
  compositePlacement: { center_x: number; center_y: number; target_width: number } | null;
  onUpdateCompositeRect: (cx: number, cy: number, width: number, box: Box4 | null) => void;
  // Mode: tools
  proAction: ProToolAction;
  proColorHex: string;
  proStrokeWidth: number;
  shapes: ShapeItem[];
  onAddShape: (s: ShapeItem) => void;
  onPickEyedropper: (x: number, y: number) => void;
  // Upload empty state
  onUploadFile: (file: File) => void;
}

export const CanvasStage: React.FC<CanvasStageProps> = ({
  doc,
  mode,
  zoomPct,
  onZoomChange,
  focusBox,
  pickingFocus,
  onTogglePickFocus,
  onSetFocusBox,
  showCompare,
  onToggleCompare,
  previewDataUrl,
  previewViewTab,
  onChangePreviewTab,
  cmdDrawRoi,
  cmdRoiBox,
  onChangeCmdRoi,
  cmdOperations,
  cmdScannedRegions,
  cmdPlacementOverlay,
  onDragCmdPlacement,
  batchBoxes,
  selectedBoxId,
  onSelectBox,
  onAddBatchBox,
  onUpdateBatchBoxRect,
  inpaintTool,
  inpaintBrushSize,
  onMaskChange,
  maskClearSignal,
  compositePlacement,
  onUpdateCompositeRect,
  proAction,
  proColorHex,
  proStrokeWidth,
  shapes,
  onAddShape,
  onPickEyedropper,
  onUploadFile,
}) => {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const baseCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayRef = useRef<HTMLDivElement | null>(null);

  const [stageSize, setStageSize] = useState({ w: 900, h: 640 });
  const [activeImgEl, setActiveImgEl] = useState<HTMLImageElement | null>(null);
  const [origImgEl, setOrigImgEl] = useState<HTMLImageElement | null>(null);
  const [splitPct, setSplitPct] = useState(50);
  const [draggingSplit, setDraggingSplit] = useState(false);

  // Interactive drawing state in native image coordinates
  const [dragState, setDragState] = useState<{
    kind: "new-rect" | "new-line" | "move-box" | "resize-box" | "move-placement" | "inpaint-brush";
    startX: number;
    startY: number;
    curX: number;
    curY: number;
    boxId?: string;
    origBox?: Box4;
  } | null>(null);
  const [polyPts, setPolyPts] = useState<Array<{ x: number; y: number }>>([]);
  const [maskHistory, setMaskHistory] = useState<ImageData[]>([]);
  const [isDragOver, setIsDragOver] = useState(false);

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        setStageSize({
          w: Math.max(320, entry.contentRect.width),
          h: Math.max(300, entry.contentRect.height),
        });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Load active & original images when doc changes
  useEffect(() => {
    if (!doc) {
      setActiveImgEl(null);
      setOrigImgEl(null);
      return;
    }
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (!cancelled) setActiveImgEl(img);
    };
    img.src = apiUrl(doc.active_image_url);

    const oImg = new Image();
    oImg.crossOrigin = "anonymous";
    oImg.onload = () => {
      if (!cancelled) setOrigImgEl(oImg);
    };
    oImg.src = apiUrl(doc.original_image_url);

    return () => {
      cancelled = true;
    };
  }, [doc]);

  // Compute viewport slice (full image or focusBox)
  const docW = doc?.width || 1;
  const docH = doc?.height || 1;
  const vx1 = focusBox ? Math.max(0, Math.min(docW - 20, focusBox[0])) : 0;
  const vy1 = focusBox ? Math.max(0, Math.min(docH - 20, focusBox[1])) : 0;
  const vx2 = focusBox ? Math.max(vx1 + 20, Math.min(docW, focusBox[2])) : docW;
  const vy2 = focusBox ? Math.max(vy1 + 20, Math.min(docH, focusBox[3])) : docH;
  const viewW = vx2 - vx1;
  const viewH = vy2 - vy1;

  const fitScale = Math.min((stageSize.w - 56) / Math.max(1, viewW), (stageSize.h - 110) / Math.max(1, viewH), 1);
  const effectiveScale = fitScale * (zoomPct / 100);
  const displayW = Math.max(120, Math.round(viewW * effectiveScale));
  const displayH = Math.max(120, Math.round(viewH * effectiveScale));

  // Paint active document slice onto base <canvas>
  useEffect(() => {
    const cvs = baseCanvasRef.current;
    if (!cvs || !activeImgEl) return;
    cvs.width = viewW;
    cvs.height = viewH;
    const ctx = cvs.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, viewW, viewH);
    ctx.drawImage(activeImgEl, vx1, vy1, viewW, viewH, 0, 0, viewW, viewH);
  }, [activeImgEl, vx1, vy1, viewW, viewH]);

  // Initialize / clear inpaint mask canvas
  useEffect(() => {
    const mCvs = maskCanvasRef.current;
    if (!mCvs || !doc) return;
    mCvs.width = doc.width;
    mCvs.height = doc.height;
    const ctx = mCvs.getContext("2d");
    ctx?.clearRect(0, 0, doc.width, doc.height);
    setMaskHistory([]);
    setPolyPts([]);
    onMaskChange(null);
  }, [doc?.doc_id, doc?.revision, maskClearSignal]);

  const toNativeCoords = useCallback(
    (clientX: number, clientY: number): { x: number; y: number } => {
      const box = overlayRef.current?.getBoundingClientRect();
      if (!box) return { x: 0, y: 0 };
      const rx = Math.max(0, Math.min(1, (clientX - box.left) / Math.max(1, box.width)));
      const ry = Math.max(0, Math.min(1, (clientY - box.top) / Math.max(1, box.height)));
      return {
        x: Math.round(vx1 + rx * viewW),
        y: Math.round(vy1 + ry * viewH),
      };
    },
    [vx1, vy1, viewW, viewH],
  );

  const emitMaskUrl = useCallback(() => {
    const mCvs = maskCanvasRef.current;
    if (!mCvs) return;
    onMaskChange(mCvs.toDataURL("image/png"));
  }, [onMaskChange]);

  const pushMaskSnapshot = useCallback(() => {
    const mCvs = maskCanvasRef.current;
    if (!mCvs) return;
    const ctx = mCvs.getContext("2d");
    if (!ctx) return;
    const snap = ctx.getImageData(0, 0, mCvs.width, mCvs.height);
    setMaskHistory((prev) => [...prev.slice(-14), snap]);
  }, []);

  const handleUndoMask = () => {
    const mCvs = maskCanvasRef.current;
    if (!mCvs || maskHistory.length === 0) return;
    const ctx = mCvs.getContext("2d");
    if (!ctx) return;
    const prev = maskHistory[maskHistory.length - 1];
    ctx.putImageData(prev, 0, 0);
    setMaskHistory((h) => h.slice(0, -1));
    emitMaskUrl();
  };

  const handleClearMask = () => {
    const mCvs = maskCanvasRef.current;
    if (!mCvs) return;
    const ctx = mCvs.getContext("2d");
    ctx?.clearRect(0, 0, mCvs.width, mCvs.height);
    setMaskHistory([]);
    setPolyPts([]);
    onMaskChange(null);
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!doc) return;
    if (e.button !== 0) return;
    const pt = toNativeCoords(e.clientX, e.clientY);

    if (pickingFocus) {
      e.currentTarget.setPointerCapture(e.pointerId);
      setDragState({ kind: "new-rect", startX: pt.x, startY: pt.y, curX: pt.x, curY: pt.y });
      return;
    }

    if (mode === "command") {
      if (cmdPlacementOverlay?.active) {
        const hw = Math.max(24, cmdPlacementOverlay.target_width / 2);
        if (Math.abs(pt.x - cmdPlacementOverlay.center_x) <= hw && Math.abs(pt.y - cmdPlacementOverlay.center_y) <= hw) {
          e.currentTarget.setPointerCapture(e.pointerId);
          setDragState({ kind: "move-placement", startX: pt.x, startY: pt.y, curX: pt.x, curY: pt.y });
          return;
        }
      }
      if (cmdDrawRoi) {
        e.currentTarget.setPointerCapture(e.pointerId);
        setDragState({ kind: "new-rect", startX: pt.x, startY: pt.y, curX: pt.x, curY: pt.y });
      }
      return;
    }

    if (mode === "text") {
      // Check resize handle or box hit first (reverse order so topmost wins)
      for (let i = batchBoxes.length - 1; i >= 0; i--) {
        const b = batchBoxes[i];
        const [bx1, by1, bx2, by2] = b.box;
        const tol = Math.max(10, Math.round(12 / Math.max(0.25, effectiveScale)));
        if (Math.abs(pt.x - bx2) <= tol && Math.abs(pt.y - by2) <= tol) {
          onSelectBox(b.id);
          e.currentTarget.setPointerCapture(e.pointerId);
          setDragState({
            kind: "resize-box",
            boxId: b.id,
            origBox: b.box,
            startX: pt.x,
            startY: pt.y,
            curX: pt.x,
            curY: pt.y,
          });
          return;
        }
        if (pt.x >= bx1 && pt.x <= bx2 && pt.y >= by1 && pt.y <= by2) {
          onSelectBox(b.id);
          e.currentTarget.setPointerCapture(e.pointerId);
          setDragState({
            kind: "move-box",
            boxId: b.id,
            origBox: b.box,
            startX: pt.x,
            startY: pt.y,
            curX: pt.x,
            curY: pt.y,
          });
          return;
        }
      }
      e.currentTarget.setPointerCapture(e.pointerId);
      setDragState({ kind: "new-rect", startX: pt.x, startY: pt.y, curX: pt.x, curY: pt.y });
      return;
    }

    if (mode === "inpaint") {
      if (inpaintTool === "polygon") {
        // Close polygon if clicking close to first vertex and >= 3 points
        if (polyPts.length >= 3) {
          const first = polyPts[0];
          const dist = Math.hypot(pt.x - first.x, pt.y - first.y);
          if (dist <= Math.max(14, 18 / Math.max(0.25, effectiveScale))) {
            const mCvs = maskCanvasRef.current;
            const ctx = mCvs?.getContext("2d");
            if (ctx) {
              pushMaskSnapshot();
              ctx.fillStyle = "rgba(255, 59, 92, 0.72)";
              ctx.beginPath();
              ctx.moveTo(polyPts[0].x, polyPts[0].y);
              for (let i = 1; i < polyPts.length; i++) ctx.lineTo(polyPts[i].x, polyPts[i].y);
              ctx.closePath();
              ctx.fill();
              emitMaskUrl();
            }
            setPolyPts([]);
            return;
          }
        }
        setPolyPts((prev) => [...prev, pt]);
        return;
      }

      if (inpaintTool === "freedraw") {
        e.currentTarget.setPointerCapture(e.pointerId);
        pushMaskSnapshot();
        const mCvs = maskCanvasRef.current;
        const ctx = mCvs?.getContext("2d");
        if (ctx) {
          ctx.strokeStyle = "rgba(255, 59, 92, 0.75)";
          ctx.fillStyle = "rgba(255, 59, 92, 0.75)";
          ctx.lineCap = "round";
          ctx.lineJoin = "round";
          const radius = Math.max(2, (inpaintBrushSize / Math.max(0.25, effectiveScale)) * 0.5);
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
          ctx.fill();
        }
        setDragState({ kind: "inpaint-brush", startX: pt.x, startY: pt.y, curX: pt.x, curY: pt.y });
        return;
      }

      if (inpaintTool === "rect") {
        e.currentTarget.setPointerCapture(e.pointerId);
        setDragState({ kind: "new-rect", startX: pt.x, startY: pt.y, curX: pt.x, curY: pt.y });
      }
      return;
    }

    if (mode === "composite") {
      e.currentTarget.setPointerCapture(e.pointerId);
      setDragState({ kind: "new-rect", startX: pt.x, startY: pt.y, curX: pt.x, curY: pt.y });
      return;
    }

    if (mode === "tools") {
      if (proAction === "eyedropper") {
        onPickEyedropper(pt.x, pt.y);
        return;
      }
      e.currentTarget.setPointerCapture(e.pointerId);
      const kind = proAction === "line" || proAction === "arrow" ? "new-line" : "new-rect";
      setDragState({ kind, startX: pt.x, startY: pt.y, curX: pt.x, curY: pt.y });
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragState) return;
    const pt = toNativeCoords(e.clientX, e.clientY);

    if (dragState.kind === "inpaint-brush") {
      const mCvs = maskCanvasRef.current;
      const ctx = mCvs?.getContext("2d");
      if (ctx) {
        ctx.strokeStyle = "rgba(255, 59, 92, 0.75)";
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.lineWidth = Math.max(4, inpaintBrushSize / Math.max(0.25, effectiveScale));
        ctx.beginPath();
        ctx.moveTo(dragState.curX, dragState.curY);
        ctx.lineTo(pt.x, pt.y);
        ctx.stroke();
      }
    } else if (dragState.kind === "move-placement") {
      onDragCmdPlacement(pt.x, pt.y);
    }

    setDragState((prev) => (prev ? { ...prev, curX: pt.x, curY: pt.y } : null));
  };

  const handlePointerUp = () => {
    if (!dragState || !doc) return;
    const x1 = Math.max(0, Math.min(dragState.startX, dragState.curX));
    const y1 = Math.max(0, Math.min(dragState.startY, dragState.curY));
    const x2 = Math.min(docW, Math.max(dragState.startX, dragState.curX));
    const y2 = Math.min(docH, Math.max(dragState.startY, dragState.curY));

    if (dragState.kind === "inpaint-brush") {
      emitMaskUrl();
    } else if (dragState.kind === "new-rect") {
      if (x2 - x1 >= 8 && y2 - y1 >= 8) {
        const rect: Box4 = [x1, y1, x2, y2];
        if (pickingFocus) {
          onSetFocusBox(rect);
        } else if (mode === "command" && cmdDrawRoi) {
          onChangeCmdRoi(rect);
        } else if (mode === "text") {
          onAddBatchBox(rect);
        } else if (mode === "inpaint" && inpaintTool === "rect") {
          const mCvs = maskCanvasRef.current;
          const ctx = mCvs?.getContext("2d");
          if (ctx) {
            pushMaskSnapshot();
            ctx.fillStyle = "rgba(255, 59, 92, 0.72)";
            ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
            emitMaskUrl();
          }
        } else if (mode === "composite") {
          onUpdateCompositeRect(Math.round((x1 + x2) / 2), Math.round((y1 + y2) / 2), Math.max(24, x2 - x1), rect);
        } else if (mode === "tools") {
          onAddShape({ type: "rect", box: rect });
        }
      }
    } else if (dragState.kind === "new-line") {
      if (Math.hypot(dragState.curX - dragState.startX, dragState.curY - dragState.startY) >= 8) {
        onAddShape({
          type: "line",
          x1: dragState.startX,
          y1: dragState.startY,
          x2: dragState.curX,
          y2: dragState.curY,
        });
      }
    } else if (dragState.kind === "move-box" && dragState.boxId && dragState.origBox) {
      const dx = dragState.curX - dragState.startX;
      const dy = dragState.curY - dragState.startY;
      const [ox1, oy1, ox2, oy2] = dragState.origBox;
      const bw = ox2 - ox1;
      const bh = oy2 - oy1;
      const nx1 = Math.max(0, Math.min(docW - bw, ox1 + dx));
      const ny1 = Math.max(0, Math.min(docH - bh, oy1 + dy));
      if (Math.abs(dx) > 2 || Math.abs(dy) > 2) {
        onUpdateBatchBoxRect(dragState.boxId, [nx1, ny1, nx1 + bw, ny1 + bh]);
      }
    } else if (dragState.kind === "resize-box" && dragState.boxId && dragState.origBox) {
      const [ox1, oy1] = dragState.origBox;
      const nx2 = Math.min(docW, Math.max(ox1 + 12, dragState.curX));
      const ny2 = Math.min(docH, Math.max(oy1 + 12, dragState.curY));
      onUpdateBatchBoxRect(dragState.boxId, [ox1, oy1, nx2, ny2]);
    }

    setDragState(null);
  };

  // Empty Dropzone
  if (!doc) {
    return (
      <main
        ref={stageRef}
        className="studio-stage flex items-center justify-center p-6"
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragOver(true);
        }}
        onDragLeave={() => setIsDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragOver(false);
          const f = e.dataTransfer.files?.[0];
          if (f) onUploadFile(f);
        }}
      >
        <div
          className="max-w-xl w-full rounded-2xl border-2 border-dashed p-8 text-center space-y-4 transition-colors"
          style={{
            background: "var(--bg-surface)",
            borderColor: isDragOver ? "var(--accent-primary)" : "var(--border-subtle)",
          }}
        >
          <div
            className="w-12 h-12 mx-auto rounded-2xl flex items-center justify-center text-xl font-bold"
            style={{ background: "var(--bg-elevated)", color: "var(--accent-primary)" }}
          >
            ✨
          </div>
          <div className="space-y-1.5">
            <h2 className="text-base font-semibold">Tải tài liệu hoặc ảnh vào Studio</h2>
            <p className="text-xs leading-relaxed" style={{ color: "var(--text-secondary)" }}>
              Kéo thả file <strong>PNG, JPG, WEBP</strong> hoặc <strong>PDF nhiều trang</strong> vào đây.
              Hỗ trợ đọc trực tiếp lớp chữ gốc PDF (0 Token), Auto-Deskew ảnh chụp nghiêng, sửa chữ chuẩn Baseline và tách nền con dấu.
            </p>
          </div>
          <label
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl text-xs font-semibold cursor-pointer"
            style={{ background: "var(--accent-primary)", color: "var(--accent-primary-ink)" }}
          >
            Chọn tệp từ máy tính
            <input
              type="file"
              accept=".png,.jpg,.jpeg,.webp,.pdf"
              className="sr-only"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onUploadFile(f);
                e.target.value = "";
              }}
            />
          </label>
        </div>
      </main>
    );
  }

  // Split Compare mode (either global Before/After toggle OR AI preview split tab)
  const showingPreviewImage = Boolean(previewDataUrl && (mode !== "command" || previewViewTab !== "map"));
  const showSplitOverlay =
    (showCompare && origImgEl) || (Boolean(previewDataUrl) && mode === "command" && previewViewTab === "split");

  const splitBeforeSrc =
    mode === "command" && previewDataUrl && previewViewTab === "split"
      ? apiUrl(doc.active_image_url)
      : apiUrl(doc.original_image_url);
  const splitAfterSrc =
    mode === "command" && previewDataUrl && previewViewTab === "split"
      ? previewDataUrl
      : previewDataUrl || apiUrl(doc.active_image_url);

  const cursorStyle = pickingFocus
    ? "crosshair"
    : mode === "tools" && proAction === "eyedropper"
      ? "crosshair"
      : mode === "inpaint"
        ? "crosshair"
        : mode === "text" || mode === "composite" || (mode === "command" && cmdDrawRoi)
          ? "crosshair"
          : "default";

  return (
    <main ref={stageRef} className="studio-stage relative flex flex-col overflow-hidden">
      {/* Floating Top Canvas Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2 border-b" style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}>
        <div className="flex items-center gap-1.5 text-xs">
          <button
            type="button"
            onClick={() => onZoomChange(Math.max(50, zoomPct - 25))}
            aria-label="Thu nhỏ"
            className="p-1.5 rounded-lg border cursor-pointer"
            style={{ borderColor: "var(--border-subtle)", background: "var(--bg-elevated)" }}
          >
            <ZoomOut className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
          {[100, 150, 200].map((pct) => (
            <button
              key={pct}
              type="button"
              onClick={() => onZoomChange(pct)}
              className="px-2 py-1 rounded-md text-[11px] font-semibold mono-code cursor-pointer"
              style={{
                background: zoomPct === pct ? "var(--accent-primary)" : "var(--bg-elevated)",
                color: zoomPct === pct ? "var(--accent-primary-ink)" : "var(--text-primary)",
              }}
            >
              {pct === 100 ? "Vừa khung" : `${pct}%`}
            </button>
          ))}
          <button
            type="button"
            onClick={() => onZoomChange(Math.min(300, zoomPct + 25))}
            aria-label="Phóng to"
            className="p-1.5 rounded-lg border cursor-pointer"
            style={{ borderColor: "var(--border-subtle)", background: "var(--bg-elevated)" }}
          >
            <ZoomIn className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
          <span className="mono-code text-[11px] px-1.5" style={{ color: "var(--text-secondary)" }}>
            {zoomPct}%
          </span>
        </div>

        <div className="flex items-center gap-1.5 text-xs">
          {mode === "command" && previewDataUrl && (
            <div className="flex rounded-lg border overflow-hidden" style={{ borderColor: "var(--border-subtle)" }}>
              {(
                [
                  ["after", "Xem sau sửa"],
                  ["split", "Chia đôi"],
                  ["map", "Bản đồ vùng"],
                ] as const
              ).map(([k, lbl]) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => onChangePreviewTab(k)}
                  className="px-2.5 py-1 text-[11px] font-medium cursor-pointer"
                  style={{
                    background: previewViewTab === k ? "var(--accent-primary)" : "var(--bg-elevated)",
                    color: previewViewTab === k ? "var(--accent-primary-ink)" : "var(--text-primary)",
                  }}
                >
                  {lbl}
                </button>
              ))}
            </div>
          )}

          {mode === "inpaint" && (
            <>
              <button
                type="button"
                onClick={handleUndoMask}
                disabled={maskHistory.length === 0}
                className="px-2.5 py-1 rounded-lg border text-[11px] flex items-center gap-1 cursor-pointer disabled:opacity-40"
                style={{ borderColor: "var(--border-subtle)", background: "var(--bg-elevated)" }}
              >
                <Undo2 className="w-3 h-3" aria-hidden="true" /> Hoàn tác nét
              </button>
              <button
                type="button"
                onClick={handleClearMask}
                className="px-2.5 py-1 rounded-lg border text-[11px] flex items-center gap-1 cursor-pointer"
                style={{ borderColor: "var(--border-subtle)", background: "var(--bg-elevated)" }}
              >
                <Eraser className="w-3 h-3" aria-hidden="true" /> Xóa mask
              </button>
            </>
          )}

          {focusBox ? (
            <button
              type="button"
              onClick={() => onSetFocusBox(null)}
              className="px-2.5 py-1 rounded-lg text-[11px] font-semibold flex items-center gap-1 cursor-pointer"
              style={{ background: "var(--accent-secondary)", color: "#082f49" }}
            >
              <Maximize2 className="w-3 h-3" aria-hidden="true" /> Thoát Focus Crop
            </button>
          ) : (
            <button
              type="button"
              onClick={onTogglePickFocus}
              className="px-2.5 py-1 rounded-lg border text-[11px] font-medium flex items-center gap-1 cursor-pointer"
              style={{
                borderColor: pickingFocus ? "var(--status-ok)" : "var(--border-subtle)",
                background: pickingFocus ? "var(--status-ok)" : "var(--bg-elevated)",
                color: pickingFocus ? "#052e16" : "var(--text-primary)",
              }}
            >
              <Search className="w-3 h-3" aria-hidden="true" /> {pickingFocus ? "Đang khoanh vùng..." : "Kính lúp"}
            </button>
          )}

          <button
            type="button"
            disabled={!doc.can_undo}
            onClick={onToggleCompare}
            className="px-2.5 py-1 rounded-lg border text-[11px] font-medium flex items-center gap-1 cursor-pointer disabled:opacity-40"
            style={{
              borderColor: showCompare ? "var(--accent-primary)" : "var(--border-subtle)",
              background: showCompare ? "var(--accent-primary)" : "var(--bg-elevated)",
              color: showCompare ? "var(--accent-primary-ink)" : "var(--text-primary)",
            }}
          >
            <Eye className="w-3 h-3" aria-hidden="true" /> So sánh
          </button>
        </div>
      </div>

      {/* Scrollable Canvas Desk */}
      <div className="studio-scroll flex-1 flex items-center justify-center p-5">
        {showSplitOverlay ? (
          <div
            className="relative select-none rounded-lg overflow-hidden shadow-2xl border"
            style={{ width: displayW, height: displayH, borderColor: "var(--border-subtle)" }}
            onPointerMove={(e) => {
              if (!draggingSplit) return;
              const rect = e.currentTarget.getBoundingClientRect();
              const pct = Math.max(0, Math.min(100, ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100));
              setSplitPct(Math.round(pct));
            }}
            onPointerUp={() => setDraggingSplit(false)}
          >
            <img
              src={splitAfterSrc}
              alt="Bản sau chỉnh sửa"
              className="block w-full h-full object-contain pointer-events-none"
            />
            <div
              className="absolute inset-0 overflow-hidden pointer-events-none"
              style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
            >
              <img src={splitBeforeSrc} alt="Bản gốc trước khi sửa" className="block w-full h-full object-contain" />
            </div>
            <div
              role="slider"
              aria-label="Thanh chia đôi so sánh trước và sau"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={splitPct}
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "ArrowLeft") setSplitPct((p) => Math.max(0, p - 5));
                if (e.key === "ArrowRight") setSplitPct((p) => Math.min(100, p + 5));
              }}
              onPointerDown={(e) => {
                e.currentTarget.setPointerCapture(e.pointerId);
                setDraggingSplit(true);
              }}
              className="absolute inset-y-0 w-1 cursor-ew-resize flex items-center justify-center"
              style={{ left: `${splitPct}%`, background: "var(--accent-primary)" }}
            >
              <div
                className="w-7 h-7 rounded-full flex items-center justify-center shadow-lg"
                style={{ background: "var(--accent-primary)", color: "var(--accent-primary-ink)" }}
              >
                <MoveHorizontal className="w-4 h-4" aria-hidden="true" />
              </div>
            </div>
          </div>
        ) : (
          <div
            ref={overlayRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            className="relative shadow-2xl rounded-sm overflow-hidden select-none touch-none border"
            style={{
              width: displayW,
              height: displayH,
              cursor: cursorStyle,
              borderColor: "var(--border-subtle)",
              background: "#ffffff",
            }}
          >
            {showingPreviewImage && previewDataUrl ? (
              <img
                src={previewDataUrl}
                alt="Xem trước kết quả"
                className="block w-full h-full object-contain pointer-events-none"
              />
            ) : (
              <canvas
                ref={baseCanvasRef}
                className="block w-full h-full pointer-events-none"
              />
            )}

            {/* Inpaint live mask layer */}
            {mode === "inpaint" && !showingPreviewImage && (
              <canvas
                ref={maskCanvasRef}
                className="absolute inset-0 w-full h-full pointer-events-none"
                style={{
                  transform: focusBox
                    ? `translate(${(-vx1 / viewW) * 100}%, ${(-vy1 / viewH) * 100}%) scale(${docW / viewW}, ${docH / viewH})`
                    : undefined,
                  transformOrigin: "top left",
                }}
              />
            )}

            {/* Vector SVG Overlay for Boxes, ROI, Polygon, Shapes, Placement */}
            <svg
              viewBox={`${vx1} ${vy1} ${viewW} ${viewH}`}
              className="absolute inset-0 w-full h-full pointer-events-none"
            >
              {/* AI Command ROI */}
              {mode === "command" && cmdRoiBox && (
                <rect
                  x={cmdRoiBox[0]}
                  y={cmdRoiBox[1]}
                  width={cmdRoiBox[2] - cmdRoiBox[0]}
                  height={cmdRoiBox[3] - cmdRoiBox[1]}
                  fill="rgba(16, 185, 129, 0.14)"
                  stroke="#10B981"
                  strokeWidth={Math.max(2, viewW * 0.0025)}
                />
              )}

              {/* AI Command Planned Ops / Scanned Regions */}
              {mode === "command" &&
                cmdOperations.map((op, idx) => {
                  if (!op.enabled) return null;
                  const b = op.orig_box || op.box;
                  const isErase = op.action === "erase" || !op.text?.trim();
                  const col = isErase ? "#EF4444" : "#7C5CFF";
                  return (
                    <g key={`op_${idx}`}>
                      <rect
                        x={b[0]}
                        y={b[1]}
                        width={b[2] - b[0]}
                        height={b[3] - b[1]}
                        fill={`${col}28`}
                        stroke={col}
                        strokeWidth={Math.max(2, viewW * 0.0025)}
                      />
                    </g>
                  );
                })}

              {mode === "command" &&
                cmdOperations.length === 0 &&
                cmdScannedRegions.map((reg, idx) => {
                  const b = reg.box;
                  const col = reg.selected ? "#10B981" : "#38BDF8";
                  return (
                    <rect
                      key={`sc_${idx}`}
                      x={b[0]}
                      y={b[1]}
                      width={b[2] - b[0]}
                      height={b[3] - b[1]}
                      fill={`${col}22`}
                      stroke={col}
                      strokeWidth={Math.max(1.5, viewW * 0.002)}
                    />
                  );
                })}

              {/* AI Placement Marker */}
              {mode === "command" && cmdPlacementOverlay?.active && (
                <g>
                  <rect
                    x={cmdPlacementOverlay.center_x - cmdPlacementOverlay.target_width / 2}
                    y={cmdPlacementOverlay.center_y - cmdPlacementOverlay.target_width / 2}
                    width={cmdPlacementOverlay.target_width}
                    height={cmdPlacementOverlay.target_width}
                    fill="rgba(56, 189, 248, 0.14)"
                    stroke="#38BDF8"
                    strokeDasharray="6 4"
                    strokeWidth={Math.max(2, viewW * 0.0025)}
                  />
                  <circle
                    cx={cmdPlacementOverlay.center_x}
                    cy={cmdPlacementOverlay.center_y}
                    r={Math.max(5, viewW * 0.006)}
                    fill="#38BDF8"
                  />
                </g>
              )}

              {/* Batch Text Boxes */}
              {mode === "text" &&
                batchBoxes.map((b, idx) => {
                  const [bx1, by1, bx2, by2] = b.box;
                  const isSel = b.id === selectedBoxId;
                  const sw = Math.max(2, viewW * 0.0025);
                  const hs = Math.max(8, viewW * 0.009);
                  const displayBox: Box4 =
                    dragState?.boxId === b.id && dragState.kind === "move-box"
                      ? [
                          bx1 + (dragState.curX - dragState.startX),
                          by1 + (dragState.curY - dragState.startY),
                          bx2 + (dragState.curX - dragState.startX),
                          by2 + (dragState.curY - dragState.startY),
                        ]
                      : dragState?.boxId === b.id && dragState.kind === "resize-box"
                        ? [bx1, by1, Math.max(bx1 + 12, dragState.curX), Math.max(by1 + 12, dragState.curY)]
                        : b.box;

                  return (
                    <g key={b.id}>
                      <rect
                        x={displayBox[0]}
                        y={displayBox[1]}
                        width={displayBox[2] - displayBox[0]}
                        height={displayBox[3] - displayBox[1]}
                        fill={isSel ? "rgba(124, 92, 255, 0.22)" : "rgba(124, 92, 255, 0.12)"}
                        stroke={isSel ? "#6D28D9" : "#8B5CF6"}
                        strokeWidth={isSel ? sw * 1.4 : sw}
                      />
                      <text
                        x={displayBox[0] + 4}
                        y={Math.max(vy1 + 14, displayBox[1] - 4)}
                        fill="#6D28D9"
                        fontSize={Math.max(12, Math.round(viewW * 0.015))}
                        fontWeight="bold"
                      >
                        #{idx + 1}
                      </text>
                      {isSel && (
                        <rect
                          x={displayBox[2] - hs / 2}
                          y={displayBox[3] - hs / 2}
                          width={hs}
                          height={hs}
                          fill="#FFFFFF"
                          stroke="#6D28D9"
                          strokeWidth={sw}
                        />
                      )}
                    </g>
                  );
                })}

              {/* Composite target marker */}
              {mode === "composite" && compositePlacement && (
                <rect
                  x={compositePlacement.center_x - compositePlacement.target_width / 2}
                  y={compositePlacement.center_y - compositePlacement.target_width / 2}
                  width={compositePlacement.target_width}
                  height={compositePlacement.target_width}
                  fill="rgba(56, 189, 248, 0.16)"
                  stroke="#38BDF8"
                  strokeWidth={Math.max(2, viewW * 0.0025)}
                />
              )}

              {/* Inpaint polygon preview */}
              {mode === "inpaint" && inpaintTool === "polygon" && polyPts.length > 0 && (
                <g>
                  <polyline
                    points={polyPts.map((p) => `${p.x},${p.y}`).join(" ")}
                    fill="none"
                    stroke="#EF4444"
                    strokeWidth={Math.max(2, viewW * 0.0025)}
                  />
                  {polyPts.map((p, i) => (
                    <circle
                      key={i}
                      cx={p.x}
                      cy={p.y}
                      r={Math.max(4, viewW * 0.005)}
                      fill={i === 0 ? "#10B981" : "#EF4444"}
                    />
                  ))}
                </g>
              )}

              {/* Pro Tools Shapes */}
              {mode === "tools" &&
                shapes.map((s, idx) => {
                  const sw = Math.max(proStrokeWidth, viewW * 0.0025);
                  if (s.type === "rect" && s.box) {
                    const [sx1, sy1, sx2, sy2] = s.box;
                    return (
                      <rect
                        key={idx}
                        x={sx1}
                        y={sy1}
                        width={sx2 - sx1}
                        height={sy2 - sy1}
                        fill={proAction === "fill_rect" ? `${proColorHex}66` : "none"}
                        stroke={proAction === "fill_rect" ? "#10B981" : proColorHex}
                        strokeWidth={sw}
                      />
                    );
                  }
                  if (s.type === "line" && s.x1 !== undefined && s.y1 !== undefined && s.x2 !== undefined && s.y2 !== undefined) {
                    return (
                      <line
                        key={idx}
                        x1={s.x1}
                        y1={s.y1}
                        x2={s.x2}
                        y2={s.y2}
                        stroke={proColorHex}
                        strokeWidth={sw}
                      />
                    );
                  }
                  return null;
                })}

              {/* Live rubber-band rectangle or line */}
              {dragState && dragState.kind === "new-rect" && (
                <rect
                  x={Math.min(dragState.startX, dragState.curX)}
                  y={Math.min(dragState.startY, dragState.curY)}
                  width={Math.abs(dragState.curX - dragState.startX)}
                  height={Math.abs(dragState.curY - dragState.startY)}
                  fill={pickingFocus || cmdDrawRoi ? "rgba(16, 185, 129, 0.2)" : "rgba(124, 92, 255, 0.2)"}
                  stroke={pickingFocus || cmdDrawRoi ? "#10B981" : "#7C5CFF"}
                  strokeDasharray="6 4"
                  strokeWidth={Math.max(2, viewW * 0.0025)}
                />
              )}
              {dragState && dragState.kind === "new-line" && (
                <line
                  x1={dragState.startX}
                  y1={dragState.startY}
                  x2={dragState.curX}
                  y2={dragState.curY}
                  stroke={proColorHex}
                  strokeWidth={Math.max(proStrokeWidth, viewW * 0.0025)}
                />
              )}
            </svg>
          </div>
        )}
      </div>

      {/* Bottom Status Bar */}
      <div
        className="px-4 py-1.5 border-t flex items-center justify-between text-[11px]"
        style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)", color: "var(--text-secondary)" }}
      >
        <div className="mono-code truncate">
          {doc.doc_type === "pdf"
            ? `PDF Trang ${doc.current_page + 1}/${doc.page_count} • ${doc.has_pdf_text_layer ? "Lớp chữ gốc" : "PDF Scan"}`
            : "Ảnh"}
          {" • "}
          {doc.width}×{doc.height} px
          {focusBox ? ` • Focus [${focusBox.join(", ")}]` : ""}
        </div>
        <div className="truncate">{doc.doc_name}</div>
      </div>
    </main>
  );
};
