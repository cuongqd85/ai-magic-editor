import React, { useCallback, useEffect, useState } from "react";
import {
  Download,
  Eraser,
  FileImage,
  Layers,
  Monitor,
  Moon,
  Pipette,
  Redo2,
  RotateCcw,
  Settings,
  Sparkles,
  Sun,
  Type,
  Undo2,
  Upload,
} from "lucide-react";
import * as api from "./api";
import { CanvasStage } from "./components/CanvasStage";
import { InspectorPanel } from "./components/InspectorPanel";
import { SettingsDialog } from "./components/SettingsDialog";
import type {
  AppConfig,
  BatchBoxEntry,
  Box4,
  DocumentState,
  InpaintDrawMode,
  InpaintEngine,
  PlacementOption,
  ProToolAction,
  ShapeItem,
  StudioMode,
  TextOperation,
  ThemeChoice,
} from "./types";

function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("Không đọc được file ảnh."));
    reader.readAsDataURL(file);
  });
}

function makeDefaultBatchBox(
  id: string,
  box: Box4,
  enriched: Record<string, unknown>,
  source: "canvas" | "manual",
  defaultFont: string,
): BatchBoxEntry {
  const src = String(enriched.source || "cv_pixel");
  const estNoise = Number(enriched.est_noise || 0);
  const estBlur = Number(enriched.est_blur || 0);
  const isScan = src !== "pdf_native" && estNoise >= 1.8;
  return {
    id,
    source,
    detect_source: src,
    pdf_font_raw: String(enriched.pdf_font_raw || ""),
    enabled: true,
    box,
    text: String(enriched.text || ""),
    font_name: String(enriched.font_name || defaultFont),
    font_size_px: Number(enriched.font_size_px || 20),
    bold: Boolean(enriched.bold),
    italic: Boolean(enriched.italic),
    text_color_hex: String(enriched.text_color_hex || "#111111"),
    bg_color_hex: String(enriched.bg_color_hex || "#FFFFFF"),
    align: (enriched.align as "left" | "center" | "right") || "left",
    opacity_pct: 100,
    rotation_deg: Number(enriched.rotation_deg || 0),
    offset_x: 0,
    offset_y: 0,
    line_spacing: 4,
    letter_spacing: 0,
    auto_fit: false,
    highlight_bg: false,
    highlight_color_hex: String(enriched.bg_color_hex || "#FFFFFF"),
    highlight_pad_px: 3,
    bg_mode: "stroke_inpaint",
    ink_box: (enriched.ink_box as Box4 | null) || null,
    baseline_y: enriched.baseline_y !== undefined && enriched.baseline_y !== null ? Number(enriched.baseline_y) : null,
    use_exact_baseline: true,
    ink_blend: isScan ? "multiply" : "normal",
    realism_blur: isScan ? estBlur : 0,
    realism_grain: isScan ? estNoise : 0,
  };
}

export default function App() {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [doc, setDoc] = useState<DocumentState | null>(null);
  const [mode, setMode] = useState<StudioMode>("command");
  const [theme, setTheme] = useState<ThemeChoice>(() => {
    try {
      const saved = localStorage.getItem("ai-magic-theme");
      if (saved === "light" || saved === "dark") return saved;
    } catch {
      /* ignore */
    }
    return "auto";
  });

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [toast, setToast] = useState<{ msg: string; tone: "ok" | "warn" | "err" } | null>(null);
  const [providerNote, setProviderNote] = useState("");
  const [dpi, setDpi] = useState(200);

  // Canvas view state
  const [zoomPct, setZoomPct] = useState(100);
  const [focusBox, setFocusBox] = useState<Box4 | null>(null);
  const [pickingFocus, setPickingFocus] = useState(false);
  const [showCompare, setShowCompare] = useState(false);
  const [previewDataUrl, setPreviewDataUrl] = useState<string | null>(null);
  const [previewViewTab, setPreviewViewTab] = useState<"after" | "split" | "map">("after");

  // Mode 0: Command AI
  const [cmdText, setCmdText] = useState("");
  const [cmdDrawRoi, setCmdDrawRoi] = useState(false);
  const [cmdRoiBox, setCmdRoiBox] = useState<Box4 | null>(null);
  const [cmdAttachment, setCmdAttachment] = useState<{
    file?: File;
    attachmentId?: string;
    assetName?: string;
    previewUrl: string;
    removeBg: boolean;
  } | null>(null);
  const [cmdPlacements, setCmdPlacements] = useState<PlacementOption[]>([]);
  const [cmdPlacementIdx, setCmdPlacementIdx] = useState(0);
  const [cmdPlaceSummary, setCmdPlaceSummary] = useState("");
  const [cmdPlaceConfig, setCmdPlaceConfig] = useState<{
    center_x: number;
    center_y: number;
    target_width: number;
    rotation_deg: number;
    opacity_pct: number;
    blend_mode: "normal" | "multiply";
    clean_under: boolean;
  }>({
    center_x: 200,
    center_y: 200,
    target_width: 200,
    rotation_deg: 0,
    opacity_pct: 95,
    blend_mode: "multiply",
    clean_under: false,
  });
  const [cmdOperations, setCmdOperations] = useState<TextOperation[]>([]);
  const [cmdSummary, setCmdSummary] = useState("");
  const [cmdDeskewAngle, setCmdDeskewAngle] = useState(0);
  const [cmdUseVisualPending, setCmdUseVisualPending] = useState(false);
  const [cmdScannedRegions, setCmdScannedRegions] = useState<TextOperation[]>([]);

  // Mode 1: Batch Text
  const [batchBoxes, setBatchBoxes] = useState<BatchBoxEntry[]>([]);
  const [selectedBoxId, setSelectedBoxId] = useState<string | null>(null);

  // Mode 2: Inpaint
  const [inpaintTool, setInpaintTool] = useState<InpaintDrawMode>("freedraw");
  const [inpaintBrushSize, setInpaintBrushSize] = useState(26);
  const [inpaintDilate, setInpaintDilate] = useState(6);
  const [inpaintFeather, setInpaintFeather] = useState(5);
  const [inpaintEngine, setInpaintEngine] = useState<InpaintEngine>("auto");
  const [inpaintPrompt, setInpaintPrompt] = useState("");
  const [inpaintMaskUrl, setInpaintMaskUrl] = useState<string | null>(null);
  const [maskClearSignal, setMaskClearSignal] = useState(0);

  // Mode 3: Composite & Assets
  const [assets, setAssets] = useState<string[]>([]);
  const [compositeState, setCompositeState] = useState<{
    assetName?: string;
    origDataUrl?: string;
    processedDataUrl?: string;
    rmbgMode: string;
    sensitivity: number;
    feather: number;
    autoTrim: boolean;
    center_x: number;
    center_y: number;
    target_width: number;
    rotation_deg: number;
    opacity_pct: number;
    blend_mode: "normal" | "multiply";
    clean_under: boolean;
    clean_box: Box4 | null;
  }>({
    rmbgMode: "auto_light",
    sensitivity: 35,
    feather: 1,
    autoTrim: true,
    center_x: 200,
    center_y: 200,
    target_width: 200,
    rotation_deg: 0,
    opacity_pct: 100,
    blend_mode: "normal",
    clean_under: false,
    clean_box: null,
  });

  // Mode 4: Pro Tools
  const [proAction, setProAction] = useState<ProToolAction>("eyedropper");
  const [eyedropperRadius, setEyedropperRadius] = useState(1);
  const [pickedColor, setPickedColor] = useState<{ hex: string; rgb: [number, number, number]; pt: [number, number] | null }>({
    hex: "#FFFFFF",
    rgb: [255, 255, 255],
    pt: null,
  });
  const [proColorHex, setProColorHex] = useState("#FFFFFF");
  const [proAutoMatchBg, setProAutoMatchBg] = useState(true);
  const [proStrokeWidth, setProStrokeWidth] = useState(3);
  const [proOpacity, setProOpacity] = useState(100);
  const [shapes, setShapes] = useState<ShapeItem[]>([]);

  const notify = useCallback((msg: string, tone: "ok" | "warn" | "err" = "ok") => {
    setToast({ msg, tone });
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 4000);
    return () => clearTimeout(t);
  }, [toast]);

  // Apply theme
  useEffect(() => {
    const root = document.documentElement;
    if (theme === "auto") {
      root.removeAttribute("data-theme");
      root.style.colorScheme = "light dark";
      try {
        localStorage.removeItem("ai-magic-theme");
      } catch {
        /* ignore */
      }
    } else {
      root.setAttribute("data-theme", theme);
      root.style.colorScheme = theme;
      try {
        localStorage.setItem("ai-magic-theme", theme);
      } catch {
        /* ignore */
      }
    }
  }, [theme]);

  const refreshAssets = useCallback(async () => {
    try {
      const res = await api.listAssets();
      setAssets(res.assets);
    } catch {
      /* ignore */
    }
  }, []);

  // Initial load
  useEffect(() => {
    api
      .fetchConfig()
      .then((c) => {
        setConfig(c);
        setDpi(c.pdf_dpi || 200);
      })
      .catch((err) => notify(`Không kết nối được backend: ${(err as Error).message}`, "err"));
    refreshAssets();
  }, [notify, refreshAssets]);

  const clearTransientEdits = useCallback(() => {
    setPreviewDataUrl(null);
    setCmdOperations([]);
    setCmdSummary("");
    setCmdDeskewAngle(0);
    setCmdUseVisualPending(false);
    setCmdPlacements([]);
    setCmdPlaceSummary("");
    setCmdScannedRegions([]);
    setBatchBoxes([]);
    setSelectedBoxId(null);
    setShapes([]);
    setInpaintMaskUrl(null);
    setMaskClearSignal((n) => n + 1);
  }, []);

  const syncDocState = useCallback(
    (nextDoc: DocumentState, keepTransient = false) => {
      setDoc(nextDoc);
      if (!keepTransient) {
        clearTransientEdits();
      }
    },
    [clearTransientEdits],
  );

  // Keyboard shortcuts Undo/Redo
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (!doc) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !e.shiftKey && doc.can_undo) {
        e.preventDefault();
        api.undoDocument(doc.doc_id).then((d) => syncDocState(d)).catch(() => {});
      } else if (
        (e.ctrlKey || e.metaKey) &&
        (e.key.toLowerCase() === "y" || (e.shiftKey && e.key.toLowerCase() === "z")) &&
        doc.can_redo
      ) {
        e.preventDefault();
        api.redoDocument(doc.doc_id).then((d) => syncDocState(d)).catch(() => {});
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [doc, syncDocState]);

  const handleUploadFile = async (file: File) => {
    setBusy(true);
    try {
      const next = await api.uploadDocument(file, dpi);
      setFocusBox(null);
      setShowCompare(false);
      syncDocState(next);
      setCompositeState((s) => ({
        ...s,
        center_x: Math.round(next.width / 2),
        center_y: Math.round(next.height / 2),
        target_width: Math.max(80, Math.round(next.width / 3)),
      }));
      notify(`Đã mở "${next.doc_name}" (${next.width}×${next.height} px)`, "ok");
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  // Mode switch clears stale preview
  const handleSelectMode = (nextMode: StudioMode) => {
    setMode(nextMode);
    setPreviewDataUrl(null);
    setPickingFocus(false);
  };

  // Provider mode switch
  const handleProviderChange = async (nextProvider: AppConfig["vision_provider_mode"]) => {
    if (!config) return;
    try {
      const res = await api.updateConfig({ vision_provider_mode: nextProvider });
      setConfig(res.config);
      notify(`Đã chuyển động cơ AI sang ${nextProvider}`, "ok");
    } catch (err) {
      notify((err as Error).message, "err");
    }
  };

  // ==================== Command AI Handlers ====================
  const buildCommandOverlayPayload = () => {
    if (!cmdAttachment || cmdPlacements.length === 0) return null;
    const activePl = cmdPlacements[Math.min(cmdPlacementIdx, cmdPlacements.length - 1)];
    return {
      attachment_id: cmdAttachment.attachmentId || null,
      asset_name: cmdAttachment.assetName || null,
      center_x: cmdPlaceConfig.center_x,
      center_y: cmdPlaceConfig.center_y,
      target_width: cmdPlaceConfig.target_width,
      rotation_deg: cmdPlaceConfig.rotation_deg,
      opacity_pct: cmdPlaceConfig.opacity_pct,
      blend_mode: cmdPlaceConfig.blend_mode,
      clean_box: cmdPlaceConfig.clean_under ? activePl.box : null,
    };
  };

  const handleAttachFile = async (file: File, removeBg: boolean) => {
    if (!doc) return;
    setBusy(true);
    try {
      const res = await api.uploadCommandAttachment(doc.doc_id, file, removeBg);
      setCmdAttachment({
        file,
        attachmentId: res.attachment_id,
        previewUrl: res.preview_data_url,
        removeBg,
      });
      setCmdPlacements([]);
      notify("Đã đính kèm ảnh vào khung lệnh", "ok");
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleAttachAsset = (assetName: string) => {
    setCmdAttachment({
      assetName,
      previewUrl: api.apiUrl(`/api/assets/${encodeURIComponent(assetName)}`),
      removeBg: false,
    });
    setCmdPlacements([]);
  };

  const handleToggleAttachRmbg = async (rmbg: boolean) => {
    if (!doc || !cmdAttachment) return;
    if (cmdAttachment.file) {
      await handleAttachFile(cmdAttachment.file, rmbg);
    } else {
      setCmdAttachment({ ...cmdAttachment, removeBg: rmbg });
    }
  };

  const handleRunPlanCommand = async () => {
    if (!doc || !cmdText.trim()) return;
    setBusy(true);
    try {
      const res = await api.planCommand(doc.doc_id, cmdText, cmdRoiBox || focusBox);
      setProviderNote(res.provider_note);
      setCmdOperations(res.operations);
      setCmdSummary(res.summary);
      setCmdDeskewAngle(res.deskew_angle);
      if (res.visual_preview_data_url) {
        setCmdUseVisualPending(true);
        setPreviewDataUrl(res.visual_preview_data_url);
      } else if (res.operations.length > 0) {
        setCmdUseVisualPending(false);
        const pv = await api.previewCommandResult(doc.doc_id, {
          operations: res.operations,
          overlay: buildCommandOverlayPayload(),
        });
        setPreviewDataUrl(pv.preview_data_url);
      } else {
        notify(`Không tìm thấy chữ phù hợp với lệnh. ${res.summary}`, "warn");
      }
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleRunVisualCommand = async () => {
    if (!doc || !cmdText.trim()) return;
    setBusy(true);
    try {
      const res = await api.runVisualCommand(doc.doc_id, cmdText);
      setProviderNote(res.provider_note);
      setCmdOperations([]);
      setCmdUseVisualPending(true);
      setPreviewDataUrl(res.preview_data_url);
      setPreviewViewTab("split");
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleRunPlanPlacement = async () => {
    if (!doc || !cmdAttachment) return;
    setBusy(true);
    try {
      const res = await api.planImagePlacement(doc.doc_id, {
        command: cmdText,
        attachment_id: cmdAttachment.attachmentId,
        asset_name: cmdAttachment.assetName,
        roi_box: cmdRoiBox || focusBox,
      });
      setProviderNote(res.provider_note);
      setCmdPlacements(res.placements);
      setCmdPlacementIdx(0);
      setCmdPlaceSummary(res.summary);
      setCmdAttachment((prev) =>
        prev ? { ...prev, removeBg: res.auto_remove_bg, previewUrl: res.cutout_data_url } : prev,
      );
      if (res.placements[0]) {
        const pl = res.placements[0];
        const nextCfg = {
          center_x: pl.center_x,
          center_y: pl.center_y,
          target_width: pl.target_width,
          rotation_deg: pl.rotation_deg || 0,
          opacity_pct: pl.opacity_pct || 95,
          blend_mode: res.recommended_blend,
          clean_under: res.clean_under,
        };
        setCmdPlaceConfig(nextCfg);
        const pv = await api.previewCommandResult(doc.doc_id, {
          operations: cmdOperations,
          overlay: {
            attachment_id: cmdAttachment.attachmentId || null,
            asset_name: cmdAttachment.assetName || null,
            center_x: nextCfg.center_x,
            center_y: nextCfg.center_y,
            target_width: nextCfg.target_width,
            rotation_deg: nextCfg.rotation_deg,
            opacity_pct: nextCfg.opacity_pct,
            blend_mode: nextCfg.blend_mode,
            clean_box: nextCfg.clean_under ? pl.box : null,
          },
        });
        setPreviewDataUrl(pv.preview_data_url);
      }
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleScanRegions = async (scanMode: "pdf" | "ai" | "cv") => {
    if (!doc) return;
    setBusy(true);
    try {
      const res = await api.scanRegions(doc.doc_id, scanMode, cmdRoiBox || focusBox);
      setCmdScannedRegions(res.regions);
      setProviderNote(res.provider_note);
      notify(`Đã quét ${res.regions.length} vùng chữ`, "ok");
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handlePushScannedToPreview = async () => {
    if (!doc) return;
    const chosen = cmdScannedRegions
      .filter((r) => r.selected)
      .map((r) => ({
        ...r,
        enabled: true,
        action: (!r.text?.trim() ? "erase" : "replace") as "erase" | "replace",
      }));
    if (chosen.length === 0) {
      notify("Hãy tích chọn ít nhất 1 vùng muốn sửa.", "warn");
      return;
    }
    setCmdOperations(chosen);
    setCmdUseVisualPending(false);
    setBusy(true);
    try {
      const pv = await api.previewCommandResult(doc.doc_id, {
        operations: chosen,
        overlay: buildCommandOverlayPayload(),
      });
      setPreviewDataUrl(pv.preview_data_url);
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handlePdfFindReplace = async (query: string, replacement: string) => {
    if (!doc) return;
    setBusy(true);
    try {
      const res = await api.pdfFindReplace(doc.doc_id, query, replacement);
      if (res.operations.length === 0) {
        notify(`Không tìm thấy "${query}" trên trang này.`, "warn");
        return;
      }
      setCmdOperations(res.operations);
      setCmdSummary(res.summary);
      setCmdUseVisualPending(false);
      const pv = await api.previewCommandResult(doc.doc_id, { operations: res.operations });
      setPreviewDataUrl(pv.preview_data_url);
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handlePreviewCommand = async () => {
    if (!doc) return;
    setBusy(true);
    try {
      const pv = await api.previewCommandResult(doc.doc_id, {
        operations: cmdOperations,
        overlay: buildCommandOverlayPayload(),
        use_visual_pending: cmdUseVisualPending,
      });
      setPreviewDataUrl(pv.preview_data_url);
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleApplyCommand = async () => {
    if (!doc) return;
    setBusy(true);
    try {
      const next = await api.applyCommandResult(doc.doc_id, {
        operations: cmdOperations,
        overlay: buildCommandOverlayPayload(),
        use_visual_pending: cmdUseVisualPending,
      });
      syncDocState(next);
      notify("Đã áp dụng chỉnh sửa vào tài liệu!", "ok");
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleTransferOpsToBatch = () => {
    const defFont = config?.catalogs.fonts[0] || "Arial";
    const converted: BatchBoxEntry[] = cmdOperations.map((op, i) => ({
      id: `t_${Date.now()}_${i}`,
      source: "canvas",
      detect_source: op.source || "ai+cv",
      enabled: op.enabled,
      box: op.orig_box || op.box,
      text: op.text,
      font_name: op.font_name || defFont,
      font_size_px: op.font_size_px || 20,
      bold: Boolean(op.bold),
      italic: Boolean(op.italic),
      text_color_hex: op.text_color_hex || "#111111",
      bg_color_hex: op.bg_color_hex || "#FFFFFF",
      align: op.align || "left",
      opacity_pct: op.opacity_pct || 100,
      rotation_deg: op.orig_rotation_deg ?? op.rotation_deg ?? 0,
      offset_x: op.offset_x || 0,
      offset_y: op.offset_y || 0,
      line_spacing: op.line_spacing || 4,
      letter_spacing: op.letter_spacing || 0,
      auto_fit: Boolean(op.auto_fit),
      highlight_bg: Boolean(op.highlight_bg),
      highlight_color_hex: op.bg_color_hex || "#FFFFFF",
      highlight_pad_px: 3,
      bg_mode: op.bg_mode || "stroke_inpaint",
      ink_box: op.ink_box || null,
      baseline_y: op.baseline_y ?? null,
      use_exact_baseline: true,
      ink_blend: op.ink_blend || "normal",
      realism_blur: op.realism_blur || 0,
      realism_grain: op.realism_grain || 0,
    }));
    setBatchBoxes(converted);
    setSelectedBoxId(converted[0]?.id || null);
    setMode("text");
    setPreviewDataUrl(null);
  };

  // ==================== Batch Text Handlers ====================
  const handleAddBatchBox = async (box: Box4) => {
    if (!doc) return;
    const id = `c_${Date.now()}`;
    const defFont = config?.catalogs.fonts[0] || "Arial";
    try {
      const res = await api.enrichBox(doc.doc_id, box);
      const entry = makeDefaultBatchBox(id, box, res.enriched, "canvas", defFont);
      setBatchBoxes((prev) => [...prev, entry]);
      setSelectedBoxId(id);
    } catch {
      const entry = makeDefaultBatchBox(id, box, {}, "canvas", defFont);
      setBatchBoxes((prev) => [...prev, entry]);
      setSelectedBoxId(id);
    }
  };

  const handleUpdateBatchBoxRect = async (id: string, box: Box4) => {
    setBatchBoxes((prev) => prev.map((b) => (b.id === id ? { ...b, box } : b)));
    if (!doc) return;
    try {
      const res = await api.enrichBox(doc.doc_id, box);
      const enr = res.enriched;
      setBatchBoxes((prev) =>
        prev.map((b) => {
          if (b.id !== id) return b;
          return {
            ...b,
            box,
            ink_box: (enr.ink_box as Box4 | null) ?? b.ink_box,
            baseline_y: enr.baseline_y !== undefined && enr.baseline_y !== null ? Number(enr.baseline_y) : b.baseline_y,
            text: b.text || String(enr.text || ""),
          };
        }),
      );
    } catch {
      /* ignore */
    }
  };

  const handleAddManualBox = async () => {
    if (!doc) return;
    const w = Math.max(80, Math.min(400, Math.round(doc.width * 0.35)));
    const h = Math.max(36, Math.min(100, Math.round(doc.height * 0.08)));
    const x1 = Math.max(0, Math.round((doc.width - w) / 2));
    const y1 = Math.max(0, Math.round((doc.height - h) / 2));
    const box: Box4 = [x1, y1, x1 + w, y1 + h];
    await handleAddBatchBox(box);
  };

  const handleAnalyzeBox = async (id: string) => {
    if (!doc) return;
    const target = batchBoxes.find((b) => b.id === id);
    if (!target) return;
    setBusy(true);
    try {
      const res = await api.analyzeBox(doc.doc_id, target.box);
      setProviderNote(res.provider_note);
      const a = res.analysis;
      setBatchBoxes((prev) =>
        prev.map((b) =>
          b.id === id
            ? {
                ...b,
                text: String(a.text ?? b.text),
                font_name: String(a.font_name || b.font_name),
                font_size_px: Number(a.font_size_px || b.font_size_px),
                bold: Boolean(a.bold),
                italic: Boolean(a.italic),
                text_color_hex: String(a.text_color_hex || b.text_color_hex),
                bg_color_hex: String(a.bg_color_hex || b.bg_color_hex),
                align: (a.alignment as "left" | "center" | "right") || b.align,
                rotation_deg: Number(a.rotation_deg ?? b.rotation_deg),
                ink_box: (a.ink_box as Box4 | null) ?? b.ink_box,
                baseline_y: a.baseline_y !== undefined && a.baseline_y !== null ? Number(a.baseline_y) : b.baseline_y,
                detect_source: String(a.source || "gemini+cv"),
              }
            : b,
        ),
      );
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleAnalyzeAllBoxes = async () => {
    if (!doc || batchBoxes.length === 0) return;
    setBusy(true);
    try {
      for (const b of batchBoxes) {
        const res = await api.analyzeBox(doc.doc_id, b.box);
        setProviderNote(res.provider_note);
        const a = res.analysis;
        setBatchBoxes((prev) =>
          prev.map((item) =>
            item.id === b.id
              ? {
                  ...item,
                  text: String(a.text ?? item.text),
                  font_name: String(a.font_name || item.font_name),
                  font_size_px: Number(a.font_size_px || item.font_size_px),
                  bold: Boolean(a.bold),
                  italic: Boolean(a.italic),
                  text_color_hex: String(a.text_color_hex || item.text_color_hex),
                  bg_color_hex: String(a.bg_color_hex || item.bg_color_hex),
                  align: (a.alignment as "left" | "center" | "right") || item.align,
                  rotation_deg: Number(a.rotation_deg ?? item.rotation_deg),
                  ink_box: (a.ink_box as Box4 | null) ?? item.ink_box,
                  baseline_y: a.baseline_y !== undefined && a.baseline_y !== null ? Number(a.baseline_y) : item.baseline_y,
                  detect_source: String(a.source || "gemini+cv"),
                }
              : item,
          ),
        );
      }
      notify(`Đã phân tích xong ${batchBoxes.length} ô chữ`, "ok");
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleWipeBox = async (id: string) => {
    if (!doc) return;
    const target = batchBoxes.find((b) => b.id === id);
    if (!target) return;
    setBusy(true);
    try {
      const next = await api.wipeBox(doc.doc_id, target.box, "auto");
      syncDocState(next, true);
      setBatchBoxes((prev) => prev.map((b) => (b.id === id ? { ...b, bg_mode: "none" } : b)));
      notify("Đã xóa nền ô chữ bằng AI", "ok");
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const toBatchRenderSpecs = () =>
    batchBoxes.map((b) => ({
      box: b.box,
      enabled: b.enabled,
      text: b.text,
      font_name: b.font_name,
      font_size_px: b.font_size_px,
      text_color_hex: b.text_color_hex,
      bg_mode: b.bg_mode,
      bg_color_hex: b.bg_color_hex,
      bold: b.bold,
      italic: b.italic,
      align: b.align,
      opacity_pct: b.opacity_pct,
      rotation_deg: b.rotation_deg,
      offset_x: b.offset_x,
      offset_y: b.offset_y,
      line_spacing: b.line_spacing,
      letter_spacing: b.letter_spacing,
      auto_fit: b.auto_fit,
      highlight_bg: b.highlight_bg,
      highlight_color_hex: b.highlight_color_hex,
      highlight_pad_px: b.highlight_pad_px,
      ink_box: b.use_exact_baseline ? b.ink_box : null,
      baseline_y: b.use_exact_baseline ? b.baseline_y : null,
      ink_blend: b.ink_blend,
      realism_blur: b.realism_blur,
      realism_grain: b.realism_grain,
    }));

  const handlePreviewBatchText = async () => {
    if (!doc) return;
    setBusy(true);
    try {
      const res = await api.previewBatchText(doc.doc_id, toBatchRenderSpecs());
      setPreviewDataUrl(res.preview_data_url);
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleApplyBatchText = async () => {
    if (!doc) return;
    setBusy(true);
    try {
      const next = await api.applyBatchText(doc.doc_id, toBatchRenderSpecs());
      syncDocState(next);
      notify("Đã áp dụng các ô chữ vào tài liệu!", "ok");
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  // ==================== Inpaint Handlers ====================
  const handleRunInpaint = async () => {
    if (!doc || !inpaintMaskUrl) return;
    setBusy(true);
    try {
      const res = await api.runInpaint(doc.doc_id, {
        mask_data_url: inpaintMaskUrl,
        dilate_px: inpaintDilate,
        feather_px: inpaintFeather,
        engine: inpaintEngine,
        custom_prompt: inpaintPrompt,
      });
      setProviderNote(res.provider_note);
      setPreviewDataUrl(res.preview_data_url);
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleApplyInpaint = async () => {
    if (!doc) return;
    setBusy(true);
    try {
      const next = await api.applyInpaint(doc.doc_id);
      syncDocState(next);
      notify("Đã áp dụng xóa vật thể!", "ok");
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  // ==================== Composite Handlers ====================
  const handleUploadCompositeFile = async (file: File) => {
    try {
      const url = await fileToDataUrl(file);
      setCompositeState((s) => ({
        ...s,
        assetName: undefined,
        origDataUrl: url,
        processedDataUrl: url,
      }));
    } catch (err) {
      notify((err as Error).message, "err");
    }
  };

  const handleLoadAssetToComposite = (name: string) => {
    const url = api.apiUrl(`/api/assets/${encodeURIComponent(name)}`);
    setCompositeState((s) => ({
      ...s,
      assetName: name,
      origDataUrl: undefined,
      processedDataUrl: url,
    }));
    notify(`Đã tải mẫu "${name}"`, "ok");
  };

  const handleRunRemoveBg = async () => {
    if (!compositeState.origDataUrl && !compositeState.assetName) return;
    setBusy(true);
    try {
      const res = await api.removeOverlayBg({
        image_data_url: compositeState.origDataUrl,
        asset_name: compositeState.origDataUrl ? undefined : compositeState.assetName,
        mode: compositeState.rmbgMode,
        sensitivity: compositeState.sensitivity,
        feather: compositeState.feather,
        auto_trim: compositeState.autoTrim,
      });
      setCompositeState((s) => ({ ...s, processedDataUrl: res.cutout_data_url, assetName: undefined }));
      notify("Đã tách nền sạch đẹp!", "ok");
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleSaveCurrentAsset = async (name: string) => {
    const imgUrl = compositeState.processedDataUrl;
    if (!imgUrl) return;
    setBusy(true);
    try {
      const dataUrl = imgUrl.startsWith("data:") ? imgUrl : undefined;
      if (!dataUrl) {
        notify("Mẫu này đã nằm trong thư viện.", "warn");
        return;
      }
      const res = await api.saveAsset(name, dataUrl);
      setAssets(res.assets);
      notify(`Đã lưu mẫu "${res.name}" vào thư viện!`, "ok");
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const buildCompositePayload = () => {
    const isData = compositeState.processedDataUrl?.startsWith("data:");
    return {
      image_data_url: isData ? compositeState.processedDataUrl : undefined,
      asset_name: isData ? undefined : compositeState.assetName,
      center_x: compositeState.center_x,
      center_y: compositeState.center_y,
      target_width: compositeState.target_width,
      rotation_deg: compositeState.rotation_deg,
      opacity_pct: compositeState.opacity_pct,
      blend_mode: compositeState.blend_mode,
      clean_box: compositeState.clean_under ? compositeState.clean_box : null,
    };
  };

  const handlePreviewComposite = async () => {
    if (!doc) return;
    setBusy(true);
    try {
      const res = await api.previewOverlay(doc.doc_id, buildCompositePayload());
      setPreviewDataUrl(res.preview_data_url);
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleApplyComposite = async () => {
    if (!doc) return;
    setBusy(true);
    try {
      const next = await api.applyOverlay(doc.doc_id, buildCompositePayload());
      syncDocState(next);
      notify("Đã ghép ảnh vào tài liệu!", "ok");
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  // ==================== Pro Tools Handlers ====================
  const handlePickEyedropper = async (x: number, y: number) => {
    if (!doc) return;
    try {
      const res = await api.sampleEyedropper(doc.doc_id, x, y, eyedropperRadius);
      setPickedColor({ hex: res.hex, rgb: res.rgb, pt: [x, y] });
    } catch (err) {
      notify((err as Error).message, "err");
    }
  };

  const handlePreviewShapes = async () => {
    if (!doc || proAction === "eyedropper" || shapes.length === 0) return;
    setBusy(true);
    try {
      const res = await api.previewShapes(doc.doc_id, {
        shapes,
        mode: proAction,
        color_hex: proColorHex,
        auto_match_bg: proAutoMatchBg,
        stroke_width: proStrokeWidth,
        opacity_pct: proOpacity,
      });
      setPreviewDataUrl(res.preview_data_url);
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const handleApplyShapes = async () => {
    if (!doc || proAction === "eyedropper" || shapes.length === 0) return;
    setBusy(true);
    try {
      const next = await api.applyShapes(doc.doc_id, {
        shapes,
        mode: proAction,
        color_hex: proColorHex,
        auto_match_bg: proAutoMatchBg,
        stroke_width: proStrokeWidth,
        opacity_pct: proOpacity,
      });
      syncDocState(next);
      notify("Đã áp dụng hình vẽ lên tài liệu!", "ok");
    } catch (err) {
      notify((err as Error).message, "err");
    } finally {
      setBusy(false);
    }
  };

  const railItems: Array<{ id: StudioMode; label: string; icon: React.ReactNode }> = [
    { id: "command", label: "Lệnh AI", icon: <Sparkles className="w-4 h-4" aria-hidden="true" /> },
    { id: "text", label: "Sửa chữ", icon: <Type className="w-4 h-4" aria-hidden="true" /> },
    { id: "inpaint", label: "Xóa vật", icon: <Eraser className="w-4 h-4" aria-hidden="true" /> },
    { id: "composite", label: "Ghép ảnh", icon: <Layers className="w-4 h-4" aria-hidden="true" /> },
    { id: "tools", label: "Pro Tools", icon: <Pipette className="w-4 h-4" aria-hidden="true" /> },
  ];

  const gemOk = Boolean(config?.providers.gemini.configured);

  return (
    <div className="studio-shell">
      {/* ==================== TOP HEADER ==================== */}
      <header className="studio-topbar px-4 flex items-center justify-between gap-3">
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex items-center gap-2 shrink-0">
            <span
              className="w-7 h-7 rounded-lg flex items-center justify-center text-sm font-bold"
              style={{ background: "var(--accent-primary)", color: "var(--accent-primary-ink)" }}
              aria-hidden="true"
            >
              ✨
            </span>
            <h1 className="text-[15px] font-bold tracking-tight m-0">AI Magic Studio</h1>
          </div>

          <label
            className="px-2.5 py-1 rounded-lg border text-xs font-medium flex items-center gap-1.5 cursor-pointer shrink-0"
            style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
          >
            <Upload className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Mở file</span>
            <input
              type="file"
              accept=".png,.jpg,.jpeg,.webp,.pdf"
              className="sr-only"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleUploadFile(f);
                e.target.value = "";
              }}
            />
          </label>

          {doc && doc.doc_type === "pdf" && (
            <div className="flex items-center gap-1.5 text-xs">
              <button
                type="button"
                disabled={busy || doc.current_page <= 0}
                onClick={() =>
                  api.changePage(doc.doc_id, doc.current_page - 1).then((d) => syncDocState(d))
                }
                className="px-2 py-1 rounded border cursor-pointer disabled:opacity-40"
                style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
              >
                ‹
              </button>
              <span className="mono-code text-[11px]">
                Trang {doc.current_page + 1}/{doc.page_count}
              </span>
              <button
                type="button"
                disabled={busy || doc.current_page >= doc.page_count - 1}
                onClick={() =>
                  api.changePage(doc.doc_id, doc.current_page + 1).then((d) => syncDocState(d))
                }
                className="px-2 py-1 rounded border cursor-pointer disabled:opacity-40"
                style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
              >
                ›
              </button>
            </div>
          )}

          {doc && (
            <div className="flex items-center gap-1">
              <button
                type="button"
                title="Hoàn tác (Ctrl+Z)"
                aria-label="Hoàn tác"
                disabled={busy || !doc.can_undo}
                onClick={() => api.undoDocument(doc.doc_id).then((d) => syncDocState(d))}
                className="p-1.5 rounded-lg border cursor-pointer disabled:opacity-40"
                style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
              >
                <Undo2 className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
              <button
                type="button"
                title="Làm lại (Ctrl+Y)"
                aria-label="Làm lại"
                disabled={busy || !doc.can_redo}
                onClick={() => api.redoDocument(doc.doc_id).then((d) => syncDocState(d))}
                className="p-1.5 rounded-lg border cursor-pointer disabled:opacity-40"
                style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
              >
                <Redo2 className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
              <button
                type="button"
                title="Khôi phục bản gốc"
                aria-label="Khôi phục bản gốc"
                disabled={busy || !doc.can_undo}
                onClick={() => api.resetDocument(doc.doc_id).then((d) => syncDocState(d))}
                className="p-1.5 rounded-lg border cursor-pointer disabled:opacity-40"
                style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
              >
                <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            </div>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {config && (
            <select
              aria-label="Chọn động cơ AI"
              value={config.vision_provider_mode}
              onChange={(e) => handleProviderChange(e.target.value as AppConfig["vision_provider_mode"])}
              className="hidden md:block px-2.5 py-1 rounded-lg border text-xs"
              style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
            >
              <option value="auto">AI: Tự động v3.0</option>
              <option value="gemini">Gemini ({gemOk ? "OK" : "Chưa có Key"})</option>
              <option value="github">GitHub Models</option>
              <option value="openrouter">OpenRouter</option>
              <option value="groq">Groq</option>
            </select>
          )}

          <button
            type="button"
            onClick={() => setTheme((t) => (t === "auto" ? "light" : t === "light" ? "dark" : "auto"))}
            title={`Giao diện: ${theme}`}
            aria-label="Đổi giao diện Sáng / Tối / Tự động"
            className="p-1.5 rounded-lg border cursor-pointer"
            style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
          >
            {theme === "light" ? (
              <Sun className="w-4 h-4" aria-hidden="true" />
            ) : theme === "dark" ? (
              <Moon className="w-4 h-4" aria-hidden="true" />
            ) : (
              <Monitor className="w-4 h-4" aria-hidden="true" />
            )}
          </button>

          <button
            type="button"
            onClick={() => setSettingsOpen(true)}
            className="px-2.5 py-1 rounded-lg border text-xs font-medium flex items-center gap-1.5 cursor-pointer"
            style={{
              background: "var(--bg-elevated)",
              borderColor: gemOk ? "var(--border-subtle)" : "var(--status-warn)",
            }}
          >
            <Settings className="w-3.5 h-3.5" aria-hidden="true" />
            <span>API &amp; Font</span>
          </button>

          {doc && (
            <div className="flex items-center gap-1.5">
              <a
                href={api.apiUrl(`/api/document/${doc.doc_id}/export/png`)}
                className="px-2.5 py-1 rounded-lg text-xs font-semibold flex items-center gap-1 no-underline"
                style={{ background: "var(--accent-primary)", color: "var(--accent-primary-ink)" }}
              >
                <FileImage className="w-3.5 h-3.5" aria-hidden="true" /> PNG
              </a>
              <a
                href={api.apiUrl(`/api/document/${doc.doc_id}/export/pdf`)}
                className="px-2.5 py-1 rounded-lg border text-xs font-semibold flex items-center gap-1 no-underline"
                style={{
                  background: "var(--bg-elevated)",
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-primary)",
                }}
              >
                <Download className="w-3.5 h-3.5" aria-hidden="true" /> PDF
              </a>
            </div>
          )}
        </div>
      </header>

      {/* ==================== LEFT MODE RAIL ==================== */}
      <nav aria-label="Chế độ Studio" className="studio-rail p-2 flex lg:flex-col items-center gap-1.5">
        {railItems.map((item) => {
          const active = mode === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => handleSelectMode(item.id)}
              aria-current={active ? "page" : undefined}
              className="w-full min-h-[48px] px-1.5 py-1.5 rounded-xl flex flex-col items-center justify-center gap-1 text-[10px] font-semibold cursor-pointer relative transition-colors"
              style={{
                background: active ? "var(--bg-elevated)" : "transparent",
                color: active ? "var(--accent-primary)" : "var(--text-secondary)",
                border: active ? "1px solid var(--border-subtle)" : "1px solid transparent",
              }}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      {/* ==================== CENTRAL CANVAS STAGE ==================== */}
      <CanvasStage
        doc={doc}
        mode={mode}
        zoomPct={zoomPct}
        onZoomChange={setZoomPct}
        focusBox={focusBox}
        pickingFocus={pickingFocus}
        onTogglePickFocus={() => setPickingFocus((p) => !p)}
        onSetFocusBox={(b) => {
          setFocusBox(b);
          setPickingFocus(false);
        }}
        showCompare={showCompare}
        onToggleCompare={() => setShowCompare((s) => !s)}
        previewDataUrl={previewDataUrl}
        previewViewTab={previewViewTab}
        onChangePreviewTab={setPreviewViewTab}
        cmdDrawRoi={cmdDrawRoi}
        cmdRoiBox={cmdRoiBox}
        onChangeCmdRoi={setCmdRoiBox}
        cmdOperations={cmdOperations}
        cmdScannedRegions={cmdScannedRegions}
        cmdPlacementOverlay={
          cmdAttachment && cmdPlacements.length > 0
            ? {
                active: true,
                center_x: cmdPlaceConfig.center_x,
                center_y: cmdPlaceConfig.center_y,
                target_width: cmdPlaceConfig.target_width,
              }
            : null
        }
        onDragCmdPlacement={(cx, cy) => setCmdPlaceConfig((c) => ({ ...c, center_x: cx, center_y: cy }))}
        batchBoxes={batchBoxes}
        selectedBoxId={selectedBoxId}
        onSelectBox={setSelectedBoxId}
        onAddBatchBox={handleAddBatchBox}
        onUpdateBatchBoxRect={handleUpdateBatchBoxRect}
        inpaintTool={inpaintTool}
        inpaintBrushSize={inpaintBrushSize}
        onMaskChange={setInpaintMaskUrl}
        maskClearSignal={maskClearSignal}
        compositePlacement={
          compositeState.processedDataUrl
            ? {
                center_x: compositeState.center_x,
                center_y: compositeState.center_y,
                target_width: compositeState.target_width,
              }
            : null
        }
        onUpdateCompositeRect={(cx, cy, w, box) =>
          setCompositeState((s) => ({ ...s, center_x: cx, center_y: cy, target_width: w, clean_box: box }))
        }
        proAction={proAction}
        proColorHex={proColorHex}
        proStrokeWidth={proStrokeWidth}
        shapes={shapes}
        onAddShape={(s) => setShapes((prev) => [...prev, s])}
        onPickEyedropper={handlePickEyedropper}
        onUploadFile={handleUploadFile}
      />

      {/* ==================== RIGHT CONTEXTUAL INSPECTOR ==================== */}
      <InspectorPanel
        doc={doc}
        config={config}
        mode={mode}
        busy={busy}
        providerNote={providerNote}
        previewDataUrl={previewDataUrl}
        cmdText={cmdText}
        onChangeCmdText={setCmdText}
        cmdDrawRoi={cmdDrawRoi}
        onToggleCmdDrawRoi={setCmdDrawRoi}
        cmdRoiBox={cmdRoiBox}
        onClearCmdRoi={() => setCmdRoiBox(null)}
        cmdAttachment={cmdAttachment}
        onAttachFile={handleAttachFile}
        onAttachAsset={handleAttachAsset}
        onToggleAttachRmbg={handleToggleAttachRmbg}
        onClearAttachment={() => {
          setCmdAttachment(null);
          setCmdPlacements([]);
          setCmdPlaceSummary("");
        }}
        onRunPlanCommand={handleRunPlanCommand}
        onRunVisualCommand={handleRunVisualCommand}
        onRunPlanPlacement={handleRunPlanPlacement}
        cmdPlacements={cmdPlacements}
        cmdPlacementIdx={cmdPlacementIdx}
        onSelectPlacementIdx={(idx) => {
          setCmdPlacementIdx(idx);
          const pl = cmdPlacements[idx];
          if (pl) {
            setCmdPlaceConfig((c) => ({
              ...c,
              center_x: pl.center_x,
              center_y: pl.center_y,
              target_width: pl.target_width,
              rotation_deg: pl.rotation_deg || 0,
              opacity_pct: pl.opacity_pct || 95,
            }));
          }
        }}
        cmdPlaceSummary={cmdPlaceSummary}
        cmdPlaceConfig={cmdPlaceConfig}
        onChangeCmdPlaceConfig={(patch) => setCmdPlaceConfig((c) => ({ ...c, ...patch }))}
        cmdOperations={cmdOperations}
        onUpdateCmdOp={(idx, patch) =>
          setCmdOperations((ops) => ops.map((o, i) => (i === idx ? { ...o, ...patch } : o)))
        }
        cmdSummary={cmdSummary}
        cmdDeskewAngle={cmdDeskewAngle}
        cmdScannedRegions={cmdScannedRegions}
        onScanRegions={handleScanRegions}
        onUpdateScannedRegion={(idx, patch) =>
          setCmdScannedRegions((regs) => regs.map((r, i) => (i === idx ? { ...r, ...patch } : r)))
        }
        onPushScannedToPreview={handlePushScannedToPreview}
        onClearScanned={() => setCmdScannedRegions([])}
        onPdfFindReplace={handlePdfFindReplace}
        onPreviewCommand={handlePreviewCommand}
        onApplyCommand={handleApplyCommand}
        onCancelCommandPreview={() => {
          setPreviewDataUrl(null);
          setCmdOperations([]);
          setCmdUseVisualPending(false);
        }}
        onTransferOpsToBatch={handleTransferOpsToBatch}
        batchBoxes={batchBoxes}
        selectedBoxId={selectedBoxId}
        onSelectBox={setSelectedBoxId}
        onAddManualBox={handleAddManualBox}
        onDeleteBatchBox={(id) => {
          setBatchBoxes((prev) => prev.filter((b) => b.id !== id));
          if (selectedBoxId === id) setSelectedBoxId(null);
        }}
        onUpdateBatchBox={(id, patch) =>
          setBatchBoxes((prev) => prev.map((b) => (b.id === id ? { ...b, ...patch } : b)))
        }
        onAnalyzeBox={handleAnalyzeBox}
        onAnalyzeAllBoxes={handleAnalyzeAllBoxes}
        onWipeBox={handleWipeBox}
        onPreviewBatchText={handlePreviewBatchText}
        onApplyBatchText={handleApplyBatchText}
        inpaintTool={inpaintTool}
        onChangeInpaintTool={setInpaintTool}
        inpaintBrushSize={inpaintBrushSize}
        onChangeInpaintBrushSize={setInpaintBrushSize}
        inpaintDilate={inpaintDilate}
        onChangeInpaintDilate={setInpaintDilate}
        inpaintFeather={inpaintFeather}
        onChangeInpaintFeather={setInpaintFeather}
        inpaintEngine={inpaintEngine}
        onChangeInpaintEngine={setInpaintEngine}
        inpaintPrompt={inpaintPrompt}
        onChangeInpaintPrompt={setInpaintPrompt}
        hasInpaintMask={Boolean(inpaintMaskUrl)}
        onRunInpaint={handleRunInpaint}
        onApplyInpaint={handleApplyInpaint}
        onCancelInpaintPreview={() => setPreviewDataUrl(null)}
        assets={assets}
        onRefreshAssets={refreshAssets}
        compositeState={compositeState}
        onChangeComposite={(patch) => setCompositeState((s) => ({ ...s, ...patch }))}
        onLoadAssetToComposite={handleLoadAssetToComposite}
        onDeleteAsset={async (name) => {
          try {
            const res = await api.deleteAsset(name);
            setAssets(res.assets);
            notify(`Đã xóa mẫu "${name}"`, "warn");
          } catch (err) {
            notify((err as Error).message, "err");
          }
        }}
        onUploadCompositeFile={handleUploadCompositeFile}
        onRunRemoveBg={handleRunRemoveBg}
        onResetCompositeOrig={() =>
          setCompositeState((s) => ({ ...s, processedDataUrl: s.origDataUrl || s.processedDataUrl }))
        }
        onSaveCurrentAsset={handleSaveCurrentAsset}
        onPreviewComposite={handlePreviewComposite}
        onApplyComposite={handleApplyComposite}
        proAction={proAction}
        onChangeProAction={(a) => {
          setProAction(a);
          setShapes([]);
          setPreviewDataUrl(null);
        }}
        eyedropperRadius={eyedropperRadius}
        onChangeEyedropperRadius={setEyedropperRadius}
        pickedColor={pickedColor}
        proColorHex={proColorHex}
        onChangeProColorHex={setProColorHex}
        proAutoMatchBg={proAutoMatchBg}
        onChangeProAutoMatchBg={setProAutoMatchBg}
        proStrokeWidth={proStrokeWidth}
        onChangeProStrokeWidth={setProStrokeWidth}
        proOpacity={proOpacity}
        onChangeProOpacity={setProOpacity}
        shapes={shapes}
        onClearShapes={() => {
          setShapes([]);
          setPreviewDataUrl(null);
        }}
        onUndoShape={() => setShapes((prev) => prev.slice(0, -1))}
        onPreviewShapes={handlePreviewShapes}
        onApplyShapes={handleApplyShapes}
        onSyncPickedColorToBatch={(hex) => {
          setBatchBoxes((prev) => prev.map((b) => ({ ...b, text_color_hex: hex })));
          notify(`Đã đồng bộ màu ${hex} cho các ô chữ`, "ok");
        }}
      />

      {/* ==================== SETTINGS MODAL ==================== */}
      <SettingsDialog
        open={settingsOpen}
        config={config}
        onClose={() => setSettingsOpen(false)}
        onConfigUpdated={setConfig}
        onNotify={notify}
      />

      {/* ==================== TOAST NOTIFICATION ==================== */}
      {toast && (
        <div
          role="status"
          aria-live="polite"
          className="fixed bottom-4 left-1/2 -translate-x-1/2 px-4 py-2 rounded-xl shadow-xl border text-xs font-semibold z-50"
          style={{
            background: "var(--bg-surface)",
            borderColor:
              toast.tone === "ok"
                ? "var(--status-ok)"
                : toast.tone === "warn"
                  ? "var(--status-warn)"
                  : "var(--status-danger)",
            color: "var(--text-primary)",
          }}
        >
          {toast.msg}
        </div>
      )}
    </div>
  );
}
