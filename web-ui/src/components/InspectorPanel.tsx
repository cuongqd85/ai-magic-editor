import React, { useState } from "react";
import {
  Check,
  Copy,
  Eraser,
  Layers,
  Paperclip,
  Pipette,
  Plus,
  RefreshCw,
  ScanSearch,
  Sparkles,
  Trash2,
  Wand2,
} from "lucide-react";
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
} from "../types";
import { apiUrl } from "../api";

interface InspectorPanelProps {
  doc: DocumentState | null;
  config: AppConfig | null;
  mode: StudioMode;
  busy: boolean;
  providerNote: string;
  previewDataUrl: string | null;
  // Mode: command
  cmdText: string;
  onChangeCmdText: (v: string) => void;
  cmdDrawRoi: boolean;
  onToggleCmdDrawRoi: (v: boolean) => void;
  cmdRoiBox: Box4 | null;
  onClearCmdRoi: () => void;
  cmdAttachment: {
    attachmentId?: string;
    assetName?: string;
    previewUrl: string;
    removeBg: boolean;
  } | null;
  onAttachFile: (file: File, removeBg: boolean) => void;
  onAttachAsset: (assetName: string) => void;
  onToggleAttachRmbg: (v: boolean) => void;
  onClearAttachment: () => void;
  onRunPlanCommand: () => void;
  onRunVisualCommand: () => void;
  onRunPlanPlacement: () => void;
  cmdPlacements: PlacementOption[];
  cmdPlacementIdx: number;
  onSelectPlacementIdx: (i: number) => void;
  cmdPlaceSummary: string;
  cmdPlaceConfig: {
    center_x: number;
    center_y: number;
    target_width: number;
    rotation_deg: number;
    opacity_pct: number;
    blend_mode: "normal" | "multiply";
    clean_under: boolean;
  };
  onChangeCmdPlaceConfig: (patch: Partial<InspectorPanelProps["cmdPlaceConfig"]>) => void;
  cmdOperations: TextOperation[];
  onUpdateCmdOp: (idx: number, patch: Partial<TextOperation>) => void;
  cmdSummary: string;
  cmdDeskewAngle: number;
  cmdScannedRegions: TextOperation[];
  onScanRegions: (scanMode: "pdf" | "ai" | "cv") => void;
  onUpdateScannedRegion: (idx: number, patch: Partial<TextOperation>) => void;
  onPushScannedToPreview: () => void;
  onClearScanned: () => void;
  onPdfFindReplace: (query: string, replacement: string) => void;
  onPreviewCommand: () => void;
  onApplyCommand: () => void;
  onCancelCommandPreview: () => void;
  onTransferOpsToBatch: () => void;
  // Mode: text
  batchBoxes: BatchBoxEntry[];
  selectedBoxId: string | null;
  onSelectBox: (id: string) => void;
  onAddManualBox: () => void;
  onDeleteBatchBox: (id: string) => void;
  onUpdateBatchBox: (id: string, patch: Partial<BatchBoxEntry>) => void;
  onAnalyzeBox: (id: string) => void;
  onAnalyzeAllBoxes: () => void;
  onWipeBox: (id: string) => void;
  onPreviewBatchText: () => void;
  onApplyBatchText: () => void;
  // Mode: inpaint
  inpaintTool: InpaintDrawMode;
  onChangeInpaintTool: (t: InpaintDrawMode) => void;
  inpaintBrushSize: number;
  onChangeInpaintBrushSize: (n: number) => void;
  inpaintDilate: number;
  onChangeInpaintDilate: (n: number) => void;
  inpaintFeather: number;
  onChangeInpaintFeather: (n: number) => void;
  inpaintEngine: InpaintEngine;
  onChangeInpaintEngine: (e: InpaintEngine) => void;
  inpaintPrompt: string;
  onChangeInpaintPrompt: (v: string) => void;
  hasInpaintMask: boolean;
  onRunInpaint: () => void;
  onApplyInpaint: () => void;
  onCancelInpaintPreview: () => void;
  // Mode: composite
  assets: string[];
  onRefreshAssets: () => void;
  compositeState: {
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
  };
  onChangeComposite: (patch: Partial<InspectorPanelProps["compositeState"]>) => void;
  onLoadAssetToComposite: (name: string) => void;
  onDeleteAsset: (name: string) => void;
  onUploadCompositeFile: (file: File) => void;
  onRunRemoveBg: () => void;
  onResetCompositeOrig: () => void;
  onSaveCurrentAsset: (name: string) => void;
  onPreviewComposite: () => void;
  onApplyComposite: () => void;
  // Mode: tools
  proAction: ProToolAction;
  onChangeProAction: (a: ProToolAction) => void;
  eyedropperRadius: number;
  onChangeEyedropperRadius: (r: number) => void;
  pickedColor: { hex: string; rgb: [number, number, number]; pt: [number, number] | null };
  proColorHex: string;
  onChangeProColorHex: (hex: string) => void;
  proAutoMatchBg: boolean;
  onChangeProAutoMatchBg: (v: boolean) => void;
  proStrokeWidth: number;
  onChangeProStrokeWidth: (n: number) => void;
  proOpacity: number;
  onChangeProOpacity: (n: number) => void;
  shapes: ShapeItem[];
  onClearShapes: () => void;
  onUndoShape: () => void;
  onPreviewShapes: () => void;
  onApplyShapes: () => void;
  onSyncPickedColorToBatch: (hex: string) => void;
}

export const InspectorPanel: React.FC<InspectorPanelProps> = (props) => {
  const { doc, config, mode, busy, providerNote, previewDataUrl } = props;
  const [findQ, setFindQ] = useState("");
  const [replQ, setReplQ] = useState("");
  const [newAssetName, setNewAssetName] = useState("");
  const [copiedHex, setCopiedHex] = useState(false);

  const fonts = config?.catalogs.fonts || ["Arial", "Times New Roman", "DejaVu Sans"];

  if (!doc) {
    return (
      <aside className="studio-inspector p-5 text-xs space-y-4">
        <div className="space-y-1">
          <h2 className="text-sm font-semibold">Trình điều khiển Studio</h2>
          <p style={{ color: "var(--text-secondary)" }}>
            Tải lên ảnh hoặc PDF ở khung trung tâm để mở khóa toàn bộ công cụ AI và chỉnh sửa chuẩn pixel.
          </p>
        </div>
        <div
          className="rounded-xl p-3.5 border space-y-2"
          style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
        >
          <div className="font-semibold">5 Chế độ tích hợp</div>
          <ul className="space-y-1.5 list-disc pl-4" style={{ color: "var(--text-secondary)" }}>
            <li>Ra lệnh AI tiếng Việt tự nhiên + Quét vùng chọn sửa</li>
            <li>Sửa chữ hàng loạt chuẩn Font, Màu mực &amp; Baseline</li>
            <li>Xóa vật thể / con dấu (Gemini, Cloudflare, Replicate, OpenCV)</li>
            <li>Ghép con dấu, chữ ký &amp; tách nền thông minh</li>
            <li>Hút màu, che nhanh &amp; vẽ đường kẻ/mũi tên</li>
          </ul>
        </div>
      </aside>
    );
  }

  return (
    <aside className="studio-inspector p-4 space-y-4 text-xs">
      {providerNote && (
        <div
          className="px-3 py-2 rounded-lg border text-[11px] font-medium"
          style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
        >
          {providerNote}
        </div>
      )}

      {/* ==================== MODE 0: AI COMMAND ==================== */}
      {mode === "command" && (
        <div className="space-y-3.5">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold flex items-center gap-1.5">
              <Sparkles className="w-4 h-4" style={{ color: "var(--accent-primary)" }} aria-hidden="true" />
              Ra lệnh AI (PDFSimpli)
            </h2>
            <span
              className="px-2 py-0.5 rounded-full text-[10px] font-semibold"
              style={{
                background: doc.has_pdf_text_layer ? "rgba(21,128,61,0.16)" : "rgba(2,132,199,0.16)",
                color: doc.has_pdf_text_layer ? "var(--status-ok)" : "var(--accent-secondary)",
              }}
            >
              {doc.has_pdf_text_layer ? `PDF chữ gốc (${doc.pdf_lines_count})` : "Ảnh / Scan"}
            </span>
          </div>

          {/* ROI toggle */}
          <div
            className="flex items-center justify-between p-2.5 rounded-xl border"
            style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
          >
            <label className="flex items-center gap-2 cursor-pointer font-medium">
              <input
                type="checkbox"
                checked={props.cmdDrawRoi}
                onChange={(e) => props.onToggleCmdDrawRoi(e.target.checked)}
              />
              <span>Khoanh vùng mục tiêu (ROI)</span>
            </label>
            {props.cmdRoiBox && (
              <button
                type="button"
                onClick={props.onClearCmdRoi}
                className="text-[11px] underline cursor-pointer"
                style={{ color: "var(--status-danger)" }}
              >
                Bỏ ROI
              </button>
            )}
          </div>

          {/* Quick pills */}
          <div className="flex flex-wrap gap-1.5">
            {[
              ["Đổi ngày", "Đổi ngày tháng trên tài liệu thành ngày 15/12/2026"],
              ["Sửa chính tả", "Kiểm tra và sửa toàn bộ lỗi chính tả tiếng Việt trên trang này, giữ nguyên định dạng."],
              ["Đóng dấu/ký", "Đóng con dấu / chữ ký đã đính kèm vào đúng vị trí ký tên ở góc dưới bên phải, tự tách nền và hòa trộn mực thật."],
              ["Làm sạch nền", "Xóa con dấu cũ và làm sạch các vết bẩn mờ trên giấy, giữ nguyên toàn bộ chữ và đường kẻ bảng."],
            ].map(([lbl, val]) => (
              <button
                key={lbl}
                type="button"
                onClick={() => props.onChangeCmdText(val)}
                className="px-2.5 py-1 rounded-full border text-[11px] cursor-pointer hover:opacity-85"
                style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
              >
                {lbl}
              </button>
            ))}
          </div>

          <label className="block space-y-1">
            <span className="font-medium">Lệnh chỉnh sửa tự nhiên</span>
            <textarea
              rows={3}
              value={props.cmdText}
              onChange={(e) => props.onChangeCmdText(e.target.value)}
              onPaste={(e) => {
                const items = e.clipboardData?.items;
                if (!items) return;
                for (const item of items) {
                  if (item.type.startsWith("image/")) {
                    const f = item.getAsFile();
                    if (f) {
                      e.preventDefault();
                      props.onAttachFile(f, true);
                      break;
                    }
                  }
                }
              }}
              placeholder="VD: Đổi 'Nguyễn Văn A' thành 'Trần Văn B', hoặc Ctrl+V dán ảnh con dấu rồi gõ 'Đóng dấu vào góc dưới phải'"
              className="w-full p-2.5 rounded-xl border resize-y"
              style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
            />
          </label>

          {/* Inline attachment for AI placement */}
          <div
            className="rounded-xl p-3 border space-y-2.5"
            style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
          >
            <div className="flex items-center justify-between">
              <span className="font-semibold flex items-center gap-1.5">
                <Paperclip className="w-3.5 h-3.5" aria-hidden="true" />
                Đính kèm / Dán ảnh để ghép
              </span>
              {props.cmdAttachment && (
                <button
                  type="button"
                  onClick={props.onClearAttachment}
                  className="text-[11px] underline cursor-pointer"
                  style={{ color: "var(--status-danger)" }}
                >
                  Gỡ ảnh
                </button>
              )}
            </div>

            <div className="flex gap-2">
              <label
                className="flex-1 text-center py-1.5 px-2 rounded-lg border cursor-pointer font-medium"
                style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
              >
                Chọn ảnh...
                <input
                  type="file"
                  accept=".png,.jpg,.jpeg,.webp"
                  className="sr-only"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) props.onAttachFile(f, true);
                    e.target.value = "";
                  }}
                />
              </label>
              {props.assets.length > 0 && (
                <select
                  value=""
                  onChange={(e) => {
                    if (e.target.value) props.onAttachAsset(e.target.value);
                  }}
                  className="flex-1 py-1.5 px-2 rounded-lg border"
                  style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                >
                  <option value="">— Thư viện mẫu —</option>
                  {props.assets.map((a) => (
                    <option key={a} value={a}>
                      {a}
                    </option>
                  ))}
                </select>
              )}
            </div>

            {props.cmdAttachment && (
              <div className="flex items-center gap-3 pt-1">
                <img
                  src={props.cmdAttachment.previewUrl}
                  alt="Ảnh đính kèm"
                  className="w-16 h-16 object-contain rounded-lg checkerboard border"
                  style={{ borderColor: "var(--border-subtle)" }}
                />
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={props.cmdAttachment.removeBg}
                    onChange={(e) => props.onToggleAttachRmbg(e.target.checked)}
                  />
                  <span>Tự tách nền giấy trắng</span>
                </label>
              </div>
            )}
          </div>

          {/* Action CTA row */}
          {props.cmdAttachment ? (
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                disabled={busy}
                onClick={props.onRunPlanPlacement}
                className="py-2 px-3 rounded-xl font-semibold cursor-pointer disabled:opacity-50"
                style={{ background: "var(--accent-primary)", color: "var(--accent-primary-ink)" }}
              >
                {busy ? "Đang phân tích..." : "Đề xuất vị trí ghép"}
              </button>
              <button
                type="button"
                disabled={busy || !props.cmdText.trim()}
                onClick={props.onRunPlanCommand}
                className="py-2 px-3 rounded-xl border font-medium cursor-pointer disabled:opacity-50"
                style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
              >
                Chỉ sửa chữ
              </button>
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                disabled={busy || !props.cmdText.trim()}
                onClick={props.onRunPlanCommand}
                className="py-2 px-3 rounded-xl font-semibold cursor-pointer disabled:opacity-50"
                style={{ background: "var(--accent-primary)", color: "var(--accent-primary-ink)" }}
              >
                {busy ? "Đang xử lý..." : "Thực thi Lệnh AI"}
              </button>
              <button
                type="button"
                disabled={busy || !props.cmdText.trim()}
                onClick={props.onRunVisualCommand}
                className="py-2 px-3 rounded-xl border font-medium cursor-pointer disabled:opacity-50"
                style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
              >
                AI Tái tạo ảnh
              </button>
            </div>
          )}

          {/* Region scanner */}
          <details
            className="rounded-xl border p-3"
            style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
            open={props.cmdScannedRegions.length > 0}
          >
            <summary className="font-semibold cursor-pointer flex items-center gap-1.5">
              <ScanSearch className="w-3.5 h-3.5" aria-hidden="true" />
              Quét vùng chọn sửa ({props.cmdScannedRegions.length} vùng)
            </summary>
            <div className="mt-2.5 space-y-2">
              <div className="grid grid-cols-2 gap-2">
                {doc.has_pdf_text_layer ? (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => props.onScanRegions("pdf")}
                    className="py-1.5 px-2 rounded-lg font-medium cursor-pointer"
                    style={{ background: "var(--accent-primary)", color: "var(--accent-primary-ink)" }}
                  >
                    Quét PDF (0 Token)
                  </button>
                ) : (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => props.onScanRegions("ai")}
                    className="py-1.5 px-2 rounded-lg font-medium cursor-pointer"
                    style={{ background: "var(--accent-primary)", color: "var(--accent-primary-ink)" }}
                  >
                    AI Quét chữ
                  </button>
                )}
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => props.onScanRegions("cv")}
                  className="py-1.5 px-2 rounded-lg border font-medium cursor-pointer"
                  style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                >
                  CV Quét nhanh
                </button>
              </div>

              {props.cmdScannedRegions.length > 0 && (
                <div className="space-y-2 max-h-56 overflow-y-auto pr-1">
                  {props.cmdScannedRegions.map((reg, idx) => (
                    <div
                      key={idx}
                      className="p-2 rounded-lg border space-y-1.5"
                      style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                    >
                      <label className="flex items-center gap-2 font-medium cursor-pointer">
                        <input
                          type="checkbox"
                          checked={Boolean(reg.selected)}
                          onChange={(e) => props.onUpdateScannedRegion(idx, { selected: e.target.checked })}
                        />
                        <span className="truncate">
                          #{idx + 1}: {reg.old_text || "(chữ)"}
                        </span>
                      </label>
                      <input
                        type="text"
                        value={reg.text}
                        onChange={(e) => props.onUpdateScannedRegion(idx, { text: e.target.value, selected: true })}
                        placeholder="Chữ mới (trống = xóa)"
                        className="w-full px-2 py-1 rounded border"
                        style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                      />
                    </div>
                  ))}
                  <div className="grid grid-cols-2 gap-2 pt-1">
                    <button
                      type="button"
                      onClick={props.onPushScannedToPreview}
                      className="py-1.5 rounded-lg font-semibold cursor-pointer"
                      style={{ background: "var(--accent-primary)", color: "var(--accent-primary-ink)" }}
                    >
                      Đưa vào Xem trước
                    </button>
                    <button
                      type="button"
                      onClick={props.onClearScanned}
                      className="py-1.5 rounded-lg border cursor-pointer"
                      style={{ borderColor: "var(--border-subtle)" }}
                    >
                      Xóa danh sách
                    </button>
                  </div>
                </div>
              )}
            </div>
          </details>

          {/* Zero-token PDF Find & Replace */}
          {doc.has_pdf_text_layer && (
            <details
              className="rounded-xl border p-3"
              style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
            >
              <summary className="font-semibold cursor-pointer">Tìm &amp; Thay trên PDF (0 Token)</summary>
              <div className="mt-2.5 space-y-2">
                <input
                  type="text"
                  value={findQ}
                  onChange={(e) => setFindQ(e.target.value)}
                  placeholder="Tìm chữ..."
                  className="w-full px-2.5 py-1.5 rounded-lg border"
                  style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                />
                <input
                  type="text"
                  value={replQ}
                  onChange={(e) => setReplQ(e.target.value)}
                  placeholder="Thay bằng..."
                  className="w-full px-2.5 py-1.5 rounded-lg border"
                  style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                />
                <button
                  type="button"
                  disabled={busy || !findQ.trim()}
                  onClick={() => props.onPdfFindReplace(findQ, replQ)}
                  className="w-full py-1.5 rounded-lg font-semibold cursor-pointer disabled:opacity-50"
                  style={{ background: "var(--accent-secondary)", color: "#082f49" }}
                >
                  Tìm &amp; Lập kế hoạch
                </button>
              </div>
            </details>
          )}

          {/* Proposed placements */}
          {props.cmdPlacements.length > 0 && props.cmdAttachment && (
            <div
              className="rounded-xl border p-3 space-y-2.5"
              style={{ background: "var(--bg-elevated)", borderColor: "var(--accent-secondary)" }}
            >
              <div className="font-semibold">Vị trí ghép AI đề xuất</div>
              {props.cmdPlaceSummary && <p style={{ color: "var(--text-secondary)" }}>{props.cmdPlaceSummary}</p>}
              <select
                value={props.cmdPlacementIdx}
                onChange={(e) => props.onSelectPlacementIdx(Number(e.target.value))}
                className="w-full px-2 py-1.5 rounded-lg border"
                style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
              >
                {props.cmdPlacements.map((p, idx) => (
                  <option key={idx} value={idx}>
                    {p.label} — {p.reason || ""}
                  </option>
                ))}
              </select>
              <div className="grid grid-cols-2 gap-2">
                <label className="flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={props.cmdPlaceConfig.blend_mode === "multiply"}
                    onChange={(e) =>
                      props.onChangeCmdPlaceConfig({ blend_mode: e.target.checked ? "multiply" : "normal" })
                    }
                  />
                  <span>Multiply mực thật</span>
                </label>
                <label className="flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={props.cmdPlaceConfig.clean_under}
                    onChange={(e) => props.onChangeCmdPlaceConfig({ clean_under: e.target.checked })}
                  />
                  <span>Xóa nền bên dưới</span>
                </label>
              </div>
              <div className="grid grid-cols-3 gap-2">
                <label className="space-y-0.5">
                  <span>Rộng: {props.cmdPlaceConfig.target_width}px</span>
                  <input
                    type="range"
                    min={16}
                    max={Math.max(400, doc.width)}
                    value={props.cmdPlaceConfig.target_width}
                    onChange={(e) => props.onChangeCmdPlaceConfig({ target_width: Number(e.target.value) })}
                    className="w-full"
                  />
                </label>
                <label className="space-y-0.5">
                  <span>Xoay: {props.cmdPlaceConfig.rotation_deg}°</span>
                  <input
                    type="range"
                    min={-180}
                    max={180}
                    step={0.5}
                    value={props.cmdPlaceConfig.rotation_deg}
                    onChange={(e) => props.onChangeCmdPlaceConfig({ rotation_deg: Number(e.target.value) })}
                    className="w-full"
                  />
                </label>
                <label className="space-y-0.5">
                  <span>Mờ: {props.cmdPlaceConfig.opacity_pct}%</span>
                  <input
                    type="range"
                    min={10}
                    max={100}
                    value={props.cmdPlaceConfig.opacity_pct}
                    onChange={(e) => props.onChangeCmdPlaceConfig({ opacity_pct: Number(e.target.value) })}
                    className="w-full"
                  />
                </label>
              </div>
            </div>
          )}

          {/* Planned text operations */}
          {props.cmdOperations.length > 0 && (
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-semibold">Kế hoạch sửa chữ ({props.cmdOperations.length} thao tác)</span>
                {Math.abs(props.cmdDeskewAngle) >= 1.5 && (
                  <span className="text-[10px] font-semibold" style={{ color: "var(--status-ok)" }}>
                    Deskew {props.cmdDeskewAngle.toFixed(1)}°
                  </span>
                )}
              </div>
              {props.cmdSummary && <p style={{ color: "var(--text-secondary)" }}>{props.cmdSummary}</p>}

              <div className="space-y-2">
                {props.cmdOperations.map((op, idx) => (
                  <details
                    key={idx}
                    open={props.cmdOperations.length <= 2}
                    className="rounded-xl border p-2.5"
                    style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                  >
                    <summary className="cursor-pointer font-medium flex items-center justify-between gap-2">
                      <span className="truncate">
                        #{idx + 1}: "{op.old_text || ""}" → "{op.text || "(xóa)"}"
                      </span>
                      <input
                        type="checkbox"
                        checked={op.enabled}
                        onChange={(e) => props.onUpdateCmdOp(idx, { enabled: e.target.checked })}
                        onClick={(e) => e.stopPropagation()}
                      />
                    </summary>
                    <div className="mt-2 space-y-2">
                      <input
                        type="text"
                        value={op.text}
                        onChange={(e) => props.onUpdateCmdOp(idx, { text: e.target.value })}
                        placeholder="Chữ mới (để trống = xóa)"
                        className="w-full px-2 py-1 rounded border"
                        style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                      />
                      <div className="grid grid-cols-3 gap-1.5">
                        <select
                          value={fonts.includes(op.font_name) ? op.font_name : fonts[0]}
                          onChange={(e) => props.onUpdateCmdOp(idx, { font_name: e.target.value })}
                          className="col-span-2 px-1.5 py-1 rounded border"
                          style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                        >
                          {fonts.map((f) => (
                            <option key={f} value={f}>
                              {f}
                            </option>
                          ))}
                        </select>
                        <input
                          type="number"
                          min={6}
                          max={260}
                          value={op.font_size_px}
                          onChange={(e) => props.onUpdateCmdOp(idx, { font_size_px: Number(e.target.value) })}
                          className="px-1.5 py-1 rounded border mono-code"
                          style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                        />
                      </div>
                      <div className="flex items-center gap-3">
                        <input
                          type="color"
                          value={op.text_color_hex || "#111111"}
                          onChange={(e) => props.onUpdateCmdOp(idx, { text_color_hex: e.target.value })}
                        />
                        <label className="flex items-center gap-1">
                          <input
                            type="checkbox"
                            checked={op.bold}
                            onChange={(e) => props.onUpdateCmdOp(idx, { bold: e.target.checked })}
                          />
                          <span>Đậm</span>
                        </label>
                        <label className="flex items-center gap-1">
                          <input
                            type="checkbox"
                            checked={op.italic}
                            onChange={(e) => props.onUpdateCmdOp(idx, { italic: e.target.checked })}
                          />
                          <span>Nghiêng</span>
                        </label>
                      </div>
                    </div>
                  </details>
                ))}
              </div>
            </div>
          )}

          {/* Preview / Apply Command Result */}
          {(props.cmdOperations.length > 0 || props.cmdPlacements.length > 0 || previewDataUrl) && (
            <div className="space-y-2 pt-2 border-t" style={{ borderColor: "var(--border-subtle)" }}>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  disabled={busy}
                  onClick={props.onPreviewCommand}
                  className="py-2 px-3 rounded-xl border font-semibold cursor-pointer"
                  style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                >
                  Cập nhật Xem trước
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={props.onApplyCommand}
                  className="py-2 px-3 rounded-xl font-semibold cursor-pointer"
                  style={{ background: "var(--status-ok)", color: "#052e16" }}
                >
                  Áp dụng vào tài liệu
                </button>
              </div>
              <div className="flex gap-2">
                {props.cmdOperations.length > 0 && (
                  <button
                    type="button"
                    onClick={props.onTransferOpsToBatch}
                    className="flex-1 py-1.5 px-2.5 rounded-lg border text-[11px] cursor-pointer"
                    style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                  >
                    Chỉnh khung trên Batch Canvas
                  </button>
                )}
                <button
                  type="button"
                  onClick={props.onCancelCommandPreview}
                  className="py-1.5 px-2.5 rounded-lg border text-[11px] cursor-pointer"
                  style={{ borderColor: "var(--border-subtle)" }}
                >
                  Hủy
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ==================== MODE 1: BATCH TEXT ==================== */}
      {mode === "text" && (
        <div className="space-y-3.5">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">Sửa chữ chuẩn xác ({props.batchBoxes.length} ô)</h2>
            <button
              type="button"
              onClick={props.onAddManualBox}
              className="px-2.5 py-1 rounded-lg border flex items-center gap-1 cursor-pointer"
              style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
            >
              <Plus className="w-3.5 h-3.5" aria-hidden="true" /> Thêm ô
            </button>
          </div>

          {props.batchBoxes.length === 0 ? (
            <div
              className="rounded-xl p-3.5 border space-y-1.5"
              style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)", color: "var(--text-secondary)" }}
            >
              <p className="font-semibold" style={{ color: "var(--text-primary)" }}>
                Khoanh 1 hoặc nhiều khung lên chữ cũ ở giữa màn hình
              </p>
              <p>PDF gốc tự đọc Font/Màu/Baseline (0 Token). Ảnh/Scan tự đo bằng CV hoặc bấm AI+CV đọc ô.</p>
            </div>
          ) : (
            <>
              <button
                type="button"
                disabled={busy}
                onClick={props.onAnalyzeAllBoxes}
                className="w-full py-2 px-3 rounded-xl font-semibold cursor-pointer disabled:opacity-50"
                style={{ background: "var(--accent-primary)", color: "var(--accent-primary-ink)" }}
              >
                {busy ? "Đang phân tích..." : `AI + CV Nhận diện tất cả (${props.batchBoxes.length} ô)`}
              </button>

              <div className="space-y-2.5">
                {props.batchBoxes.map((box, idx) => {
                  const isSel = box.id === props.selectedBoxId;
                  return (
                    <details
                      key={box.id}
                      open={isSel || props.batchBoxes.length <= 2}
                      onToggle={(e) => {
                        if ((e.target as HTMLDetailsElement).open) props.onSelectBox(box.id);
                      }}
                      className="rounded-xl border p-3 space-y-2"
                      style={{
                        background: "var(--bg-elevated)",
                        borderColor: isSel ? "var(--accent-primary)" : "var(--border-subtle)",
                      }}
                    >
                      <summary className="cursor-pointer font-semibold flex items-center justify-between gap-2">
                        <span className="truncate">
                          Ô #{idx + 1} [{box.detect_source === "pdf_native" ? "PDF gốc" : box.detect_source}] —{" "}
                          {box.text.trim().slice(0, 18) || "Chưa nhập"}
                        </span>
                        <input
                          type="checkbox"
                          checked={box.enabled}
                          onChange={(e) => props.onUpdateBatchBox(box.id, { enabled: e.target.checked })}
                          onClick={(e) => e.stopPropagation()}
                        />
                      </summary>

                      <div className="space-y-2.5 pt-2">
                        <div className="grid grid-cols-3 gap-1.5">
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => props.onAnalyzeBox(box.id)}
                            className="py-1 px-2 rounded-lg border text-[11px] font-medium cursor-pointer"
                            style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                          >
                            AI+CV đọc
                          </button>
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => props.onWipeBox(box.id)}
                            className="py-1 px-2 rounded-lg border text-[11px] font-medium cursor-pointer"
                            style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                          >
                            AI xóa nền
                          </button>
                          <button
                            type="button"
                            onClick={() => props.onDeleteBatchBox(box.id)}
                            className="py-1 px-2 rounded-lg border text-[11px] cursor-pointer"
                            style={{ borderColor: "var(--status-danger)", color: "var(--status-danger)" }}
                          >
                            Xóa ô
                          </button>
                        </div>

                        <textarea
                          rows={2}
                          value={box.text}
                          onChange={(e) => props.onUpdateBatchBox(box.id, { text: e.target.value })}
                          placeholder="Nhập chữ thay thế..."
                          className="w-full p-2 rounded-lg border"
                          style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                        />

                        <div className="grid grid-cols-2 gap-2">
                          <select
                            value={fonts.includes(box.font_name) ? box.font_name : fonts[0]}
                            onChange={(e) => props.onUpdateBatchBox(box.id, { font_name: e.target.value })}
                            className="px-2 py-1.5 rounded-lg border"
                            style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                          >
                            {fonts.map((f) => (
                              <option key={f} value={f}>
                                {f}
                              </option>
                            ))}
                          </select>
                          <select
                            value={box.align}
                            onChange={(e) =>
                              props.onUpdateBatchBox(box.id, { align: e.target.value as "left" | "center" | "right" })
                            }
                            className="px-2 py-1.5 rounded-lg border"
                            style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                          >
                            <option value="left">Căn trái</option>
                            <option value="center">Căn giữa</option>
                            <option value="right">Căn phải</option>
                          </select>
                        </div>

                        <div className="flex flex-wrap items-center gap-3">
                          <label className="flex items-center gap-1">
                            <span>Chữ</span>
                            <input
                              type="color"
                              value={box.text_color_hex}
                              onChange={(e) => props.onUpdateBatchBox(box.id, { text_color_hex: e.target.value })}
                            />
                          </label>
                          <label className="flex items-center gap-1">
                            <span>Nền</span>
                            <input
                              type="color"
                              value={box.bg_color_hex}
                              onChange={(e) => props.onUpdateBatchBox(box.id, { bg_color_hex: e.target.value })}
                            />
                          </label>
                          <label className="flex items-center gap-1 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={box.bold}
                              onChange={(e) => props.onUpdateBatchBox(box.id, { bold: e.target.checked })}
                            />
                            <span>Đậm</span>
                          </label>
                          <label className="flex items-center gap-1 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={box.italic}
                              onChange={(e) => props.onUpdateBatchBox(box.id, { italic: e.target.checked })}
                            />
                            <span>Nghiêng</span>
                          </label>
                        </div>

                        <label className="block space-y-1">
                          <span>Xử lý nền chữ cũ</span>
                          <select
                            value={box.bg_mode}
                            onChange={(e) =>
                              props.onUpdateBatchBox(box.id, {
                                bg_mode: e.target.value as BatchBoxEntry["bg_mode"],
                              })
                            }
                            className="w-full px-2 py-1.5 rounded-lg border"
                            style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                          >
                            <option value="stroke_inpaint">Xóa đúng nét chữ (giữ vân giấy &amp; bảng)</option>
                            <option value="inpaint">OpenCV Inpaint cả khung</option>
                            <option value="fill">Tô màu nền (Fill)</option>
                            <option value="none">Không xóa nền</option>
                          </select>
                        </label>

                        <div className="grid grid-cols-2 gap-2">
                          <label className="space-y-0.5">
                            <span>Cỡ: {box.font_size_px}px</span>
                            <input
                              type="range"
                              min={6}
                              max={260}
                              value={box.font_size_px}
                              onChange={(e) => props.onUpdateBatchBox(box.id, { font_size_px: Number(e.target.value) })}
                              className="w-full"
                            />
                          </label>
                          <label className="space-y-0.5">
                            <span>Xoay: {box.rotation_deg}°</span>
                            <input
                              type="range"
                              min={-45}
                              max={45}
                              step={0.5}
                              value={box.rotation_deg}
                              onChange={(e) => props.onUpdateBatchBox(box.id, { rotation_deg: Number(e.target.value) })}
                              className="w-full"
                            />
                          </label>
                          <label className="space-y-0.5">
                            <span>Dịch X: {box.offset_x}px</span>
                            <input
                              type="range"
                              min={-120}
                              max={120}
                              value={box.offset_x}
                              onChange={(e) => props.onUpdateBatchBox(box.id, { offset_x: Number(e.target.value) })}
                              className="w-full"
                            />
                          </label>
                          <label className="space-y-0.5">
                            <span>Dịch Y: {box.offset_y}px</span>
                            <input
                              type="range"
                              min={-120}
                              max={120}
                              value={box.offset_y}
                              onChange={(e) => props.onUpdateBatchBox(box.id, { offset_y: Number(e.target.value) })}
                              className="w-full"
                            />
                          </label>
                        </div>

                        <div className="flex flex-wrap gap-3">
                          <label className="flex items-center gap-1 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={box.use_exact_baseline}
                              onChange={(e) => props.onUpdateBatchBox(box.id, { use_exact_baseline: e.target.checked })}
                            />
                            <span>Khớp Baseline</span>
                          </label>
                          <label className="flex items-center gap-1 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={box.auto_fit}
                              onChange={(e) => props.onUpdateBatchBox(box.id, { auto_fit: e.target.checked })}
                            />
                            <span>Auto-fit</span>
                          </label>
                          <label className="flex items-center gap-1 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={box.ink_blend === "multiply"}
                              onChange={(e) =>
                                props.onUpdateBatchBox(box.id, { ink_blend: e.target.checked ? "multiply" : "normal" })
                              }
                            />
                            <span>Multiply</span>
                          </label>
                        </div>
                      </div>
                    </details>
                  );
                })}
              </div>

              <div className="grid grid-cols-2 gap-2 pt-2 border-t" style={{ borderColor: "var(--border-subtle)" }}>
                <button
                  type="button"
                  disabled={busy}
                  onClick={props.onPreviewBatchText}
                  className="py-2 px-3 rounded-xl border font-semibold cursor-pointer"
                  style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                >
                  Xem trước
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={props.onApplyBatchText}
                  className="py-2 px-3 rounded-xl font-semibold cursor-pointer"
                  style={{ background: "var(--status-ok)", color: "#052e16" }}
                >
                  Áp dụng tất cả
                </button>
              </div>
            </>
          )}
        </div>
      )}

      {/* ==================== MODE 2: INPAINT ==================== */}
      {mode === "inpaint" && (
        <div className="space-y-3.5">
          <h2 className="text-sm font-semibold flex items-center gap-1.5">
            <Eraser className="w-4 h-4" style={{ color: "var(--status-danger)" }} aria-hidden="true" />
            Xóa vật thể &amp; Tái tạo nền
          </h2>

          <div className="grid grid-cols-3 gap-1.5">
            {(
              [
                ["freedraw", "Cọ vẽ"],
                ["rect", "Khung"],
                ["polygon", "Đa giác"],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => props.onChangeInpaintTool(k)}
                className="py-1.5 rounded-lg border font-medium cursor-pointer"
                style={{
                  background: props.inpaintTool === k ? "var(--accent-primary)" : "var(--bg-elevated)",
                  color: props.inpaintTool === k ? "var(--accent-primary-ink)" : "var(--text-primary)",
                  borderColor: "var(--border-subtle)",
                }}
              >
                {lbl}
              </button>
            ))}
          </div>

          <div className="space-y-2.5 p-3 rounded-xl border" style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}>
            <label className="block space-y-1">
              <span>Cỡ cọ: {props.inpaintBrushSize}px</span>
              <input
                type="range"
                min={6}
                max={100}
                disabled={props.inpaintTool !== "freedraw"}
                value={props.inpaintBrushSize}
                onChange={(e) => props.onChangeInpaintBrushSize(Number(e.target.value))}
                className="w-full"
              />
            </label>
            <label className="block space-y-1">
              <span>Mở rộng mask: {props.inpaintDilate}px</span>
              <input
                type="range"
                min={0}
                max={25}
                value={props.inpaintDilate}
                onChange={(e) => props.onChangeInpaintDilate(Number(e.target.value))}
                className="w-full"
              />
            </label>
            <label className="block space-y-1">
              <span>Làm mềm viền: {props.inpaintFeather}px</span>
              <input
                type="range"
                min={0}
                max={18}
                value={props.inpaintFeather}
                onChange={(e) => props.onChangeInpaintFeather(Number(e.target.value))}
                className="w-full"
              />
            </label>
          </div>

          <label className="block space-y-1">
            <span className="font-medium">Động cơ xử lý</span>
            <select
              value={props.inpaintEngine}
              onChange={(e) => props.onChangeInpaintEngine(e.target.value as InpaintEngine)}
              className="w-full px-2.5 py-2 rounded-xl border"
              style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
            >
              <option value="auto">Tự động ưu tiên tốt nhất</option>
              <option value="gemini">Gemini AI Inpainting</option>
              <option value="cloudflare">Cloudflare Workers AI (Free)</option>
              <option value="replicate">Replicate LaMa / SDXL</option>
              <option value="opencv">OpenCV Telea (Offline 0 Token)</option>
            </select>
          </label>

          <label className="block space-y-1">
            <span className="font-medium">Gợi ý thêm cho AI (tùy chọn)</span>
            <input
              type="text"
              value={props.inpaintPrompt}
              onChange={(e) => props.onChangeInpaintPrompt(e.target.value)}
              placeholder="VD: Xóa con dấu, giữ nguyên đường kẻ bảng..."
              className="w-full px-2.5 py-2 rounded-xl border"
              style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
            />
          </label>

          <button
            type="button"
            disabled={busy || !props.hasInpaintMask}
            onClick={props.onRunInpaint}
            className="w-full py-2.5 px-3 rounded-xl font-semibold cursor-pointer disabled:opacity-50"
            style={{ background: "var(--accent-primary)", color: "var(--accent-primary-ink)" }}
          >
            {busy ? "Đang xóa & tái tạo nền..." : "Thực hiện Xóa & Tái tạo"}
          </button>

          {previewDataUrl && (
            <div className="grid grid-cols-2 gap-2 pt-2 border-t" style={{ borderColor: "var(--border-subtle)" }}>
              <button
                type="button"
                disabled={busy}
                onClick={props.onApplyInpaint}
                className="py-2 rounded-xl font-semibold cursor-pointer"
                style={{ background: "var(--status-ok)", color: "#052e16" }}
              >
                Áp dụng kết quả
              </button>
              <button
                type="button"
                onClick={props.onCancelInpaintPreview}
                className="py-2 rounded-xl border cursor-pointer"
                style={{ borderColor: "var(--border-subtle)" }}
              >
                Hủy xem trước
              </button>
            </div>
          )}
        </div>
      )}

      {/* ==================== MODE 3: COMPOSITE & ASSETS ==================== */}
      {mode === "composite" && (
        <div className="space-y-3.5">
          <h2 className="text-sm font-semibold flex items-center gap-1.5">
            <Layers className="w-4 h-4" style={{ color: "var(--accent-secondary)" }} aria-hidden="true" />
            Ghép Con dấu, Chữ ký &amp; Tách nền
          </h2>

          {/* Saved Assets Library */}
          <div className="p-3 rounded-xl border space-y-2" style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}>
            <div className="flex items-center justify-between">
              <span className="font-semibold">Thư viện mẫu ({props.assets.length})</span>
              <button type="button" onClick={props.onRefreshAssets} className="p-1 cursor-pointer" aria-label="Tải lại thư viện">
                <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            </div>
            {props.assets.length > 0 ? (
              <div className="grid grid-cols-2 gap-2 max-h-40 overflow-y-auto">
                {props.assets.map((name) => (
                  <div
                    key={name}
                    className="p-1.5 rounded-lg border flex flex-col gap-1"
                    style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                  >
                    <img
                      src={apiUrl(`/api/assets/${encodeURIComponent(name)}`)}
                      alt={name}
                      className="h-12 w-full object-contain checkerboard rounded"
                    />
                    <div className="flex items-center justify-between gap-1">
                      <button
                        type="button"
                        onClick={() => props.onLoadAssetToComposite(name)}
                        className="truncate text-[11px] font-medium hover:underline cursor-pointer text-left"
                      >
                        {name}
                      </button>
                      <button
                        type="button"
                        onClick={() => props.onDeleteAsset(name)}
                        aria-label={`Xóa mẫu ${name}`}
                        className="text-[11px] cursor-pointer"
                        style={{ color: "var(--status-danger)" }}
                      >
                        <Trash2 className="w-3 h-3" aria-hidden="true" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <p style={{ color: "var(--text-secondary)" }}>Chưa có mẫu nào trong thư viện.</p>
            )}
          </div>

          <label
            className="flex items-center justify-center gap-2 p-2.5 rounded-xl border border-dashed cursor-pointer font-medium"
            style={{ borderColor: "var(--border-strong)", background: "var(--bg-elevated)" }}
          >
            Tải ảnh Con dấu / Chữ ký / Logo
            <input
              type="file"
              accept=".png,.jpg,.jpeg,.webp"
              className="sr-only"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) props.onUploadCompositeFile(f);
                e.target.value = "";
              }}
            />
          </label>

          {props.compositeState.processedDataUrl && (
            <div className="space-y-3">
              <div className="flex items-center gap-3 p-2.5 rounded-xl border" style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}>
                <img
                  src={props.compositeState.processedDataUrl}
                  alt="Ảnh phụ đã xử lý"
                  className="w-20 h-20 object-contain checkerboard rounded-lg border"
                  style={{ borderColor: "var(--border-subtle)" }}
                />
                <div className="flex-1 space-y-1.5">
                  <select
                    value={props.compositeState.rmbgMode}
                    onChange={(e) => props.onChangeComposite({ rmbgMode: e.target.value })}
                    className="w-full px-2 py-1 rounded border"
                    style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                  >
                    <option value="auto_light">Xóa nền giấy (Con dấu/Chữ ký)</option>
                    <option value="auto_color">Tách nền màu viền (Logo)</option>
                    <option value="grabcut">OpenCV GrabCut</option>
                    <option value="replicate_rmbg">Replicate AI RMBG</option>
                  </select>
                  <div className="flex gap-1.5">
                    <button
                      type="button"
                      disabled={busy}
                      onClick={props.onRunRemoveBg}
                      className="flex-1 py-1 px-2 rounded-lg font-medium flex items-center justify-center gap-1 cursor-pointer"
                      style={{ background: "var(--accent-primary)", color: "var(--accent-primary-ink)" }}
                    >
                      <Wand2 className="w-3 h-3" aria-hidden="true" /> Tách nền
                    </button>
                    <button
                      type="button"
                      onClick={props.onResetCompositeOrig}
                      className="py-1 px-2 rounded-lg border cursor-pointer"
                      style={{ borderColor: "var(--border-subtle)" }}
                    >
                      Gốc
                    </button>
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <label className="space-y-0.5">
                  <span>Độ nhạy: {props.compositeState.sensitivity}</span>
                  <input
                    type="range"
                    min={5}
                    max={90}
                    value={props.compositeState.sensitivity}
                    onChange={(e) => props.onChangeComposite({ sensitivity: Number(e.target.value) })}
                    className="w-full"
                  />
                </label>
                <label className="space-y-0.5">
                  <span>Mịn viền: {props.compositeState.feather}</span>
                  <input
                    type="range"
                    min={0}
                    max={6}
                    value={props.compositeState.feather}
                    onChange={(e) => props.onChangeComposite({ feather: Number(e.target.value) })}
                    className="w-full"
                  />
                </label>
              </div>

              {/* Save to library */}
              <div className="flex gap-1.5">
                <input
                  type="text"
                  value={newAssetName}
                  onChange={(e) => setNewAssetName(e.target.value)}
                  placeholder="Tên mẫu để lưu..."
                  className="flex-1 px-2.5 py-1.5 rounded-lg border"
                  style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                />
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => {
                    props.onSaveCurrentAsset(newAssetName || "mau_con_dau");
                    setNewAssetName("");
                  }}
                  className="px-3 py-1.5 rounded-lg border font-medium cursor-pointer"
                  style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                >
                  Lưu mẫu
                </button>
              </div>

              {/* Transform controls */}
              <div className="p-3 rounded-xl border space-y-2" style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}>
                <div className="grid grid-cols-2 gap-2">
                  <label className="space-y-0.5">
                    <span>Rộng: {props.compositeState.target_width}px</span>
                    <input
                      type="range"
                      min={16}
                      max={Math.max(400, doc.width)}
                      value={props.compositeState.target_width}
                      onChange={(e) => props.onChangeComposite({ target_width: Number(e.target.value) })}
                      className="w-full"
                    />
                  </label>
                  <label className="space-y-0.5">
                    <span>Xoay: {props.compositeState.rotation_deg}°</span>
                    <input
                      type="range"
                      min={-180}
                      max={180}
                      step={0.5}
                      value={props.compositeState.rotation_deg}
                      onChange={(e) => props.onChangeComposite({ rotation_deg: Number(e.target.value) })}
                      className="w-full"
                    />
                  </label>
                  <label className="space-y-0.5">
                    <span>Tâm X: {props.compositeState.center_x}</span>
                    <input
                      type="range"
                      min={0}
                      max={doc.width}
                      value={props.compositeState.center_x}
                      onChange={(e) => props.onChangeComposite({ center_x: Number(e.target.value) })}
                      className="w-full"
                    />
                  </label>
                  <label className="space-y-0.5">
                    <span>Tâm Y: {props.compositeState.center_y}</span>
                    <input
                      type="range"
                      min={0}
                      max={doc.height}
                      value={props.compositeState.center_y}
                      onChange={(e) => props.onChangeComposite({ center_y: Number(e.target.value) })}
                      className="w-full"
                    />
                  </label>
                  <label className="space-y-0.5">
                    <span>Độ mờ: {props.compositeState.opacity_pct}%</span>
                    <input
                      type="range"
                      min={5}
                      max={100}
                      value={props.compositeState.opacity_pct}
                      onChange={(e) => props.onChangeComposite({ opacity_pct: Number(e.target.value) })}
                      className="w-full"
                    />
                  </label>
                  <label className="space-y-0.5">
                    <span>Hòa trộn</span>
                    <select
                      value={props.compositeState.blend_mode}
                      onChange={(e) =>
                        props.onChangeComposite({ blend_mode: e.target.value as "normal" | "multiply" })
                      }
                      className="w-full px-1.5 py-1 rounded border"
                      style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                    >
                      <option value="normal">Normal</option>
                      <option value="multiply">Multiply (Mực thật)</option>
                    </select>
                  </label>
                </div>
                {props.compositeState.clean_box && (
                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={props.compositeState.clean_under}
                      onChange={(e) => props.onChangeComposite({ clean_under: e.target.checked })}
                    />
                    <span>Xóa vùng khoanh bên dưới trước khi ghép</span>
                  </label>
                )}
              </div>

              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  disabled={busy}
                  onClick={props.onPreviewComposite}
                  className="py-2 rounded-xl border font-semibold cursor-pointer"
                  style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                >
                  Xem trước ghép
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={props.onApplyComposite}
                  className="py-2 rounded-xl font-semibold cursor-pointer"
                  style={{ background: "var(--status-ok)", color: "#052e16" }}
                >
                  Áp dụng ghép ảnh
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ==================== MODE 4: PRO TOOLS ==================== */}
      {mode === "tools" && (
        <div className="space-y-3.5">
          <h2 className="text-sm font-semibold flex items-center gap-1.5">
            <Pipette className="w-4 h-4" style={{ color: "var(--accent-primary)" }} aria-hidden="true" />
            Hút màu &amp; Vẽ hình (0 Token)
          </h2>

          <div className="space-y-1.5">
            {(
              [
                ["eyedropper", "Hút màu (Eyedropper)"],
                ["fill_rect", "Che nhanh / Tô phủ nền"],
                ["outline_rect", "Vẽ khung chữ nhật"],
                ["line", "Vẽ đường thẳng (Sửa kẻ bảng)"],
                ["arrow", "Vẽ mũi tên chỉ dẫn"],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => props.onChangeProAction(k)}
                className="w-full text-left px-3 py-2 rounded-xl border font-medium cursor-pointer"
                style={{
                  background: props.proAction === k ? "var(--accent-primary)" : "var(--bg-elevated)",
                  color: props.proAction === k ? "var(--accent-primary-ink)" : "var(--text-primary)",
                  borderColor: "var(--border-subtle)",
                }}
              >
                {lbl}
              </button>
            ))}
          </div>

          {props.proAction === "eyedropper" ? (
            <div className="p-3 rounded-xl border space-y-3" style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}>
              <label className="flex items-center justify-between">
                <span>Vùng lấy mẫu</span>
                <select
                  value={props.eyedropperRadius}
                  onChange={(e) => props.onChangeEyedropperRadius(Number(e.target.value))}
                  className="px-2 py-1 rounded border"
                  style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                >
                  <option value={1}>Trung bình 3×3</option>
                  <option value={0}>Chính xác 1 px</option>
                </select>
              </label>

              <div className="flex items-center gap-3">
                <span
                  className="w-10 h-10 rounded-lg border shrink-0"
                  style={{ backgroundColor: props.pickedColor.hex, borderColor: "var(--border-strong)" }}
                />
                <div className="min-w-0 flex-1">
                  <div className="font-bold text-sm mono-code flex items-center gap-2">
                    {props.pickedColor.hex}
                    <button
                      type="button"
                      onClick={() => {
                        navigator.clipboard?.writeText(props.pickedColor.hex);
                        setCopiedHex(true);
                        setTimeout(() => setCopiedHex(false), 1200);
                      }}
                      className="p-1 cursor-pointer"
                      aria-label="Sao chép mã màu"
                    >
                      {copiedHex ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                    </button>
                  </div>
                  <div className="mono-code text-[11px]" style={{ color: "var(--text-secondary)" }}>
                    RGB({props.pickedColor.rgb.join(", ")})
                    {props.pickedColor.pt ? ` • (${props.pickedColor.pt[0]}, ${props.pickedColor.pt[1]})` : ""}
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => {
                    props.onChangeProColorHex(props.pickedColor.hex);
                    props.onChangeProAutoMatchBg(false);
                  }}
                  className="py-1.5 px-2 rounded-lg font-medium cursor-pointer"
                  style={{ background: "var(--accent-primary)", color: "var(--accent-primary-ink)" }}
                >
                  Dùng vẽ/che
                </button>
                <button
                  type="button"
                  onClick={() => props.onSyncPickedColorToBatch(props.pickedColor.hex)}
                  className="py-1.5 px-2 rounded-lg border font-medium cursor-pointer"
                  style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                >
                  Gán cho ô chữ
                </button>
              </div>
            </div>
          ) : (
            <div className="p-3 rounded-xl border space-y-2.5" style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}>
              {props.proAction === "fill_rect" && (
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={props.proAutoMatchBg}
                    onChange={(e) => props.onChangeProAutoMatchBg(e.target.checked)}
                  />
                  <span>Tự tiệp màu nền xung quanh</span>
                </label>
              )}

              <div className="flex items-center justify-between gap-2">
                <span>Màu sắc</span>
                <input
                  type="color"
                  disabled={props.proAction === "fill_rect" && props.proAutoMatchBg}
                  value={props.proColorHex}
                  onChange={(e) => props.onChangeProColorHex(e.target.value)}
                />
              </div>

              <label className="block space-y-0.5">
                <span>Độ mờ: {props.proOpacity}%</span>
                <input
                  type="range"
                  min={10}
                  max={100}
                  value={props.proOpacity}
                  onChange={(e) => props.onChangeProOpacity(Number(e.target.value))}
                  className="w-full"
                />
              </label>

              {props.proAction !== "fill_rect" && (
                <label className="block space-y-0.5">
                  <span>Độ dày nét: {props.proStrokeWidth}px</span>
                  <input
                    type="range"
                    min={1}
                    max={24}
                    value={props.proStrokeWidth}
                    onChange={(e) => props.onChangeProStrokeWidth(Number(e.target.value))}
                    className="w-full"
                  />
                </label>
              )}

              <div className="flex items-center justify-between pt-1">
                <span>Đã vẽ: {props.shapes.length} hình</span>
                <div className="flex gap-1.5">
                  <button
                    type="button"
                    disabled={props.shapes.length === 0}
                    onClick={props.onUndoShape}
                    className="px-2 py-1 rounded border cursor-pointer disabled:opacity-40"
                    style={{ borderColor: "var(--border-subtle)" }}
                  >
                    Lùi 1 hình
                  </button>
                  <button
                    type="button"
                    disabled={props.shapes.length === 0}
                    onClick={props.onClearShapes}
                    className="px-2 py-1 rounded border cursor-pointer disabled:opacity-40"
                    style={{ borderColor: "var(--border-subtle)" }}
                  >
                    Xóa hết
                  </button>
                </div>
              </div>

              {props.shapes.length > 0 && (
                <div className="grid grid-cols-2 gap-2 pt-1">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={props.onPreviewShapes}
                    className="py-2 rounded-xl border font-semibold cursor-pointer"
                    style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
                  >
                    Xem trước
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={props.onApplyShapes}
                    className="py-2 rounded-xl font-semibold cursor-pointer"
                    style={{ background: "var(--status-ok)", color: "#052e16" }}
                  >
                    Áp dụng
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </aside>
  );
};
