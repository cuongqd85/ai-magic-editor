import type {
  AppConfig,
  Box4,
  DocumentState,
  InpaintEngine,
  PlacementOption,
  ProToolAction,
  ShapeItem,
  TextOperation,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) || "";

export function apiUrl(path: string): string {
  if (path.startsWith("http://") || path.startsWith("https://") || path.startsWith("data:")) {
    return path;
  }
  return `${API_BASE}${path}`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(apiUrl(path), init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail) {
        detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      const txt = await res.text().catch(() => "");
      if (txt) detail = txt.slice(0, 200);
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth(): Promise<{ status: string; version: string }> {
  return requestJson("/health");
}

export async function fetchConfig(): Promise<AppConfig> {
  return requestJson("/api/config");
}

export async function updateConfig(payload: Record<string, unknown>): Promise<{ saved: boolean; message: string; config: AppConfig }> {
  return requestJson("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function clearSavedKeys(): Promise<{ message: string; config: AppConfig }> {
  return requestJson("/api/config/clear-keys", { method: "POST" });
}

export async function discoverGeminiModels(): Promise<{ vision_models: string[]; image_models: string[] }> {
  return requestJson("/api/config/discover-models", { method: "POST" });
}

export async function testGeminiKeys(): Promise<{
  results: Array<{ index: number; masked: string; ok: boolean; detail: string }>;
}> {
  return requestJson("/api/config/test-gemini", { method: "POST" });
}

export async function testBackupKey(provider: string, apiKey?: string, model?: string): Promise<{ ok: boolean; detail: string }> {
  return requestJson("/api/config/test-backup", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ provider, api_key: apiKey || undefined, model: model || undefined }),
  });
}

export async function uploadDocument(file: File, dpi = 200): Promise<DocumentState> {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("dpi", String(dpi));
  return requestJson("/api/document/upload", { method: "POST", body: fd });
}

export async function changePage(docId: string, pageIndex: number, dpi?: number): Promise<DocumentState> {
  return requestJson(`/api/document/${docId}/page`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ page_index: pageIndex, dpi }),
  });
}

export async function undoDocument(docId: string): Promise<DocumentState> {
  return requestJson(`/api/document/${docId}/undo`, { method: "POST" });
}

export async function redoDocument(docId: string): Promise<DocumentState> {
  return requestJson(`/api/document/${docId}/redo`, { method: "POST" });
}

export async function resetDocument(docId: string): Promise<DocumentState> {
  return requestJson(`/api/document/${docId}/reset`, { method: "POST" });
}

export async function planCommand(
  docId: string,
  command: string,
  roiBox: Box4 | null,
): Promise<{
  operations: TextOperation[];
  summary: string;
  provider_note: string;
  needs_visual_ai: boolean;
  is_complex_graphic: boolean;
  visual_prompt: string;
  deskew_angle: number;
  visual_preview_data_url: string | null;
}> {
  return requestJson(`/api/document/${docId}/command/plan`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ command, roi_box: roiBox }),
  });
}

export async function runVisualCommand(
  docId: string,
  instruction: string,
): Promise<{ preview_data_url: string; provider_note: string }> {
  return requestJson(`/api/document/${docId}/command/visual`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ instruction }),
  });
}

export async function pdfFindReplace(
  docId: string,
  query: string,
  replacement: string,
): Promise<{ operations: TextOperation[]; summary: string }> {
  return requestJson(`/api/document/${docId}/command/find-replace`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, replacement }),
  });
}

export async function scanRegions(
  docId: string,
  mode: "pdf" | "ai" | "cv",
  roiBox: Box4 | null,
): Promise<{ regions: TextOperation[]; provider_note: string }> {
  return requestJson(`/api/document/${docId}/command/scan-regions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode, roi_box: roiBox }),
  });
}

export async function uploadCommandAttachment(
  docId: string,
  file: File,
  removeBg: boolean,
): Promise<{ attachment_id: string; width: number; height: number; preview_data_url: string }> {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("remove_bg", String(removeBg));
  return requestJson(`/api/document/${docId}/command/upload-attachment`, { method: "POST", body: fd });
}

export async function planImagePlacement(
  docId: string,
  params: { command: string; attachment_id?: string | null; asset_name?: string | null; roi_box?: Box4 | null },
): Promise<{
  placements: PlacementOption[];
  summary: string;
  auto_remove_bg: boolean;
  recommended_blend: "normal" | "multiply";
  clean_under: boolean;
  cutout_data_url: string;
  provider_note: string;
}> {
  return requestJson(`/api/document/${docId}/command/plan-placement`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
}

export async function previewCommandResult(
  docId: string,
  payload: {
    operations: TextOperation[];
    overlay?: {
      attachment_id?: string | null;
      asset_name?: string | null;
      center_x: number;
      center_y: number;
      target_width: number;
      rotation_deg: number;
      opacity_pct: number;
      blend_mode: string;
      clean_box?: Box4 | null;
    } | null;
    use_visual_pending?: boolean;
  },
): Promise<{ preview_data_url: string }> {
  return requestJson(`/api/document/${docId}/command/preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function applyCommandResult(
  docId: string,
  payload: {
    operations: TextOperation[];
    overlay?: {
      attachment_id?: string | null;
      asset_name?: string | null;
      center_x: number;
      center_y: number;
      target_width: number;
      rotation_deg: number;
      opacity_pct: number;
      blend_mode: string;
      clean_box?: Box4 | null;
    } | null;
    use_visual_pending?: boolean;
  },
): Promise<DocumentState> {
  return requestJson(`/api/document/${docId}/command/apply`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function enrichBox(docId: string, box: Box4): Promise<{ box: Box4; enriched: Record<string, unknown> }> {
  return requestJson(`/api/document/${docId}/text/enrich-box`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ box }),
  });
}

export async function analyzeBox(
  docId: string,
  box: Box4,
): Promise<{ box: Box4; analysis: Record<string, unknown>; provider_note: string }> {
  return requestJson(`/api/document/${docId}/text/analyze-box`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ box }),
  });
}

export async function wipeBox(docId: string, box: Box4, engine = "auto"): Promise<DocumentState> {
  return requestJson(`/api/document/${docId}/text/wipe-box`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ box, engine }),
  });
}

export async function previewBatchText(docId: string, items: Record<string, unknown>[]): Promise<{ preview_data_url: string }> {
  return requestJson(`/api/document/${docId}/text/preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ items }),
  });
}

export async function applyBatchText(docId: string, items: Record<string, unknown>[]): Promise<DocumentState> {
  return requestJson(`/api/document/${docId}/text/apply`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ items }),
  });
}

export async function runInpaint(
  docId: string,
  payload: {
    mask_data_url: string;
    dilate_px: number;
    feather_px: number;
    engine: InpaintEngine;
    custom_prompt: string;
  },
): Promise<{ preview_data_url: string; provider_note: string }> {
  return requestJson(`/api/document/${docId}/inpaint/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function applyInpaint(docId: string): Promise<DocumentState> {
  return requestJson(`/api/document/${docId}/inpaint/apply`, { method: "POST" });
}

export async function listAssets(): Promise<{ assets: string[] }> {
  return requestJson("/api/assets");
}

export async function saveAsset(name: string, imageDataUrl: string): Promise<{ name: string; assets: string[] }> {
  return requestJson("/api/assets", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, image_data_url: imageDataUrl }),
  });
}

export async function deleteAsset(name: string): Promise<{ deleted: string; assets: string[] }> {
  return requestJson(`/api/assets/${encodeURIComponent(name)}`, { method: "DELETE" });
}

export async function removeOverlayBg(payload: {
  image_data_url?: string;
  asset_name?: string;
  mode: string;
  sensitivity: number;
  feather: number;
  auto_trim: boolean;
}): Promise<{ cutout_data_url: string; width: number; height: number }> {
  return requestJson("/api/overlay/remove-bg", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function previewOverlay(
  docId: string,
  payload: {
    image_data_url?: string;
    asset_name?: string;
    center_x: number;
    center_y: number;
    target_width: number;
    rotation_deg: number;
    opacity_pct: number;
    blend_mode: string;
    clean_box?: Box4 | null;
  },
): Promise<{ preview_data_url: string }> {
  return requestJson(`/api/document/${docId}/overlay/preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function applyOverlay(
  docId: string,
  payload: {
    image_data_url?: string;
    asset_name?: string;
    center_x: number;
    center_y: number;
    target_width: number;
    rotation_deg: number;
    opacity_pct: number;
    blend_mode: string;
    clean_box?: Box4 | null;
  },
): Promise<DocumentState> {
  return requestJson(`/api/document/${docId}/overlay/apply`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function sampleEyedropper(
  docId: string,
  x: number,
  y: number,
  radius: number,
): Promise<{ rgb: [number, number, number]; hex: string }> {
  return requestJson(`/api/document/${docId}/tools/eyedropper`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ x, y, radius }),
  });
}

export async function previewShapes(
  docId: string,
  payload: {
    shapes: ShapeItem[];
    mode: Exclude<ProToolAction, "eyedropper">;
    color_hex: string;
    auto_match_bg: boolean;
    stroke_width: number;
    opacity_pct: number;
  },
): Promise<{ preview_data_url: string }> {
  return requestJson(`/api/document/${docId}/tools/shapes/preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function applyShapes(
  docId: string,
  payload: {
    shapes: ShapeItem[];
    mode: Exclude<ProToolAction, "eyedropper">;
    color_hex: string;
    auto_match_bg: boolean;
    stroke_width: number;
    opacity_pct: number;
  },
): Promise<DocumentState> {
  return requestJson(`/api/document/${docId}/tools/shapes/apply`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function uploadCustomFont(file: File): Promise<{ font_name: string; fonts: string[] }> {
  const fd = new FormData();
  fd.append("file", file);
  return requestJson("/api/fonts/upload", { method: "POST", body: fd });
}
