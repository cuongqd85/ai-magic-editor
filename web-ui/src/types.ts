export type StudioMode = "command" | "text" | "inpaint" | "composite" | "tools";

export type ThemeChoice = "auto" | "light" | "dark";

export interface ProviderSummary {
  gemini: {
    configured: boolean;
    key_count: number;
    masked_keys: string[];
    source: string;
    vision_model: string;
    image_model: string;
  };
  github: {
    configured: boolean;
    masked_key: string;
    source: string;
    model: string;
  };
  openrouter: {
    configured: boolean;
    masked_key: string;
    source: string;
    model: string;
  };
  groq: {
    configured: boolean;
    masked_key: string;
    source: string;
    model: string;
  };
  cloudflare: {
    configured: boolean;
    masked_account_id: string;
    masked_token: string;
    source: string;
  };
  replicate: {
    configured: boolean;
    masked_key: string;
    source: string;
    inpaint_model: string;
    rembg_model: string;
  };
}

export interface AppConfig {
  providers: ProviderSummary;
  vision_provider_mode: "auto" | "gemini" | "github" | "openrouter" | "groq" | "custom";
  pdf_dpi: number;
  catalogs: {
    github_models: string[];
    openrouter_models: string[];
    groq_models: string[];
    gemini_vision_defaults: string[];
    gemini_image_defaults: string[];
    fonts: string[];
  };
}

export interface DocumentState {
  doc_id: string;
  doc_name: string;
  doc_type: "pdf" | "image";
  page_count: number;
  current_page: number;
  dpi: number;
  width: number;
  height: number;
  can_undo: boolean;
  can_redo: boolean;
  pages_edited: number[];
  has_pdf_text_layer: boolean;
  pdf_lines_count: number;
  revision: number;
  active_image_url: string;
  original_image_url: string;
}

export type Box4 = [number, number, number, number];

export interface TextOperation {
  id?: number;
  selected?: boolean;
  enabled: boolean;
  action?: "replace" | "erase";
  box: Box4;
  orig_box?: Box4;
  ink_box?: Box4 | null;
  baseline_y?: number | null;
  old_text?: string;
  text: string;
  font_name: string;
  font_size_px: number;
  bold: boolean;
  italic: boolean;
  text_color_hex: string;
  bg_color_hex: string;
  align: "left" | "center" | "right";
  rotation_deg: number;
  orig_rotation_deg?: number;
  offset_x: number;
  offset_y: number;
  bg_mode?: "stroke_inpaint" | "inpaint" | "fill" | "none";
  ink_blend?: "normal" | "multiply";
  realism_blur?: number;
  realism_grain?: number;
  auto_fit?: boolean;
  highlight_bg?: boolean;
  highlight_color_hex?: string;
  highlight_pad_px?: number;
  opacity_pct?: number;
  line_spacing?: number;
  letter_spacing?: number;
  reason?: string;
  source?: string;
}

export interface BatchBoxEntry {
  id: string;
  source: "canvas" | "manual";
  detect_source: string;
  pdf_font_raw?: string;
  enabled: boolean;
  box: Box4;
  text: string;
  font_name: string;
  font_size_px: number;
  bold: boolean;
  italic: boolean;
  text_color_hex: string;
  bg_color_hex: string;
  align: "left" | "center" | "right";
  opacity_pct: number;
  rotation_deg: number;
  offset_x: number;
  offset_y: number;
  line_spacing: number;
  letter_spacing: number;
  auto_fit: boolean;
  highlight_bg: boolean;
  highlight_color_hex: string;
  highlight_pad_px: number;
  bg_mode: "stroke_inpaint" | "inpaint" | "fill" | "none";
  ink_box: Box4 | null;
  baseline_y: number | null;
  use_exact_baseline: boolean;
  ink_blend: "normal" | "multiply";
  realism_blur: number;
  realism_grain: number;
  preserve_text_on_resize?: boolean;
}

export interface PlacementOption {
  label: string;
  reason?: string;
  box: Box4;
  center_x: number;
  center_y: number;
  target_width: number;
  rotation_deg: number;
  opacity_pct: number;
}

export type InpaintDrawMode = "freedraw" | "rect" | "polygon";
export type InpaintEngine = "auto" | "gemini" | "cloudflare" | "replicate" | "opencv";

export type ProToolAction = "eyedropper" | "fill_rect" | "outline_rect" | "line" | "arrow";

export interface ShapeItem {
  type: "rect" | "line";
  box?: Box4;
  x1?: number;
  y1?: number;
  x2?: number;
  y2?: number;
}
