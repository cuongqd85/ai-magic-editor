"""AI MAGIC EDITOR — Pro Studio v3.0 (Auto-Deskew + Gradient Smart Clean + 2-Pass + AI Command)."""

from __future__ import annotations

import base64
import hashlib
import io
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from core.ai_client import (
    AIClientError,
    analyze_text_region_gemini,
    execute_visual_command_gemini,
    inpaint_with_cloudflare,
    inpaint_with_gemini,
    inpaint_with_replicate,
    list_available_gemini_models,
    plan_command_on_image_gemini,
    plan_command_on_pdf_lines_gemini,
    plan_image_placement_ai,
    remove_bg_with_replicate,
    scan_regions_on_image_ai,
    test_backup_vision_key,
    test_gemini_keys,
)
from core.assets_store import delete_asset, list_saved_assets, load_asset, save_asset
from core.canvas_compat import render_canvas
from core.command_engine import (
    build_direct_pdf_line_op,
    build_find_replace_ops_pdf,
    enrich_box_from_image_or_pdf,
    resolve_pdf_command_operations,
)
from core.config_store import (
    GITHUB_MODELS_BASE_URL,
    GITHUB_VISION_MODELS,
    GROQ_BASE_URL,
    GROQ_VISION_MODELS,
    OPENROUTER_BASE_URL,
    OPENROUTER_VISION_MODELS,
    clear_keys,
    is_cloud_environment,
    load_config_with_sources,
    normalize_key_list,
    save_config,
)
from core.document_io import (
    export_edited_pdf_bytes,
    export_image_to_png_bytes,
    export_image_to_single_page_pdf_bytes,
    extract_pdf_text_lines,
    get_pdf_page_count,
    load_image_from_bytes,
    render_pdf_page,
)
from core.fonts import available_fonts, map_ai_family_to_font, register_custom_font
from core.image_ops import (
    analyze_box_typography_cv,
    batch_render_text_items,
    blend_inpainted_region,
    composite_overlay,
    compute_canvas_size,
    create_rect_mask,
    estimate_border_color,
    extract_all_rects,
    extract_latest_point,
    extract_latest_rect,
    extract_latest_rect_transform,
    extract_mask_from_canvas,
    extract_shapes_from_canvas,
    local_inpaint,
    make_split_comparison_image,
    remove_background_smart,
    render_shapes_on_image,
    render_text_items_with_deskew,
    rgb_to_hex,
    sample_color_at_point,
    scan_text_regions_cv,
    trim_transparent_borders,
)
from core.paste_widget import render_clipboard_image_paste

# ---------------------------------------------------------------------------
# Page Config & Wide Pro Studio Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI MAGIC EDITOR — Pro Studio v3.0",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 100% !important;
        padding-top: 0.7rem !important;
        padding-left: 1.15rem !important;
        padding-right: 1.15rem !important;
        padding-bottom: 1.8rem !important;
    }
    .hero-banner {
        background: linear-gradient(135deg, rgba(124,92,255,0.22), rgba(56,189,248,0.14));
        border: 1px solid rgba(124,92,255,0.35);
        border-radius: 12px;
        padding: 10px 16px;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
    }
    .hero-title {
        font-size: 1.32rem;
        font-weight: 800;
        letter-spacing: 0.35px;
        background: linear-gradient(90deg, #C4B5FD, #38BDF8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-sub { color: #94A3B8; font-size: 0.83rem; margin: 2px 0 0 0; }
    .status-pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .pill-ok { background: rgba(34,197,94,0.18); color: #86EFAC; border: 1px solid rgba(34,197,94,0.4); }
    .pill-warn { background: rgba(245,158,11,0.16); color: #FCD34D; border: 1px solid rgba(245,158,11,0.35); }
    .pill-info { background: rgba(56,189,248,0.16); color: #7DD3FC; border: 1px solid rgba(56,189,248,0.35); }
    .focus-banner {
        background: linear-gradient(90deg, rgba(14,165,233,0.22), rgba(124,92,255,0.18));
        border: 1px solid rgba(56,189,248,0.5);
        border-radius: 10px;
        padding: 8px 14px;
        margin-bottom: 8px;
        font-size: 0.88rem;
        color: #E0F2FE;
    }
    .swatch-box {
        display: inline-flex;
        align-items: center;
        gap: 10px;
        background: rgba(22, 27, 38, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 10px;
        padding: 8px 12px;
        margin: 6px 0;
    }
    .swatch-chip {
        width: 34px;
        height: 34px;
        border-radius: 7px;
        border: 2px solid rgba(255,255,255,0.55);
        display: inline-block;
    }
    .section-card {
        background: rgba(22, 27, 38, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session State Helpers
# ---------------------------------------------------------------------------
def _init_state() -> None:
    if "config" not in st.session_state or "key_sources" not in st.session_state:
        loaded_cfg, loaded_src = load_config_with_sources()
        st.session_state.config = loaded_cfg
        st.session_state.key_sources = loaded_src
    default_font = available_fonts()[0]
    defaults: Dict[str, Any] = {
        "doc_id": None,
        "doc_name": "edited_document",
        "doc_type": None,
        "pdf_bytes": None,
        "pdf_page_count": 0,
        "pdf_dpi": int(st.session_state.config.get("pdf_dpi", 200)),
        "pending_dpi": None,
        "current_page": 0,
        "pages_history": {},
        "pages_redo": {},
        "pages_edited": set(),
        "pdf_lines_cache": {},     # (page_idx, dpi) -> List[Dict]
        "canvas_version": 0,
        "active_mode": "🤖 Ra lệnh AI (PDFSimpli)",
        "pending_active_mode": None,
        # Discovered Gemini models
        "discovered_vision_models": [],
        "discovered_image_models": [],
        # Workspace Zoom / Focus Crop / Before-After
        "zoom_pct": 100,
        "focus_box": None,
        "picking_focus": False,
        "show_compare": False,
        "compare_split": 50,
        # Mode 0: PDFSimpli-style Command AI, Region Scan & Smart Image Placement
        "cmd_input_text": "",
        "cmd_plan_summary": "",
        "cmd_plan_ops": [],
        "cmd_deskew_info": None,
        "cmd_plan_rev": 0,
        "cmd_needs_visual": False,
        "cmd_visual_prompt": "",
        "cmd_visual_preview": None,
        "cmd_split_pct": 50,
        "cmd_last_provider_note": "",
        "cmd_draw_roi": False,
        "cmd_roi_box": None,
        "cmd_scanned_regions": [],
        "cmd_scan_rev": 0,
        "cmd_attach_id": None,
        "cmd_attach_orig": None,
        "cmd_attach_cutout": None,
        "cmd_attach_rmbg": True,
        "cmd_placements": [],
        "cmd_placement_idx": 0,
        "cmd_place_summary": "",
        "cmd_place_blend": "multiply",
        "cmd_place_clean": False,
        "cmd_place_cx": 200,
        "cmd_place_cy": 200,
        "cmd_place_w": 200,
        "cmd_place_rot": 0.0,
        "cmd_place_op": 95,
        "cmd_place_rev": 0,
        # Mode 1: Multi-box Batch Text Edit
        "batch_boxes": {},
        "batch_raw_rects": [],
        "batch_initial_drawing": None,
        "batch_canvas_mode": "rect",
        "manual_box_seq": 0,
        "default_txt_font": default_font,
        # Mode 2: Inpaint
        "inpaint_preview": None,
        # Mode 3: Composite & Assets
        "ov_file_id": None,
        "ov_orig": None,
        "ov_processed": None,
        "ov_last_transform": None,
        "ov_last_box": None,
        "ov_cx": 200,
        "ov_cy": 200,
        "ov_width": 200,
        "ov_rot": 0.0,
        "ov_opacity": 100,
        "ov_blend": "Normal (Bình thường)",
        # Mode 4: Eyedropper & Shapes
        "picked_hex": "#FFFFFF",
        "picked_rgb": (255, 255, 255),
        "picked_pt": None,
        "shape_color": "#FFFFFF",
        "shape_width": 3,
        "shape_opacity": 100,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _ensure_page_loaded(page_idx: int) -> Optional[Image.Image]:
    hist = st.session_state.pages_history
    if page_idx in hist and hist[page_idx]:
        return hist[page_idx][-1]
    if st.session_state.doc_type == "pdf" and st.session_state.pdf_bytes is not None:
        img = render_pdf_page(st.session_state.pdf_bytes, page_idx, dpi=st.session_state.pdf_dpi)
        hist[page_idx] = [img]
        st.session_state.pages_redo[page_idx] = []
        return img
    return None


def get_current_pdf_lines() -> List[Dict[str, Any]]:
    """Return cached native PDF text lines for the active page (empty list for images or scanned PDFs)."""
    if st.session_state.doc_type != "pdf" or st.session_state.pdf_bytes is None:
        return []
    key = (st.session_state.current_page, st.session_state.pdf_dpi)
    cache = st.session_state.pdf_lines_cache
    if key not in cache:
        cache[key] = extract_pdf_text_lines(
            st.session_state.pdf_bytes,
            st.session_state.current_page,
            dpi=st.session_state.pdf_dpi,
        )
    return cache[key]


def get_active_image() -> Optional[Image.Image]:
    if st.session_state.doc_type is None:
        return None
    return _ensure_page_loaded(st.session_state.current_page)


def get_original_image() -> Optional[Image.Image]:
    p = st.session_state.current_page
    hist = st.session_state.pages_history.get(p, [])
    return hist[0] if hist else None


def commit_edit(new_img: Image.Image, keep_boxes: bool = False) -> None:
    p = st.session_state.current_page
    hist = st.session_state.pages_history.setdefault(p, [])
    hist.append(new_img.convert("RGB"))
    if len(hist) > 25:
        del hist[0]
    st.session_state.pages_redo[p] = []
    st.session_state.pages_edited.add(p)
    st.session_state.inpaint_preview = None
    st.session_state.cmd_visual_preview = None
    if not keep_boxes:
        st.session_state.canvas_version += 1
        st.session_state.batch_boxes = {}
        st.session_state.batch_raw_rects = []
        st.session_state.batch_initial_drawing = None
        st.session_state.cmd_plan_ops = []
        st.session_state.cmd_deskew_info = None
        st.session_state.cmd_plan_summary = ""
        st.session_state.cmd_placements = []
        st.session_state.cmd_place_summary = ""
        st.session_state.cmd_scanned_regions = []
        st.session_state.cmd_roi_box = None


def undo_edit() -> None:
    p = st.session_state.current_page
    hist = st.session_state.pages_history.get(p, [])
    if len(hist) > 1:
        top = hist.pop()
        st.session_state.pages_redo.setdefault(p, []).append(top)
        st.session_state.canvas_version += 1
        st.session_state.inpaint_preview = None
        st.session_state.cmd_visual_preview = None
        st.session_state.batch_boxes = {}
        st.session_state.batch_initial_drawing = None
        st.session_state.cmd_plan_ops = []
        st.session_state.cmd_deskew_info = None


def redo_edit() -> None:
    p = st.session_state.current_page
    redo = st.session_state.pages_redo.get(p, [])
    if redo:
        nxt = redo.pop()
        st.session_state.pages_history.setdefault(p, []).append(nxt)
        st.session_state.pages_edited.add(p)
        st.session_state.canvas_version += 1
        st.session_state.inpaint_preview = None
        st.session_state.cmd_visual_preview = None
        st.session_state.batch_boxes = {}
        st.session_state.batch_initial_drawing = None
        st.session_state.cmd_plan_ops = []
        st.session_state.cmd_deskew_info = None


def reset_page() -> None:
    p = st.session_state.current_page
    hist = st.session_state.pages_history.get(p, [])
    if len(hist) > 1:
        st.session_state.pages_history[p] = [hist[0]]
        st.session_state.pages_redo[p] = []
        st.session_state.pages_edited.discard(p)
        st.session_state.canvas_version += 1
        st.session_state.inpaint_preview = None
        st.session_state.cmd_visual_preview = None
        st.session_state.batch_boxes = {}
        st.session_state.batch_initial_drawing = None
        st.session_state.cmd_plan_ops = []
        st.session_state.cmd_deskew_info = None


def set_focus_box(box: Optional[Tuple[int, int, int, int]]) -> None:
    st.session_state.focus_box = box
    st.session_state.picking_focus = False
    st.session_state.canvas_version += 1
    st.session_state.batch_boxes = {}
    st.session_state.batch_raw_rects = []
    st.session_state.batch_initial_drawing = None


def _make_checkerboard_preview(rgba_img: Image.Image, max_side: int = 320) -> Image.Image:
    im = rgba_img.convert("RGBA").copy()
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    w, h = im.size
    tile = 12
    yy, xx = np.indices((h, w))
    grid = ((xx // tile) + (yy // tile)) % 2
    bg = np.where(grid[:, :, None] == 0, 52, 74).astype(np.uint8)
    bg_img = Image.fromarray(np.repeat(bg, 3, axis=2), mode="RGB").convert("RGBA")
    bg_img.alpha_composite(im)
    return bg_img.convert("RGB")


def _crop_union_with_context(
    img: Image.Image,
    boxes: List[Tuple[int, int, int, int]],
    pad: int = 48,
) -> Image.Image:
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    return img.crop(
        (
            max(0, x1 - pad),
            max(0, y1 - pad),
            min(img.width, x2 + pad),
            min(img.height, y2 + pad),
        )
    )


def _draw_annotated_boxes(img: Image.Image, ops: List[Dict[str, Any]], max_width: int = 1100) -> Image.Image:
    """Draw numbered highlight overlays over planned AI Command edit boxes."""
    out = img.convert("RGBA").copy()
    overlay = Image.new("RGBA", out.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for idx, op in enumerate(ops, start=1):
        if not op.get("enabled", True):
            continue
        x1, y1, x2, y2 = op["box"]
        is_erase = op.get("action") == "erase" or not str(op.get("text", "")).strip()
        color = (239, 68, 68) if is_erase else (124, 92, 255)
        d.rectangle([x1, y1, x2, y2], fill=(*color, 42), outline=(*color, 235), width=3)
        tag = f"#{idx}"
        tx = max(2, x1)
        ty = max(2, y1 - 24)
        d.rectangle([tx, ty, tx + 32, ty + 20], fill=(*color, 235))
        d.text((tx + 5, ty + 3), tag, fill=(255, 255, 255, 255))
    out.alpha_composite(overlay)
    res = out.convert("RGB")
    if res.width > max_width:
        sc = max_width / res.width
        res = res.resize((max_width, max(1, int(round(res.height * sc)))), Image.Resampling.LANCZOS)
    return res


BG_MODE_OPTIONS = [
    "Xóa đúng nét chữ (Stroke Inpaint — giữ vân giấy & kẻ bảng)",
    "OpenCV Inpaint cả khung",
    "Tô màu nền (Fill)",
    "Không xóa nền (dùng kèm Viền nền giữ kẻ bảng)",
]


def _safe_hex(val: Any, default: str = "#111111") -> str:
    s = str(val or "").strip()
    if len(s) == 6 and all(c in "0123456789abcdefABCDEF" for c in s):
        return "#" + s.upper()
    if len(s) == 7 and s.startswith("#") and all(c in "0123456789abcdefABCDEF" for c in s[1:]):
        return s.upper()
    return default


def _bg_mode_label_to_key(label: str) -> str:
    if "Stroke" in label or "nét chữ" in label:
        return "stroke_inpaint"
    if "Inpaint" in label:
        return "inpaint"
    if "Fill" in label:
        return "fill"
    return "none"


def _new_batch_box_entry(
    img: Image.Image,
    box: Tuple[int, int, int, int],
    source: str = "canvas",
) -> Dict[str, Any]:
    """Create a new Batch Text entry automatically enriched with EXACT PDF native metadata
    (if selectable PDF) or CV pixel color/size/baseline measurement (if image/scan)!
    """
    pdf_lines = get_current_pdf_lines() if st.session_state.doc_type == "pdf" else None
    enriched = enrich_box_from_image_or_pdf(
        active_img=img,
        box=box,
        default_font=st.session_state.default_txt_font,
        pdf_bytes=st.session_state.pdf_bytes if st.session_state.doc_type == "pdf" else None,
        page_index=st.session_state.current_page,
        pdf_dpi=st.session_state.pdf_dpi,
        cached_pdf_lines=pdf_lines,
    )
    est_noise = float(enriched.get("est_noise", 0.0))
    est_blur = float(enriched.get("est_blur", 0.0))
    is_scan = enriched.get("source") != "pdf_native" and est_noise >= 1.8

    return {
        "box": box,
        "source": source,
        "detect_source": enriched.get("source", "cv_pixel"),
        "pdf_font_raw": enriched.get("pdf_font_raw", ""),
        "enabled": True,
        "_rev": 0,  # Bumped whenever AI/PDF/Eyedropper mutates fields -> prevents Streamlit stale widget overwrite!
        "text": enriched.get("text", ""),
        "font_name": enriched.get("font_name", st.session_state.default_txt_font),
        "font_size_px": int(enriched.get("font_size_px", 20)),
        "bold": bool(enriched.get("bold", False)),
        "italic": bool(enriched.get("italic", False)),
        "text_color_hex": enriched.get("text_color_hex", "#111111"),
        "bg_color_hex": enriched.get("bg_color_hex", "#FFFFFF"),
        "align": enriched.get("align", "left"),
        "opacity_pct": 100,
        "rotation_deg": float(enriched.get("rotation_deg", 0.0)),
        "offset_x": 0,
        "offset_y": 0,
        "line_spacing": 4,
        "letter_spacing": 0.0,
        "auto_fit": False,  # Disabled by default so exact calibrated font size is never secretly shrunk!
        "highlight_bg": False,
        "highlight_color_hex": enriched.get("bg_color_hex", "#FFFFFF"),
        "highlight_pad_px": 3,
        "bg_mode_label": BG_MODE_OPTIONS[0],
        # Precision baseline & scan realism
        "ink_box": enriched.get("ink_box"),
        "baseline_y": enriched.get("baseline_y"),
        "use_exact_baseline": True,
        "ink_blend": "multiply" if is_scan else "normal",
        "realism_blur": est_blur if is_scan else 0.0,
        "realism_grain": est_noise if is_scan else 0.0,
    }


def _apply_ai_analysis_to_entry(entry: Dict[str, Any], info: Dict[str, Any]) -> None:
    """Apply Gemini+CV analysis into `entry` and bump `_rev` so Streamlit widgets refresh cleanly."""
    entry["text"] = info["text"]
    entry["font_name"] = info.get("font_name") or map_ai_family_to_font(info.get("font_family", ""))
    entry["font_size_px"] = int(info["font_size_px"])
    entry["bold"] = bool(info["bold"])
    entry["italic"] = bool(info["italic"])
    entry["text_color_hex"] = info["text_color_hex"]
    entry["bg_color_hex"] = info["bg_color_hex"]
    entry["highlight_color_hex"] = info["bg_color_hex"]
    entry["align"] = info["alignment"]
    entry["rotation_deg"] = float(info.get("rotation_deg", 0.0))
    entry["ink_box"] = info.get("ink_box")
    entry["baseline_y"] = info.get("baseline_y")
    entry["detect_source"] = info.get("source", "gemini+cv")
    est_noise = float(info.get("est_noise", 0.0))
    est_blur = float(info.get("est_blur", 0.0))
    if est_noise >= 1.8:
        entry["ink_blend"] = "multiply"
        entry["realism_blur"] = est_blur
        entry["realism_grain"] = est_noise
    entry["_rev"] = int(entry.get("_rev", 0)) + 1


def _load_uploaded_document(raw_bytes: bytes, filename: str, dpi: int) -> None:
    file_hash = hashlib.md5(raw_bytes).hexdigest()[:12]
    doc_key = f"{filename}_{file_hash}_{dpi}"
    st.session_state.doc_id = doc_key
    st.session_state.doc_name = filename.rsplit(".", 1)[0]
    st.session_state.pdf_dpi = dpi
    st.session_state.pending_dpi = None
    st.session_state.pages_history = {}
    st.session_state.pages_redo = {}
    st.session_state.pages_edited = set()
    st.session_state.pdf_lines_cache = {}
    st.session_state.current_page = 0
    st.session_state.canvas_version += 1
    st.session_state.inpaint_preview = None
    st.session_state.cmd_plan_ops = []
    st.session_state.cmd_deskew_info = None
    st.session_state.cmd_plan_summary = ""
    st.session_state.cmd_visual_preview = None
    st.session_state.batch_boxes = {}
    st.session_state.batch_raw_rects = []
    st.session_state.batch_initial_drawing = None
    st.session_state.focus_box = None
    st.session_state.picking_focus = False
    st.session_state.show_compare = False
    st.session_state.ov_last_box = None
    st.session_state.ov_last_transform = None

    if filename.lower().endswith(".pdf"):
        st.session_state.doc_type = "pdf"
        st.session_state.pdf_bytes = raw_bytes
        st.session_state.pdf_page_count = get_pdf_page_count(raw_bytes)
        _ensure_page_loaded(0)
    else:
        st.session_state.doc_type = "image"
        st.session_state.pdf_bytes = None
        st.session_state.pdf_page_count = 1
        img_loaded = load_image_from_bytes(raw_bytes)
        st.session_state.pages_history[0] = [img_loaded]
        st.session_state.pages_redo[0] = []


_init_state()


def _get_configured_app_password() -> str:
    """Read optional `APP_PASSWORD` from st.secrets or env var (for online Cloud protection)."""
    import os

    try:
        if "APP_PASSWORD" in st.secrets:
            val = str(st.secrets["APP_PASSWORD"]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.environ.get("APP_PASSWORD", "").strip()


_req_pw = _get_configured_app_password()
if _req_pw and not st.session_state.get("_app_authenticated", False):
    st.markdown(
        """
        <div class="section-card" style="max-width:440px; margin: 48px auto; padding: 24px; text-align:center;">
            <h3>🔒 AI MAGIC EDITOR — Đăng nhập</h3>
            <p style="color:#94A3B8; font-size:0.88rem;">Ứng dụng trực tuyến được bảo vệ bằng mật khẩu riêng.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, pw_mid, _ = st.columns([1, 1.2, 1])
    with pw_mid:
        typed_pw = st.text_input("Nhập mật khẩu truy cập", type="password", key="_login_pw_input")
        if st.button("🔓 Mở khóa ứng dụng", type="primary", width="stretch"):
            import hmac

            if hmac.compare_digest(typed_pw.strip(), _req_pw):
                st.session_state._app_authenticated = True
                st.rerun()
            else:
                st.error("Mật khẩu không đúng. Vui lòng thử lại.")
    st.stop()

cfg = st.session_state.config
key_sources = st.session_state.key_sources
on_cloud = is_cloud_environment()

# ---------------------------------------------------------------------------
# Sidebar — API Keys, Model Discovery, Upload, Page Picker, History & Export
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ✨ AI MAGIC EDITOR")
    env_label = "☁️ Cloud (Streamlit)" if on_cloud else "💻 Local (Windows)"
    st.caption(f"Pro Studio v3.0 • {env_label}")

    active_gemini_keys = normalize_key_list(cfg.get("gemini_api_keys") or cfg.get("gemini_api_key"))
    with st.expander("🔑 Token AI / API Key", expanded=not bool(active_gemini_keys or cfg.get("replicate_api_key"))):
        gem_src = key_sources.get("gemini_api_keys", key_sources.get("gemini_api_key", "none"))
        rep_src = key_sources.get("replicate_api_key", "none")

        if gem_src == "secrets":
            st.caption(
                f"☁️ **Gemini API Keys ({len(active_gemini_keys)} Key):** Đang lấy từ `st.secrets`."
            )
        elif gem_src == "local":
            st.caption(f"💻 **Gemini API Keys ({len(active_gemini_keys)} Key):** Đã tải từ `config.local.json`.")

        cur_k1 = "" if gem_src == "secrets" else (active_gemini_keys[0] if len(active_gemini_keys) >= 1 else "")
        cur_k2 = "" if gem_src == "secrets" else (active_gemini_keys[1] if len(active_gemini_keys) >= 2 else "")

        gemini_key_1 = st.text_input(
            "Gemini API Key 1 (Chính)",
            value=cur_k1,
            type="password",
            placeholder="Đang dùng từ Secrets" if gem_src == "secrets" else "AQ.... hoặc AIzaSy...",
        )
        gemini_key_2 = st.text_input(
            "Gemini API Key 2 (Dự phòng)",
            value=cur_k2,
            type="password",
            placeholder="Tự chuyển khi Key 1 bị 429",
        )
        replicate_key_in = st.text_input(
            "Replicate API Key (tùy chọn)",
            value="" if rep_src == "secrets" else cfg.get("replicate_api_key", ""),
            type="password",
            placeholder="r8_...",
        )

        st.markdown("**Cấu hình Model AI**")
        if st.button("🔄 Tải danh sách Model khả dụng từ API", width="stretch"):
            keys_q = normalize_key_list([gemini_key_1, gemini_key_2]) or active_gemini_keys
            if not keys_q:
                st.warning("Hãy nhập Gemini API Key trước.")
            else:
                with st.spinner("Đang truy vấn Google GenAI API..."):
                    try:
                        v_mods, i_mods = list_available_gemini_models(keys_q)
                        st.session_state.discovered_vision_models = v_mods
                        st.session_state.discovered_image_models = i_mods
                        st.success(f"Tìm thấy {len(v_mods)} model Vision & {len(i_mods)} model Image!")
                    except AIClientError as err:
                        st.error(str(err))

        base_vision_models = [
            "auto",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3.6-flash",
            "gemini-3.5-flash",
            "gemini-3.7-flash",
            "gemini-3.8-flash",
        ]
        gemini_vision_models = list(dict.fromkeys(["auto"] + st.session_state.discovered_vision_models + base_vision_models))
        cur_gv = cfg.get("gemini_vision_model", "auto")
        if cur_gv not in gemini_vision_models:
            gemini_vision_models.insert(1, cur_gv)
        gv_model = st.selectbox(
            "Gemini Nhận diện & Ra lệnh",
            gemini_vision_models,
            index=gemini_vision_models.index(cur_gv),
            format_func=lambda m: "⚡ auto (Tự động chọn model mới nhất hỗ trợ)" if m == "auto" else m,
            help="Chế độ 'auto' tự động quét danh sách model mới nhất từ API, bỏ qua model cũ 2.5 và tự ghi nhớ model đang chạy ổn định nhất.",
        )
        gv_custom = st.text_input("Hoặc nhập tên Model Vision tùy chỉnh", value="", placeholder="Để trống nếu dùng mục trên")
        eff_gv_model = gv_custom.strip() or gv_model

        base_img_models = [
            "auto",
            "gemini-3.1-flash-lite-image",
            "gemini-3.1-flash-image",
            "gemini-3-pro-image",
            "gemini-nano-banana-3",
        ]
        gemini_img_models = list(dict.fromkeys(["auto"] + st.session_state.discovered_image_models + base_img_models))
        cur_gi = cfg.get("gemini_image_model", "auto")
        if cur_gi not in gemini_img_models:
            gemini_img_models.insert(1, cur_gi)
        gi_model = st.selectbox(
            "Gemini Xóa vật thể (Image)",
            gemini_img_models,
            index=gemini_img_models.index(cur_gi),
            format_func=lambda m: "⚡ auto (Tự động chọn model ảnh mới nhất hỗ trợ)" if m == "auto" else m,
        )
        gi_custom = st.text_input("Hoặc nhập tên Model Image tùy chỉnh", value="", placeholder="Để trống nếu dùng mục trên")
        eff_gi_model = gi_custom.strip() or gi_model

        rep_inpaint_model = st.text_input(
            "Replicate Inpainting Model",
            value=cfg.get("replicate_inpaint_model", "allenhooo/lama"),
        )
        rep_rembg_model = st.text_input(
            "Replicate Tách nền Model",
            value=cfg.get("replicate_rembg_model", "lucataco/remove-bg"),
        )

        col_save, col_clear = st.columns(2)
        save_label = "💾 Áp dụng Key" if on_cloud else "💾 Lưu cấu hình"
        if col_save.button(save_label, width="stretch", type="primary"):
            typed_keys = normalize_key_list([gemini_key_1, gemini_key_2])
            if typed_keys:
                eff_keys = typed_keys
            elif gem_src == "secrets":
                eff_keys = active_gemini_keys
            else:
                eff_keys = []
            eff_replicate = replicate_key_in.strip() or (cfg.get("replicate_api_key", "") if rep_src == "secrets" else "")
            new_cfg = dict(cfg)
            new_cfg.update(
                {
                    "gemini_api_keys": eff_keys,
                    "gemini_api_key": eff_keys[0] if eff_keys else "",
                    "replicate_api_key": eff_replicate,
                    "gemini_vision_model": eff_gv_model,
                    "gemini_image_model": eff_gi_model,
                    "replicate_inpaint_model": rep_inpaint_model.strip() or "allenhooo/lama",
                    "replicate_rembg_model": rep_rembg_model.strip() or "lucataco/remove-bg",
                    "pdf_dpi": st.session_state.pdf_dpi,
                }
            )
            st.session_state.config = new_cfg
            cfg = new_cfg
            active_gemini_keys = eff_keys
            if typed_keys:
                src_val = "session" if on_cloud else "local"
                st.session_state.key_sources["gemini_api_keys"] = src_val
                st.session_state.key_sources["gemini_api_key"] = src_val
            if replicate_key_in.strip():
                st.session_state.key_sources["replicate_api_key"] = "session" if on_cloud else "local"
            if on_cloud:
                st.success(f"Đã áp dụng {len(eff_keys)} Key cho phiên hiện tại.")
            else:
                _, msg = save_config(new_cfg)
                st.success(msg)

        if col_clear.button("🗑️ Xóa Key", width="stretch"):
            clear_keys()
            reloaded_cfg, reloaded_src = load_config_with_sources()
            st.session_state.config = reloaded_cfg
            st.session_state.key_sources = reloaded_src
            cfg = reloaded_cfg
            st.info("Đã xóa các API Key lưu cục bộ.")
            st.rerun()

        if st.button("🧪 Kiểm tra kết nối Gemini Key", width="stretch"):
            keys_to_test = normalize_key_list([gemini_key_1, gemini_key_2]) or active_gemini_keys
            if not keys_to_test:
                st.warning("Chưa có Gemini Key nào để kiểm tra.")
            else:
                with st.spinner(f"Đang kiểm tra {len(keys_to_test)} Gemini Key với `{eff_gv_model}`..."):
                    for res in test_gemini_keys(keys_to_test, model=eff_gv_model):
                        if res["ok"]:
                            st.success(f"Key {res['index']} (`{res['masked']}`): {res['detail']}")
                        else:
                            st.error(f"Key {res['index']} (`{res['masked']}`): {res['detail']}")

    # --- 1b. Dedicated Free Backup Vision Providers: GitHub Models + OpenRouter + Groq + Cloudflare ---
    gh_src = key_sources.get("github_models_key", "none")
    or_src = key_sources.get("openrouter_api_key", "none")
    gq_src = key_sources.get("groq_api_key", "none")
    cf_src = key_sources.get("cloudflare_api_token", "none")

    with st.expander("🛡️ AI Miễn phí: GitHub Models & OpenRouter (+ Groq / Cloudflare)", expanded=False):
        st.caption(
            "Có thể nhập **cả GitHub Models lẫn OpenRouter cùng lúc** để app **tự động dự phòng dây chuyền** "
            "(Gemini → GitHub → OpenRouter) hoặc chọn trực tiếp ngay trên thanh công cụ!"
        )

        # 1) GitHub Models
        st.markdown("**🐙 1. GitHub Models (GPT-4o / GPT-4.1 Miễn phí)**")
        if gh_src == "secrets":
            st.caption("☁️ Đang lấy `GITHUB_MODELS_KEY` từ `st.secrets`.")
        gh_key_in = st.text_input(
            "GitHub Models Key (Fine-grained PAT chỉ cấp quyền Models: Read)",
            value="" if gh_src == "secrets" else cfg.get("github_models_key", ""),
            type="password",
            placeholder="Đang dùng từ Secrets" if gh_src == "secrets" else "github_pat_...",
            help="Tạo miễn phí tại github.com/settings/personal-access-tokens/new → bật duy nhất quyền Models: Read-only.",
        )
        gh_models_list = list(GITHUB_VISION_MODELS)
        cur_gh_m = cfg.get("github_models_model", gh_models_list[0])
        if cur_gh_m not in gh_models_list:
            gh_models_list.insert(0, cur_gh_m)
        gh_model_in = st.selectbox("Model GitHub", gh_models_list, index=gh_models_list.index(cur_gh_m))

        # 2) OpenRouter
        st.markdown("**🌐 2. OpenRouter (Qwen-VL / Mistral / Gemma `:free`)**")
        if or_src == "secrets":
            st.caption("☁️ Đang lấy `OPENROUTER_API_KEY` từ `st.secrets`.")
        or_key_in = st.text_input(
            "OpenRouter API Key (Miễn phí không cần thẻ)",
            value="" if or_src == "secrets" else cfg.get("openrouter_api_key", ""),
            type="password",
            placeholder="Đang dùng từ Secrets" if or_src == "secrets" else "sk-or-v1-...",
            help="Lấy miễn phí 1 click tại openrouter.ai/keys.",
        )
        or_models_list = list(OPENROUTER_VISION_MODELS)
        cur_or_m = cfg.get("openrouter_model", or_models_list[0])
        if cur_or_m not in or_models_list:
            or_models_list.insert(0, cur_or_m)
        or_model_in = st.selectbox("Model OpenRouter", or_models_list, index=or_models_list.index(cur_or_m))

        # 3) Groq (Optional)
        st.markdown("**🚀 3. Groq Vision (Tùy chọn — siêu nhanh Free)**")
        gq_key_in = st.text_input(
            "Groq API Key",
            value="" if gq_src == "secrets" else cfg.get("groq_api_key", ""),
            type="password",
            placeholder="Đang dùng từ Secrets" if gq_src == "secrets" else "gsk_...",
        )
        gq_models_list = list(GROQ_VISION_MODELS)
        cur_gq_m = cfg.get("groq_model", gq_models_list[0])
        if cur_gq_m not in gq_models_list:
            gq_models_list.insert(0, cur_gq_m)
        gq_model_in = st.selectbox("Model Groq", gq_models_list, index=gq_models_list.index(cur_gq_m))

        # 4) Cloudflare Workers AI (Free Inpainting)
        st.markdown("**☁️ 4. Cloudflare Workers AI (Xóa vật thể Free 10k/ngày)**")
        cf_acc_in = st.text_input(
            "Cloudflare Account ID",
            value=cfg.get("cloudflare_account_id", ""),
            placeholder="32 ký tự hex trên dashboard Cloudflare",
        )
        cf_tok_in = st.text_input(
            "Cloudflare API Token",
            value="" if cf_src == "secrets" else cfg.get("cloudflare_api_token", ""),
            type="password",
            placeholder="Đang dùng từ Secrets" if cf_src == "secrets" else "Token Workers AI...",
        )

        if st.button("💾 Lưu tất cả Key dự phòng", width="stretch", type="primary"):
            eff_gh = gh_key_in.strip() or (cfg.get("github_models_key", "") if gh_src == "secrets" else "")
            eff_or = or_key_in.strip() or (cfg.get("openrouter_api_key", "") if or_src == "secrets" else "")
            eff_gq = gq_key_in.strip() or (cfg.get("groq_api_key", "") if gq_src == "secrets" else "")
            eff_cf = cf_tok_in.strip() or (cfg.get("cloudflare_api_token", "") if cf_src == "secrets" else "")
            upd_cfg = dict(cfg)
            upd_cfg.update(
                {
                    "github_models_key": eff_gh,
                    "github_models_model": gh_model_in,
                    "openrouter_api_key": eff_or,
                    "openrouter_model": or_model_in,
                    "groq_api_key": eff_gq,
                    "groq_model": gq_model_in,
                    "cloudflare_account_id": cf_acc_in.strip(),
                    "cloudflare_api_token": eff_cf,
                }
            )
            st.session_state.config = upd_cfg
            cfg = upd_cfg
            src_tag = "session" if on_cloud else "local"
            if gh_key_in.strip():
                st.session_state.key_sources["github_models_key"] = src_tag
            if or_key_in.strip():
                st.session_state.key_sources["openrouter_api_key"] = src_tag
            if gq_key_in.strip():
                st.session_state.key_sources["groq_api_key"] = src_tag
            if cf_tok_in.strip():
                st.session_state.key_sources["cloudflare_api_token"] = src_tag
            if on_cloud:
                st.success("Đã áp dụng các Key dự phòng cho phiên hiện tại!")
            else:
                _, m_bk = save_config(upd_cfg)
                st.success(m_bk)

        tc1, tc2 = st.columns(2)
        if tc1.button("🧪 Test GitHub", width="stretch"):
            tk = gh_key_in.strip() or cfg.get("github_models_key", "")
            with st.spinner(f"Đang kiểm tra GitHub `{gh_model_in}`..."):
                ok_t, det_t = test_backup_vision_key(tk, GITHUB_MODELS_BASE_URL, gh_model_in)
                (st.success if ok_t else st.error)(det_t)
        if tc2.button("🧪 Test OpenRouter", width="stretch"):
            tk = or_key_in.strip() or cfg.get("openrouter_api_key", "")
            with st.spinner(f"Đang kiểm tra OpenRouter `{or_model_in}`..."):
                ok_t, det_t = test_backup_vision_key(tk, OPENROUTER_BASE_URL, or_model_in)
                (st.success if ok_t else st.error)(det_t)

    st.divider()

    # --- 2. Upload Image or PDF ---
    st.markdown("### 📂 Tải file Ảnh / PDF")
    uploaded = st.file_uploader(
        "Chọn PNG, JPG, WEBP hoặc PDF",
        type=["png", "jpg", "jpeg", "webp", "pdf"],
        label_visibility="collapsed",
    )

    dpi_choice = st.select_slider(
        "Độ phân giải đọc PDF (DPI)",
        options=[120, 150, 200, 250, 300],
        value=st.session_state.pdf_dpi,
        help="200–300 DPI cho chữ sắc nét như bản in.",
    )

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        file_hash = hashlib.md5(raw_bytes).hexdigest()[:12]
        base_doc_prefix = f"{uploaded.name}_{file_hash}_"
        cur_doc_id = st.session_state.doc_id or ""

        if not cur_doc_id.startswith(base_doc_prefix):
            _load_uploaded_document(raw_bytes, uploaded.name, dpi_choice)
        elif dpi_choice != st.session_state.pdf_dpi:
            if st.session_state.pages_edited:
                st.warning(
                    f"⚠️ Đổi sang **{dpi_choice} DPI** sẽ tải lại PDF gốc và xóa lịch sử đang sửa."
                )
                if st.button(f"🔄 Xác nhận tải lại ở {dpi_choice} DPI", width="stretch"):
                    _load_uploaded_document(raw_bytes, uploaded.name, dpi_choice)
                    st.rerun()
            else:
                _load_uploaded_document(raw_bytes, uploaded.name, dpi_choice)
                st.rerun()

    if st.session_state.doc_type == "pdf" and st.session_state.pdf_page_count > 1:
        page_num = st.number_input(
            f"Chọn trang PDF (1 – {st.session_state.pdf_page_count})",
            min_value=1,
            max_value=st.session_state.pdf_page_count,
            value=st.session_state.current_page + 1,
            step=1,
        )
        if page_num - 1 != st.session_state.current_page:
            st.session_state.current_page = page_num - 1
            st.session_state.canvas_version += 1
            st.session_state.inpaint_preview = None
            st.session_state.cmd_plan_ops = []
            st.session_state.cmd_deskew_info = None
            st.session_state.cmd_visual_preview = None
            st.session_state.batch_boxes = {}
            st.session_state.batch_raw_rects = []
            st.session_state.batch_initial_drawing = None
            st.session_state.focus_box = None
            _ensure_page_loaded(st.session_state.current_page)
            st.rerun()
        if st.session_state.pages_edited:
            edited_str = ", ".join(str(p + 1) for p in sorted(st.session_state.pages_edited))
            st.caption(f"📝 Trang đã chỉnh sửa: {edited_str}")

    # --- Custom Font Uploader ---
    with st.expander("🔤 Tải lên Font chữ riêng (.ttf / .otf)", expanded=False):
        st.caption("Nếu tài liệu dùng font đặc thù (VD: VNI-Times, UTM, SVN...), tải file `.ttf` lên để khớp 100%.")
        f_up = st.file_uploader("Chọn file .ttf / .otf", type=["ttf", "otf", "ttc"], key="custom_font_uploader")
        if f_up is not None:
            if st.button("➕ Cài đặt Font này", width="stretch"):
                try:
                    disp_name = register_custom_font(f_up.name, f_up.getvalue())
                    st.session_state.default_txt_font = disp_name
                    st.success(f"Đã thêm font `{disp_name}`!")
                    st.rerun()
                except ValueError as err:
                    st.error(str(err))

    # --- 3. History & Export ---
    active_img_sb = get_active_image()
    if active_img_sb is not None:
        st.divider()
        st.markdown("### ⏱️ Lịch sử chỉnh sửa")
        p_idx = st.session_state.current_page
        can_undo = len(st.session_state.pages_history.get(p_idx, [])) > 1
        can_redo = len(st.session_state.pages_redo.get(p_idx, [])) > 0

        c_u, c_r, c_rst = st.columns(3)
        if c_u.button("↩️ Hoàn tác", disabled=not can_undo, width="stretch"):
            undo_edit()
            st.rerun()
        if c_r.button("↪️ Làm lại", disabled=not can_redo, width="stretch"):
            redo_edit()
            st.rerun()
        if c_rst.button("🔄 Gốc", disabled=not can_undo, width="stretch"):
            reset_page()
            st.rerun()

        st.divider()
        st.markdown("### 💾 Xuất file thành phẩm")
        export_sig = (
            st.session_state.doc_id,
            p_idx,
            id(active_img_sb),
            tuple(
                sorted(
                    (k, id(st.session_state.pages_history[k][-1]))
                    for k in st.session_state.pages_edited
                    if k in st.session_state.pages_history and st.session_state.pages_history[k]
                )
            ),
        )
        if st.session_state.get("_export_cache_sig") != export_sig:
            st.session_state._export_png_bytes = export_image_to_png_bytes(active_img_sb)
            if st.session_state.doc_type == "pdf" and st.session_state.pdf_bytes is not None:
                edited_map = {
                    idx: st.session_state.pages_history[idx][-1]
                    for idx in st.session_state.pages_edited
                    if idx in st.session_state.pages_history and st.session_state.pages_history[idx]
                }
                st.session_state._export_pdf_bytes = export_edited_pdf_bytes(st.session_state.pdf_bytes, edited_map)
            else:
                st.session_state._export_pdf_bytes = export_image_to_single_page_pdf_bytes(active_img_sb)
            st.session_state._export_cache_sig = export_sig

        png_bytes = st.session_state._export_png_bytes
        pdf_out = st.session_state._export_pdf_bytes
        page_suffix = f"_trang{p_idx + 1}" if st.session_state.doc_type == "pdf" else ""
        st.download_button(
            "⬇️ Tải Ảnh PNG chất lượng cao",
            data=png_bytes,
            file_name=f"{st.session_state.doc_name}{page_suffix}_edited.png",
            mime="image/png",
            width="stretch",
            type="primary",
        )
        pdf_label = (
            "⬇️ Tải PDF hoàn chỉnh (đủ trang)"
            if (st.session_state.doc_type == "pdf" and st.session_state.pdf_bytes is not None)
            else "⬇️ Tải file PDF"
        )
        st.download_button(
            pdf_label,
            data=pdf_out,
            file_name=f"{st.session_state.doc_name}_edited.pdf",
            mime="application/pdf",
            width="stretch",
        )


# ---------------------------------------------------------------------------
# Header Banner
# ---------------------------------------------------------------------------
gemini_keys_active = normalize_key_list(cfg.get("gemini_api_keys") or cfg.get("gemini_api_key"))
gemini_ok = bool(gemini_keys_active)
github_ok = bool(str(cfg.get("github_models_key", "")).strip())
openrouter_ok = bool(str(cfg.get("openrouter_api_key", "")).strip())
groq_ok = bool(str(cfg.get("groq_api_key", "")).strip())
cloudflare_ok = bool(str(cfg.get("cloudflare_account_id", "")).strip() and str(cfg.get("cloudflare_api_token", "")).strip())
replicate_ok = bool(cfg.get("replicate_api_key"))

gemini_badge_text = (
    f"✅ Gemini ({len(gemini_keys_active)} Keys)"
    if len(gemini_keys_active) > 1
    else ("✅ Gemini" if gemini_ok else "⚠️ Chưa có Gemini Key")
)
extra_pills = []
if github_ok:
    extra_pills.append('<span class="status-pill pill-ok">🐙 GitHub Models (Free)</span>')
if openrouter_ok:
    extra_pills.append('<span class="status-pill pill-ok">🌐 OpenRouter (Free)</span>')
if groq_ok:
    extra_pills.append('<span class="status-pill pill-ok">🚀 Groq (Free)</span>')
if cloudflare_ok:
    extra_pills.append('<span class="status-pill pill-ok">☁️ Cloudflare Inpaint</span>')
elif replicate_ok:
    extra_pills.append('<span class="status-pill pill-ok">✅ Replicate API</span>')

badges_html = (
    f'<span class="status-pill {"pill-ok" if gemini_ok else "pill-warn"}">{gemini_badge_text}</span>'
    + "".join(extra_pills)
)

st.markdown(
    f"""
    <div class="hero-banner">
        <div>
            <p class="hero-title">✨ AI MAGIC EDITOR — PRO STUDIO v3.0</p>
            <p class="hero-sub">Global Auto-Deskew + Ghép ngược ROI • Xóa nền Gradient mịn • Render 2-Pass • Tối ưu AI Định vị &amp; Chỉnh khung Canvas</p>
        </div>
        <div>{badges_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

active_img = get_active_image()
orig_img = get_original_image()

if active_img is None:
    st.markdown(
        """
        <div class="section-card" style="padding: 26px; text-align: center;">
            <h3>🚀 Bắt đầu chỉnh sửa tài liệu &amp; biểu mẫu chuẩn từng milimet</h3>
            <p style="color:#94A3B8; max-width: 760px; margin: 0 auto 12px auto;">
                Tải lên file <b>Ảnh (PNG, JPG, WEBP)</b> hoặc <b>PDF (nhiều trang, hỗ trợ đọc trực tiếp lớp chữ gốc)</b> ở thanh bên trái.<br/>
                Chỉ cần <b>gõ lệnh tiếng Việt tự nhiên</b> (kiểu PDFSimpli) hoặc khoanh vùng để chỉnh sửa chuẩn Font, Cỡ chữ, Màu mực và Đường chân chữ (Baseline)!
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.info("**🤖 Ra lệnh AI (PDFSimpli)**\n\nGõ lệnh tự nhiên: *\"Đổi ngày 05/12 thành 14/12, sửa tên Nguyễn Văn A thành Trần Văn B\"* → tự khớp 100% Font, Màu & Baseline!")
    c2.info("**✍️ Sửa chữ Chuẩn xác**\n\nĐọc trực tiếp Font/Size/Hex từ PDF hoặc đo CV từ pixel thật. Xóa đúng nét chữ giữ vân giấy & kẻ bảng + hòa trộn ảnh scan.")
    c3.info("**🧹 Xóa Vật thể (Inpaint)**\n\nCọ vẽ / Khung / Đa giác → Gemini / Replicate / OpenCV kèm tự động căn chỉnh viền ghép chống lệch nét.")
    c4.info("**🖼️ Ghép & 🎨 Pro Tools**\n\nTách nền con dấu/chữ ký khử bóng chụp điện thoại, thư viện mẫu dùng lại, hút màu & che nhanh không tốn Token.")
    st.stop()


img_w, img_h = active_img.size
pdf_lines_current = get_current_pdf_lines()
has_pdf_text_layer = len(pdf_lines_current) > 0

# ---------------------------------------------------------------------------
# Active Mode Switcher (Executes ONLY active mode -> 4x faster on 300 DPI!)
# ---------------------------------------------------------------------------
MODES = [
    "🤖 Ra lệnh AI (PDFSimpli)",
    "✍️ Sửa chữ chuẩn xác (Batch)",
    "🧹 Xóa vật thể (Inpaint)",
    "🖼️ Ghép & Tách nền",
    "🎨 Hút màu & Vẽ hình",
]
if st.session_state.get("pending_active_mode") in MODES:
    st.session_state.active_mode = st.session_state.pending_active_mode
    st.session_state.active_mode_radio = st.session_state.pending_active_mode
    st.session_state.pending_active_mode = None
cur_mode = st.session_state.active_mode if st.session_state.active_mode in MODES else MODES[0]
ms_col1, ms_col2 = st.columns([2.25, 1.0], gap="small")
with ms_col1:
    selected_mode = st.radio(
        "Chế độ làm việc",
        MODES,
        index=MODES.index(cur_mode),
        horizontal=True,
        label_visibility="collapsed",
        key="active_mode_radio",
    )
st.session_state.active_mode = selected_mode

# On-screen 1-click AI Provider switcher (Auto failover OR direct pick!)
with ms_col2:
    provider_opts = [
        ("auto", "⚡ AI: Tự động v3.0 (Định vị: GitHub/Qwen → Gemini)"),
        ("gemini", f"💎 Gemini ({'auto-latest' if cfg.get('gemini_vision_model', 'auto') == 'auto' else cfg.get('gemini_vision_model')})" + ("" if gemini_ok else " [chưa có Key]")),
        ("github", f"🐙 GitHub Models ({cfg.get('github_models_model', 'openai/gpt-4o')})" + ("" if github_ok else " [chưa có Key]")),
        ("openrouter", f"🌐 OpenRouter ({str(cfg.get('openrouter_model', 'qwen-vl:free')).split('/')[-1]})" + ("" if openrouter_ok else " [chưa có Key]")),
    ]
    if groq_ok:
        provider_opts.append(("groq", f"🚀 Groq ({str(cfg.get('groq_model', 'llama-4')).split('/')[-1]})"))
    p_keys = [p[0] for p in provider_opts]
    p_labels = {p[0]: p[1] for p in provider_opts}
    cur_vp = cfg.get("vision_provider_mode", "auto")
    if cur_vp not in p_keys:
        cur_vp = "auto"
    picked_vp = st.selectbox(
        "Động cơ AI xử lý",
        p_keys,
        index=p_keys.index(cur_vp),
        format_func=lambda k: p_labels[k],
        label_visibility="collapsed",
        help="Chọn 'Tự động' để tự xoay vòng khi lỗi 503/429, hoặc chọn cố định Gemini / GitHub Models / OpenRouter.",
    )
    if picked_vp != cfg.get("vision_provider_mode"):
        st.session_state.config["vision_provider_mode"] = picked_vp
        cfg = st.session_state.config

# ---------------------------------------------------------------------------
# Workspace Toolbar: Doc Info, Zoom, Focus Crop, Before/After & Clear
# ---------------------------------------------------------------------------
doc_badge = (
    f"📄 PDF Trang {st.session_state.current_page + 1}/{st.session_state.pdf_page_count}"
    + (" • 🎯 Lớp chữ gốc" if has_pdf_text_layer else " • 🖼️ PDF Scan")
    if st.session_state.doc_type == "pdf"
    else "🖼️ Ảnh"
)

tb1, tb2, tb3, tb4, tb5, tb6, tb7, tb8 = st.columns([2.4, 0.65, 0.6, 0.6, 0.6, 1.3, 1.25, 0.95])
with tb1:
    st.caption(f"{doc_badge} • **{img_w}×{img_h} px** • `{st.session_state.doc_name}`")
with tb2:
    if st.button("Vừa khung", width="stretch"):
        st.session_state.zoom_pct = 100
        st.rerun()
with tb3:
    if st.button("100%", width="stretch", type="primary" if st.session_state.zoom_pct == 100 else "secondary"):
        st.session_state.zoom_pct = 100
        st.rerun()
with tb4:
    if st.button("150%", width="stretch", type="primary" if st.session_state.zoom_pct == 150 else "secondary"):
        st.session_state.zoom_pct = 150
        st.rerun()
with tb5:
    if st.button("200%", width="stretch", type="primary" if st.session_state.zoom_pct == 200 else "secondary"):
        st.session_state.zoom_pct = 200
        st.rerun()
with tb6:
    if st.session_state.focus_box is not None:
        if st.button("↩️ Thoát Focus Crop", width="stretch", type="primary"):
            set_focus_box(None)
            st.rerun()
    else:
        lbl_fc = "❌ Hủy chọn Focus" if st.session_state.picking_focus else "🔍 Kính lúp (Focus)"
        if st.button(lbl_fc, width="stretch", type="primary" if st.session_state.picking_focus else "secondary"):
            st.session_state.picking_focus = not st.session_state.picking_focus
            st.rerun()
with tb7:
    has_changes = orig_img is not None and len(st.session_state.pages_history.get(st.session_state.current_page, [])) > 1
    if st.button(
        "🌗 Đóng So sánh" if st.session_state.show_compare else "🌗 So sánh Trước/Sau",
        width="stretch",
        disabled=not has_changes,
    ):
        st.session_state.show_compare = not st.session_state.show_compare
        st.rerun()
with tb8:
    if st.button("🧹 Xóa nét vẽ", width="stretch"):
        st.session_state.canvas_version += 1
        st.session_state.batch_boxes = {}
        st.session_state.batch_raw_rects = []
        st.session_state.batch_initial_drawing = None
        st.rerun()

# Zoom slider only shown for canvas modes (keeps Command AI mode super clean!)
if selected_mode != "🤖 Ra lệnh AI (PDFSimpli)":
    z_col1, _ = st.columns([2.15, 1.0])
    with z_col1:
        zoom_slider = st.slider(
            "🔎 Mức phóng to Canvas (Zoom %)",
            min_value=50,
            max_value=300,
            value=int(st.session_state.zoom_pct),
            step=10,
            format="%d%%",
        )
        if zoom_slider != st.session_state.zoom_pct:
            st.session_state.zoom_pct = zoom_slider

# --- Optional Before / After Comparison Drawer ---
if st.session_state.show_compare and orig_img is not None:
    with st.container(border=True):
        cc1, cc2, cc3 = st.columns([2.2, 1.0, 0.8])
        with cc1:
            split_val = st.slider(
                "Kéo thanh chia đôi Trước (Gốc) ◀━━▶ Sau (Đã sửa)",
                min_value=0,
                max_value=100,
                value=int(st.session_state.compare_split),
            )
            st.session_state.compare_split = split_val
        with cc2:
            flash_mode = st.radio(
                "Chế độ đối chiếu",
                ["Thanh kéo chia đôi", "Xem Bản gốc", "Xem Bản đã sửa"],
                horizontal=True,
            )
        with cc3:
            if st.button("✖️ Đóng đối chiếu", width="stretch"):
                st.session_state.show_compare = False
                st.rerun()

        cmp_orig = orig_img.crop(st.session_state.focus_box) if st.session_state.focus_box else orig_img
        cmp_curr = active_img.crop(st.session_state.focus_box) if st.session_state.focus_box else active_img
        if flash_mode == "Xem Bản gốc":
            st.image(cmp_orig, caption="Bản gốc ban đầu", width="stretch")
        elif flash_mode == "Xem Bản đã sửa":
            st.image(cmp_curr, caption="Bản đã chỉnh sửa hiện tại", width="stretch")
        else:
            st.image(make_split_comparison_image(cmp_orig, cmp_curr, split_pct=split_val, max_width=1350), width="stretch")

# --- Optional Interactive Focus Crop Picker ---
if st.session_state.picking_focus:
    with st.container(border=True):
        st.markdown("#### 🔍 Kính lúp / Cắt vùng làm việc chi tiết (Focus Crop)")
        fc_w, fc_h = compute_canvas_size(img_w, img_h, max_width=1020, max_height=560, zoom_pct=100)
        fc_canvas = render_canvas(
            fill_color="rgba(16, 185, 129, 0.18)",
            stroke_width=3,
            stroke_color="#10B981",
            background_image=active_img,
            update_streamlit=True,
            height=fc_h,
            width=fc_w,
            max_display_height=580,
            drawing_mode="rect",
            return_image_data=False,
            key=f"canvas_focus_picker_{st.session_state.canvas_version}_{st.session_state.current_page}",
        )
        picked_fc = extract_latest_rect(fc_canvas.json_data, fc_w, fc_h, img_w, img_h)

        q1, q2, q3, q4, q5 = st.columns(5)
        if q1.button("↖️ Góc trên-trái", width="stretch"):
            set_focus_box((0, 0, img_w // 2, img_h // 2))
            st.rerun()
        if q2.button("↗️ Góc trên-phải", width="stretch"):
            set_focus_box((img_w // 2, 0, img_w, img_h // 2))
            st.rerun()
        if q3.button("↙️ Góc dưới-trái", width="stretch"):
            set_focus_box((0, img_h // 2, img_w // 2, img_h))
            st.rerun()
        if q4.button("↘️ Góc dưới-phải", width="stretch"):
            set_focus_box((img_w // 2, img_h // 2, img_w, img_h))
            st.rerun()
        if q5.button("✅ Phóng đại vùng đã khoanh", type="primary", width="stretch", disabled=(picked_fc is None)):
            set_focus_box(picked_fc)
            st.rerun()
    st.stop()

# Active Viewport (Full page OR Focus Crop slice)
focus_box: Optional[Tuple[int, int, int, int]] = st.session_state.focus_box
if focus_box is not None:
    vx1, vy1, vx2, vy2 = focus_box
    vx1 = max(0, min(img_w - 20, vx1))
    vy1 = max(0, min(img_h - 20, vy1))
    vx2 = max(vx1 + 20, min(img_w, vx2))
    vy2 = max(vy1 + 20, min(img_h, vy2))
    focus_box = (vx1, vy1, vx2, vy2)
    work_img = active_img.crop(focus_box)
    viewport_offset = (vx1, vy1)
    st.markdown(
        f"""
        <div class="focus-banner">
            🔎 <b>Đang ở chế độ Kính lúp (Focus Crop):</b> Vùng X={vx1}..{vx2}, Y={vy1}..{vy2}
            (<b>{vx2 - vx1}×{vy2 - vy1} px</b> trích từ trang <b>{img_w}×{img_h} px</b>) —
            Mọi thao tác sẽ tự động ghép chuẩn xác từng pixel về trang gốc!
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    work_img = active_img
    viewport_offset = (0, 0)

view_w, view_h = work_img.size


def _get_canvas_geometry_and_bg() -> Tuple[int, int, str]:
    cw, ch = compute_canvas_size(
        view_w,
        view_h,
        max_width=1060,
        max_height=760,
        zoom_pct=int(st.session_state.zoom_pct),
    )
    bg_sig = (id(active_img), focus_box, cw, ch)
    if st.session_state.get("_canvas_bg_sig") != bg_sig:
        disp_img = (
            work_img.resize((cw, ch), Image.Resampling.LANCZOS)
            if (view_w != cw or view_h != ch)
            else work_img
        )
        jbuf = io.BytesIO()
        disp_img.convert("RGB").save(jbuf, format="JPEG", quality=92)
        st.session_state._canvas_bg_url = "data:image/jpeg;base64," + base64.b64encode(jbuf.getvalue()).decode("ascii")
        st.session_state._canvas_bg_sig = bg_sig
    return cw, ch, st.session_state._canvas_bg_url


# ===========================================================================
# MODE 0: 🤖 RA LỆNH AI (PDFSIMPLI COMMAND + QUÉT VÙNG + DÁN/GHÉP ẢNH ĐỀ XUẤT)
# ===========================================================================
if selected_mode == "🤖 Ra lệnh AI (PDFSimpli)":
    def _set_cmd_attachment(raw_bytes: bytes, source_id: str) -> None:
        im_rgba = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
        st.session_state.cmd_attach_id = source_id
        st.session_state.cmd_attach_orig = im_rgba
        st.session_state.cmd_attach_cutout = None
        st.session_state.cmd_placements = []
        st.session_state.cmd_place_summary = ""

    def _get_effective_cmd_overlay() -> Optional[Image.Image]:
        orig_att = st.session_state.cmd_attach_orig
        if orig_att is None:
            return None
        if not st.session_state.cmd_attach_rmbg:
            return orig_att
        if st.session_state.cmd_attach_cutout is None:
            cut = remove_background_smart(orig_att, mode="auto_light", sensitivity=34, feather=1)
            st.session_state.cmd_attach_cutout = trim_transparent_borders(cut)
        return st.session_state.cmd_attach_cutout

    def _apply_selected_placement(pl: Dict[str, Any]) -> None:
        st.session_state.cmd_place_cx = int(pl["center_x"])
        st.session_state.cmd_place_cy = int(pl["center_y"])
        st.session_state.cmd_place_w = int(pl["target_width"])
        st.session_state.cmd_place_rot = float(pl.get("rotation_deg", 0.0))
        st.session_state.cmd_place_op = int(pl.get("opacity_pct", 95))
        st.session_state.cmd_place_rev = int(st.session_state.get("cmd_place_rev", 0)) + 1

    def _build_batch_initial_drawing(
        boxes_orig: List[Tuple[int, int, int, int]],
        cw: int,
        ch: int,
    ) -> Dict[str, Any]:
        """Build Fabric.js `initial_drawing` JSON so transferred AI boxes appear editable on Canvas."""
        sx = cw / max(1, view_w)
        sy = ch / max(1, view_h)
        ox, oy = viewport_offset
        objs: List[Dict[str, Any]] = []
        for bx1, by1, bx2, by2 in boxes_orig:
            left = max(0.0, (bx1 - ox) * sx)
            top = max(0.0, (by1 - oy) * sy)
            width = max(6.0, (bx2 - bx1) * sx)
            height = max(6.0, (by2 - by1) * sy)
            objs.append(
                {
                    "type": "Rect",
                    "originX": "left",
                    "originY": "top",
                    "left": round(left, 2),
                    "top": round(top, 2),
                    "width": round(width, 2),
                    "height": round(height, 2),
                    "fill": "rgba(124, 92, 255, 0.16)",
                    "stroke": "#7C5CFF",
                    "strokeWidth": 2,
                    "strokeUniform": True,
                    "scaleX": 1.0,
                    "scaleY": 1.0,
                    "angle": 0.0,
                }
            )
        return {"version": "4.4.0", "objects": objs}

    def _push_plan_ops_to_batch_canvas(ops: List[Dict[str, Any]]) -> None:
        """Transfer AI-planned operations directly into Mode 1 (Batch Canvas) so user can drag/resize frames."""
        if not ops:
            return
        d_info = st.session_state.get("cmd_deskew_info")
        used_deskew = bool(d_info and d_info.get("orig_img_id") == id(active_img) and abs(float(d_info.get("angle", 0.0))) >= 1.5)
        cw_b, ch_b = compute_canvas_size(
            view_w,
            view_h,
            max_width=1060,
            max_height=760,
            zoom_pct=int(st.session_state.zoom_pct),
        )
        new_batch: Dict[str, Dict[str, Any]] = {}
        raw_rects: List[Tuple[int, int, int, int]] = []
        for idx_o, op in enumerate(ops):
            orig_b = tuple(int(v) for v in (op.get("orig_box") or op["box"]))
            raw_rects.append(orig_b)
            rot_val = float(op.get("orig_rotation_deg", op.get("rotation_deg", 0.0))) if used_deskew else float(op.get("rotation_deg", 0.0))
            bg_mode_k = str(op.get("bg_mode", "stroke_inpaint"))
            bg_lbl = (
                BG_MODE_OPTIONS[0]
                if bg_mode_k == "stroke_inpaint"
                else (BG_MODE_OPTIONS[1] if bg_mode_k == "inpaint" else (BG_MODE_OPTIONS[2] if bg_mode_k == "fill" else BG_MODE_OPTIONS[3]))
            )
            new_batch[f"c_{idx_o}"] = {
                "box": orig_b,
                "source": "canvas",
                "detect_source": str(op.get("source", "ai+cv")),
                "pdf_font_raw": "",
                "enabled": bool(op.get("enabled", True)),
                "_rev": 1,
                "text": str(op.get("text", "")),
                "font_name": op.get("font_name", st.session_state.default_txt_font),
                "font_size_px": int(op.get("font_size_px", 20)),
                "bold": bool(op.get("bold", False)),
                "italic": bool(op.get("italic", False)),
                "text_color_hex": _safe_hex(op.get("text_color_hex"), "#111111"),
                "bg_color_hex": _safe_hex(op.get("bg_color_hex"), "#FFFFFF"),
                "align": op.get("align", "left"),
                "opacity_pct": int(op.get("opacity_pct", 100)),
                "rotation_deg": round(rot_val, 1),
                "offset_x": int(op.get("offset_x", 0)),
                "offset_y": int(op.get("offset_y", 0)),
                "line_spacing": int(op.get("line_spacing", 4)),
                "letter_spacing": float(op.get("letter_spacing", 0.0)),
                "auto_fit": bool(op.get("auto_fit", False)),
                "highlight_bg": bool(op.get("highlight_bg", False)),
                "highlight_color_hex": _safe_hex(op.get("bg_color_hex"), "#FFFFFF"),
                "highlight_pad_px": 3,
                "bg_mode_label": bg_lbl,
                "ink_box": None if used_deskew else op.get("ink_box"),
                "baseline_y": None if used_deskew else op.get("baseline_y"),
                "use_exact_baseline": not used_deskew,
                "ink_blend": op.get("ink_blend", "normal"),
                "realism_blur": float(op.get("realism_blur", 0.0)),
                "realism_grain": float(op.get("realism_grain", 0.0)),
                "preserve_text_on_resize": True,
            }

        st.session_state.batch_boxes = new_batch
        st.session_state.batch_raw_rects = raw_rects
        st.session_state.batch_initial_drawing = _build_batch_initial_drawing(raw_rects, cw_b, ch_b)
        st.session_state.canvas_version += 1
        st.session_state.pending_active_mode = "✍️ Sửa chữ chuẩn xác (Batch)"

    def _format_provider_note(meta: Optional[Dict[str, Any]]) -> str:
        if not meta:
            return ""
        prov_lbl = meta.get("provider_label") or meta.get("provider", "AI")
        mdl = meta.get("used_model", "")
        if meta.get("provider_fallback_triggered"):
            return f"🛡️ Tự động chuyển dự phòng sang **{prov_lbl}** (`{mdl}`)"
        if meta.get("model_fallback_triggered"):
            return f"⚡ **{prov_lbl}** tự động chuyển model sang `{mdl}` (tránh 503/429)"
        if meta.get("fallback_triggered"):
            return f"⚡ **{prov_lbl}** dùng Key #{meta.get('used_key_index', 1)} (`{mdl}`)"
        return f"✅ Xử lý bởi **{prov_lbl}** (`{mdl}`)"

    cmd_left, cmd_right = st.columns([1.42, 1.18], gap="medium")
    cmd_preview_img: Optional[Image.Image] = None

    # Optional interactive ROI selector on top of Left column (for scanning or guiding image placement!)
    with cmd_left:
        roi_tb1, roi_tb2 = st.columns([1.6, 1.0])
        st.session_state.cmd_draw_roi = roi_tb1.toggle(
            "🔲 Bật khung khoanh vùng (Quét vùng cụ thể / Gợi ý chỗ ghép ảnh)",
            value=bool(st.session_state.cmd_draw_roi),
            help="Bật để kéo khung chữ nhật khoanh 1 khu vực cụ thể trên trang rồi quét chọn chữ cần sửa hoặc gợi ý vùng ghép ảnh.",
        )
        if st.session_state.cmd_roi_box is not None:
            if roi_tb2.button("❌ Bỏ vùng đã khoanh", width="stretch"):
                st.session_state.cmd_roi_box = None
                st.session_state.canvas_version += 1
                st.rerun()

        if st.session_state.cmd_draw_roi:
            rc_w, rc_h, rc_bg = _get_canvas_geometry_and_bg()
            roi_canvas = render_canvas(
                fill_color="rgba(16, 185, 129, 0.16)",
                stroke_width=3,
                stroke_color="#10B981",
                background_image=rc_bg,
                update_streamlit=True,
                height=rc_h,
                width=rc_w,
                max_display_height=680,
                drawing_mode="rect",
                return_image_data=False,
                display_toolbar=True,
                key=f"canvas_cmd_roi_{st.session_state.canvas_version}_{st.session_state.current_page}_{focus_box}",
            )
            picked_roi = extract_latest_rect(
                roi_canvas.json_data,
                rc_w,
                rc_h,
                view_w,
                view_h,
                viewport_offset=viewport_offset,
                full_size=(img_w, img_h),
            )
            if picked_roi is not None:
                st.session_state.cmd_roi_box = picked_roi
            if st.session_state.cmd_roi_box is not None:
                rx1, ry1, rx2, ry2 = st.session_state.cmd_roi_box
                st.caption(f"🎯 Đã khoanh vùng mục tiêu: X={rx1}..{rx2}, Y={ry1}..{ry2} ({rx2 - rx1}×{ry2 - ry1} px)")
            else:
                st.caption("👈 Kéo chuột vẽ 1 khung xanh trên ảnh để chọn vùng muốn quét hoặc muốn ghép ảnh.")

    active_cmd_roi: Optional[Tuple[int, int, int, int]] = st.session_state.cmd_roi_box or focus_box

    with cmd_right:
        st.markdown("#### 🤖 Ra lệnh AI • Quét vùng chọn sửa • Dán ảnh để ghép")
        if st.session_state.cmd_last_provider_note:
            st.caption(st.session_state.cmd_last_provider_note)

        if has_pdf_text_layer:
            st.success(
                f"🎯 **PDF có lớp chữ gốc ({len(pdf_lines_current)} dòng):** Khớp **100% Font, Cỡ chữ, Màu RGB & Baseline**!"
            )
        else:
            st.info(
                "🔍 **Chế độ Ảnh / Scan:** AI tự động fallback đa-model & AI dự phòng + CV đo chuẩn **Màu mực thật, Cỡ chữ & Baseline**."
            )

        # Quick command pills
        st.caption("💡 Lệnh mẫu nhanh:")
        sp1, sp2, sp3, sp4 = st.columns(4)
        if sp1.button("📅 Đổi ngày", width="stretch"):
            st.session_state.cmd_input_text = "Đổi ngày tháng trên tài liệu thành ngày 15/12/2026"
            st.rerun()
        if sp2.button("✍️ Sửa chính tả", width="stretch"):
            st.session_state.cmd_input_text = "Kiểm tra và sửa toàn bộ lỗi chính tả tiếng Việt trên trang này, giữ nguyên định dạng."
            st.rerun()
        if sp3.button("📌 Đóng dấu/ký", width="stretch"):
            st.session_state.cmd_input_text = "Đóng con dấu / chữ ký đã đính kèm vào đúng vị trí ký tên ở góc dưới bên phải, tự tách nền và hòa trộn mực thật."
            st.rerun()
        if sp4.button("🧹 Làm sạch nền", width="stretch"):
            st.session_state.cmd_input_text = "Xóa con dấu cũ và làm sạch các vết bẩn mờ trên giấy, giữ nguyên toàn bộ chữ và đường kẻ bảng."
            st.rerun()

        user_cmd = st.text_area(
            "Nhập lệnh chỉnh sửa (hỗ trợ cả sửa chữ lẫn yêu cầu ghép ảnh đã dán bên dưới)",
            value=st.session_state.cmd_input_text,
            height=88,
            placeholder=(
                "Ví dụ:\n"
                "- Đổi 'Nguyễn Văn A' thành 'Trần Văn B', đổi ngày 05/12/2026 thành 15/12/2026\n"
                "- Dán ảnh con dấu bên dưới rồi gõ: 'Đóng con dấu này lên góc dưới phải chỗ Giám đốc ký tên'\n"
                "- Hoặc gộp cả hai: 'Đổi tổng tiền thành 18.500.000 và chèn chữ ký này vào cuối trang'"
            ),
        )
        st.session_state.cmd_input_text = user_cmd

        # --- Inline Image Attachment / Ctrl+V Clipboard Paste inside Command Box ---
        with st.container(border=True):
            st.markdown("**📎 Dán / Đính kèm ảnh vào khung lệnh để AI đề xuất vị trí ghép**")
            pasted_bytes = render_clipboard_image_paste(key=f"cmd_clip_paste_{st.session_state.current_page}")
            if pasted_bytes:
                p_id = f"clip_{hashlib.md5(pasted_bytes).hexdigest()[:12]}"
                if st.session_state.cmd_attach_id != p_id:
                    _set_cmd_attachment(pasted_bytes, p_id)
                    st.rerun()

            at1, at2 = st.columns([1.3, 1.0])
            cmd_up = at1.file_uploader(
                "Hoặc chọn file ảnh (Con dấu, Chữ ký, Logo, Ảnh thẻ)",
                type=["png", "jpg", "jpeg", "webp"],
                key="cmd_attach_uploader",
                label_visibility="collapsed",
            )
            if cmd_up is not None:
                ub = cmd_up.getvalue()
                u_id = f"up_{cmd_up.name}_{hashlib.md5(ub).hexdigest()[:10]}"
                if st.session_state.cmd_attach_id != u_id:
                    _set_cmd_attachment(ub, u_id)
                    st.rerun()

            saved_cmd_assets = list_saved_assets()
            if saved_cmd_assets:
                pick_lib = at2.selectbox(
                    "Hoặc chọn mẫu đã lưu",
                    ["— Thư viện mẫu —"] + saved_cmd_assets,
                    key="cmd_lib_pick",
                    label_visibility="collapsed",
                )
                if pick_lib != "— Thư viện mẫu —":
                    lib_id = f"lib_{pick_lib}"
                    if st.session_state.cmd_attach_id != lib_id:
                        loaded_a = load_asset(pick_lib)
                        if loaded_a is not None:
                            st.session_state.cmd_attach_id = lib_id
                            st.session_state.cmd_attach_orig = loaded_a
                            st.session_state.cmd_attach_cutout = loaded_a
                            st.session_state.cmd_attach_rmbg = False
                            st.session_state.cmd_placements = []
                            st.rerun()
            else:
                at2.caption("💡 Lưu mẫu ở mục Ghép ảnh để chọn nhanh 1 click.")

            if st.session_state.cmd_attach_orig is not None:
                pv_c1, pv_c2 = st.columns([0.85, 1.45])
                eff_ov = _get_effective_cmd_overlay()
                if eff_ov is not None:
                    pv_c1.image(_make_checkerboard_preview(eff_ov, max_side=140), width=120)
                with pv_c2:
                    new_rmbg = st.checkbox(
                        "🪄 Tự tách nền giấy/trắng",
                        value=bool(st.session_state.cmd_attach_rmbg),
                        key="cmd_att_rmbg_chk",
                    )
                    if new_rmbg != st.session_state.cmd_attach_rmbg:
                        st.session_state.cmd_attach_rmbg = new_rmbg
                        st.session_state.cmd_attach_cutout = None
                        st.rerun()
                    if st.button("❌ Gỡ ảnh đính kèm", width="stretch"):
                        st.session_state.cmd_attach_id = None
                        st.session_state.cmd_attach_orig = None
                        st.session_state.cmd_attach_cutout = None
                        st.session_state.cmd_placements = []
                        st.session_state.cmd_place_summary = ""
                        st.rerun()

        # --- Primary Command Execution Buttons ---
        has_attach = st.session_state.cmd_attach_orig is not None
        if has_attach:
            btn_c1, btn_c2 = st.columns([1.45, 1.0])
            run_place_btn = btn_c1.button(
                "📌 AI Đề xuất vị trí ghép ảnh (+ chạy lệnh)",
                type="primary",
                width="stretch",
            )
            run_cmd_btn = btn_c2.button(
                "✨ Chỉ sửa chữ theo lệnh",
                width="stretch",
                disabled=not bool(user_cmd.strip()),
            )
            run_vis_btn = False
        else:
            run_place_btn = False
            btn_c1, btn_c2 = st.columns([1.35, 1.0])
            run_cmd_btn = btn_c1.button(
                "✨ Thực thi Lệnh AI (Chuẩn Font & Màu)",
                type="primary",
                width="stretch",
                disabled=not bool(user_cmd.strip()),
            )
            run_vis_btn = btn_c2.button(
                "🎨 AI Tái tạo ảnh tự nhiên",
                width="stretch",
                disabled=not bool(user_cmd.strip()),
                help="Khuyên dùng cho ảnh chụp nghiêng, thẻ đồ họa, poster, nền chuyển sắc (gold/gradient) hoặc xóa con dấu/vết bẩn!",
            )

        # --- Handler: AI Proposed Image Placement (+ optional combined text edit!) ---
        if run_place_btn and st.session_state.cmd_attach_orig is not None:
            with st.spinner("🤖 AI đang phân tích tài liệu và đề xuất vị trí ghép ảnh tối ưu..."):
                try:
                    pl_res = plan_image_placement_ai(
                        api_key=gemini_keys_active,
                        base_img=active_img,
                        overlay_img=st.session_state.cmd_attach_orig,
                        command=user_cmd,
                        roi_box=active_cmd_roi,
                        model=cfg.get("gemini_vision_model", "auto"),
                        backup_cfg=cfg,
                    )
                    st.session_state.cmd_last_provider_note = _format_provider_note(pl_res.get("_meta"))
                    st.session_state.cmd_placements = pl_res["placements"]
                    st.session_state.cmd_placement_idx = 0
                    st.session_state.cmd_place_summary = pl_res["summary"]
                    st.session_state.cmd_attach_rmbg = bool(pl_res["auto_remove_bg"])
                    st.session_state.cmd_attach_cutout = None
                    st.session_state.cmd_place_blend = pl_res["recommended_blend"]
                    st.session_state.cmd_place_clean = bool(pl_res["clean_under"])
                    if pl_res["placements"]:
                        _apply_selected_placement(pl_res["placements"][0])

                    # If user's command ALSO mentions changing text (e.g. "đổi", "sửa", "thay", "xóa chữ"), run text planner too!
                    cmd_low = user_cmd.lower()
                    if user_cmd.strip() and any(k in cmd_low for k in ("đổi", "sửa", "thành", "xóa dòng", "thay chữ", "replace")):
                        try:
                            if has_pdf_text_layer and st.session_state.pdf_bytes is not None:
                                tplan = plan_command_on_pdf_lines_gemini(
                                    api_key=gemini_keys_active,
                                    command=user_cmd,
                                    pdf_lines=pdf_lines_current,
                                    page_img=active_img,
                                    model=cfg.get("gemini_vision_model", "auto"),
                                    backup_cfg=cfg,
                                )
                                t_ops = resolve_pdf_command_operations(
                                    raw_ops=tplan["operations"],
                                    pdf_bytes=st.session_state.pdf_bytes,
                                    page_index=st.session_state.current_page,
                                    dpi=st.session_state.pdf_dpi,
                                    pdf_lines=pdf_lines_current,
                                    page_img=active_img,
                                )
                            else:
                                tplan = plan_command_on_image_gemini(
                                    api_key=gemini_keys_active,
                                    command=user_cmd,
                                    full_img=active_img,
                                    model=cfg.get("gemini_vision_model", "auto"),
                                    roi_box=active_cmd_roi,
                                    backup_cfg=cfg,
                                )
                                t_ops = tplan["operations"]
                            if t_ops:
                                st.session_state.cmd_plan_ops = t_ops
                                st.session_state.cmd_plan_summary = tplan.get("summary", "")
                                st.session_state.cmd_plan_rev += 1
                                if not has_pdf_text_layer and abs(float(tplan.get("deskew_angle", 0.0))) >= 1.5 and tplan.get("deskew_img") is not None:
                                    st.session_state.cmd_deskew_info = {
                                        "angle": float(tplan["deskew_angle"]),
                                        "deskew_img": tplan["deskew_img"],
                                        "m_fwd": tplan["deskew_m_fwd"],
                                        "m_inv": tplan["deskew_m_inv"],
                                        "orig_img_id": id(active_img),
                                    }
                                else:
                                    st.session_state.cmd_deskew_info = None
                        except Exception:
                            pass
                    st.rerun()
                except AIClientError as err:
                    st.error(str(err))

        # --- Handler: Natural Language Text Command ---
        if run_cmd_btn:
            with st.spinner("🤖 AI đang đọc tài liệu, tự động fallback model/dự phòng & khớp Font/Màu/Baseline..."):
                try:
                    if has_pdf_text_layer and st.session_state.pdf_bytes is not None:
                        plan = plan_command_on_pdf_lines_gemini(
                            api_key=gemini_keys_active,
                            command=user_cmd,
                            pdf_lines=pdf_lines_current,
                            page_img=active_img,
                            model=cfg.get("gemini_vision_model", "auto"),
                            backup_cfg=cfg,
                        )
                        resolved_ops = resolve_pdf_command_operations(
                            raw_ops=plan["operations"],
                            pdf_bytes=st.session_state.pdf_bytes,
                            page_index=st.session_state.current_page,
                            dpi=st.session_state.pdf_dpi,
                            pdf_lines=pdf_lines_current,
                            page_img=active_img,
                        )
                    else:
                        plan = plan_command_on_image_gemini(
                            api_key=gemini_keys_active,
                            command=user_cmd,
                            full_img=active_img,
                            model=cfg.get("gemini_vision_model", "auto"),
                            roi_box=active_cmd_roi,
                            backup_cfg=cfg,
                        )
                        resolved_ops = plan["operations"]

                    st.session_state.cmd_last_provider_note = _format_provider_note(plan.get("_meta"))
                    st.session_state.cmd_plan_summary = plan.get("summary", "")
                    st.session_state.cmd_plan_ops = resolved_ops
                    st.session_state.cmd_plan_rev += 1
                    st.session_state.cmd_needs_visual = bool(plan.get("needs_visual_ai", False))
                    st.session_state.cmd_is_complex = bool(plan.get("is_complex_graphic", False))
                    st.session_state.cmd_visual_prompt = plan.get("visual_prompt", "")
                    st.session_state.cmd_visual_preview = None
                    if (
                        not has_pdf_text_layer
                        and abs(float(plan.get("deskew_angle", 0.0))) >= 1.5
                        and plan.get("deskew_img") is not None
                    ):
                        st.session_state.cmd_deskew_info = {
                            "angle": float(plan["deskew_angle"]),
                            "deskew_img": plan["deskew_img"],
                            "m_fwd": plan["deskew_m_fwd"],
                            "m_inv": plan["deskew_m_inv"],
                            "orig_img_id": id(active_img),
                        }
                    else:
                        st.session_state.cmd_deskew_info = None

                    if not resolved_ops and plan.get("needs_visual_ai"):
                        vis_out, v_meta = execute_visual_command_gemini(
                            api_key=gemini_keys_active,
                            original_img=active_img,
                            instruction=plan.get("visual_prompt") or user_cmd,
                            model=cfg.get("gemini_image_model", "auto"),
                        )
                        st.session_state.cmd_last_provider_note = _format_provider_note(v_meta)
                        st.session_state.cmd_visual_preview = vis_out
                    elif not resolved_ops:
                        st.warning(
                            f"AI không tìm thấy chữ phù hợp với lệnh trên trang này. Phản hồi: {plan.get('summary', '')}"
                        )
                    st.rerun()
                except AIClientError as err:
                    st.error(str(err))

        if run_vis_btn:
            with st.spinner("🎨 Gemini Image Edit đang xử lý trực tiếp lệnh hình ảnh..."):
                try:
                    vis_out, v_meta = execute_visual_command_gemini(
                        api_key=gemini_keys_active,
                        original_img=active_img,
                        instruction=user_cmd,
                        model=cfg.get("gemini_image_model", "auto"),
                    )
                    st.session_state.cmd_last_provider_note = _format_provider_note(v_meta)
                    st.session_state.cmd_visual_preview = vis_out
                    st.session_state.cmd_plan_ops = []
                    st.session_state.cmd_plan_summary = f"Chỉnh ảnh trực tiếp: {user_cmd[:80]}"
                    st.rerun()
                except AIClientError as err:
                    st.error(str(err))

        # --- SECTION B: 🔍 QUÉT VÙNG ĐỂ LỰA CHỌN THAY ĐỔI (SCAN & SELECT) ---
        st.divider()
        scanned_list: List[Dict[str, Any]] = st.session_state.cmd_scanned_regions
        with st.expander(
            f"🔍 Quét vùng để lựa chọn thay đổi ({len(scanned_list)} vùng đã quét)",
            expanded=bool(scanned_list),
        ):
            roi_txt = "trong khung xanh đã khoanh" if active_cmd_roi is not None else "toàn trang"
            st.caption(
                f"Quét tự động mọi ô/dòng chữ **{roi_txt}** → tích chọn đúng những vùng muốn sửa & nhập chữ mới (không cần khoanh từng ô)."
            )
            sc1, sc2 = st.columns(2)
            if has_pdf_text_layer:
                if sc1.button(f"🎯 Quét PDF ({roi_txt} — 0 Token)", width="stretch", type="primary"):
                    regions_pdf: List[Dict[str, Any]] = []
                    for ln in pdf_lines_current:
                        lb = ln["box"]
                        if active_cmd_roi is not None:
                            cx_l = (lb[0] + lb[2]) * 0.5
                            cy_l = (lb[1] + lb[3]) * 0.5
                            if not (active_cmd_roi[0] <= cx_l <= active_cmd_roi[2] and active_cmd_roi[1] <= cy_l <= active_cmd_roi[3]):
                                continue
                        op_item = build_direct_pdf_line_op(ln, ln["text"], active_img)
                        op_item["id"] = len(regions_pdf)
                        op_item["selected"] = False
                        regions_pdf.append(op_item)
                    st.session_state.cmd_scanned_regions = regions_pdf
                    st.session_state.cmd_scan_rev += 1
                    st.rerun()
            else:
                if sc1.button(f"🤖 AI Quét chữ ({roi_txt})", width="stretch", type="primary"):
                    with st.spinner(f"AI đang quét các vùng chữ {roi_txt}..."):
                        try:
                            regs, s_meta = scan_regions_on_image_ai(
                                api_key=gemini_keys_active,
                                full_img=active_img,
                                roi_box=active_cmd_roi,
                                model=cfg.get("gemini_vision_model", "auto"),
                                backup_cfg=cfg,
                            )
                            st.session_state.cmd_last_provider_note = _format_provider_note(s_meta)
                            st.session_state.cmd_scanned_regions = regs
                            st.session_state.cmd_scan_rev += 1
                            st.rerun()
                        except AIClientError as err:
                            st.error(str(err))

            if sc2.button(f"⚡ CV Quét nhanh ({roi_txt} — 0 Token)", width="stretch"):
                regs_cv = scan_text_regions_cv(
                    img=active_img,
                    roi_box=active_cmd_roi,
                    default_font=st.session_state.default_txt_font,
                )
                st.session_state.cmd_scanned_regions = regs_cv
                st.session_state.cmd_scan_rev += 1
                st.rerun()

            if scanned_list:
                df_scan = pd.DataFrame(
                    [
                        {
                            "Chọn": bool(r.get("selected", False)),
                            "#": idx + 1,
                            "Chữ gốc": str(r.get("old_text", "")),
                            "Chữ mới (để trống = xóa)": str(r.get("text", r.get("old_text", ""))),
                            "Cỡ (px)": int(r.get("font_size_px", 20)),
                            "Màu": str(r.get("text_color_hex", "#111111")),
                        }
                        for idx, r in enumerate(scanned_list)
                    ]
                )
                edited_df = st.data_editor(
                    df_scan,
                    width="stretch",
                    hide_index=True,
                    num_rows="fixed",
                    column_config={
                        "Chọn": st.column_config.CheckboxColumn("Chọn", width="small"),
                        "#": st.column_config.NumberColumn("#", disabled=True, width="small"),
                        "Chữ gốc": st.column_config.TextColumn("Chữ gốc", disabled=True),
                        "Chữ mới (để trống = xóa)": st.column_config.TextColumn("Chữ mới (để trống = xóa)"),
                        "Cỡ (px)": st.column_config.NumberColumn("Cỡ (px)", min_value=6, max_value=260, step=1, width="small"),
                        "Màu": st.column_config.TextColumn("Màu", width="small"),
                    },
                    key=f"scan_editor_{st.session_state.cmd_scan_rev}",
                )

                sa1, sa2 = st.columns([1.6, 1.0])
                if sa1.button("👁️ Đưa các vùng đã tích vào Xem trước", type="primary", width="stretch"):
                    chosen_ops: List[Dict[str, Any]] = []
                    for row_i, row in edited_df.iterrows():
                        orig_r = dict(scanned_list[int(row_i)])
                        is_sel = bool(row["Chọn"])
                        new_val = str(row["Chữ mới (để trống = xóa)"] or "")
                        orig_r["selected"] = is_sel
                        orig_r["text"] = new_val
                        orig_r["font_size_px"] = int(row["Cỡ (px)"])
                        orig_r["text_color_hex"] = _safe_hex(row["Màu"], orig_r.get("text_color_hex", "#111111"))
                        scanned_list[int(row_i)] = orig_r
                        if is_sel:
                            op_ready = dict(orig_r)
                            op_ready["enabled"] = True
                            op_ready["action"] = "erase" if not new_val.strip() else "replace"
                            op_ready["reason"] = f"Chọn từ vùng quét #{int(row_i) + 1}"
                            chosen_ops.append(op_ready)
                    if not chosen_ops:
                        st.warning("Bạn chưa tích chọn ô nào trong cột **Chọn**.")
                    else:
                        st.session_state.cmd_plan_ops = chosen_ops
                        st.session_state.cmd_deskew_info = None
                        st.session_state.cmd_plan_summary = f"Đã chọn sửa {len(chosen_ops)} vùng từ danh sách quét"
                        st.session_state.cmd_plan_rev += 1
                        st.session_state.cmd_visual_preview = None
                        st.rerun()
                if sa2.button("🧹 Xóa danh sách quét", width="stretch"):
                    st.session_state.cmd_scanned_regions = []
                    st.rerun()

        # --- SECTION C: Proposed Image Placement Review & Fine-Tuning ---
        placements: List[Dict[str, Any]] = st.session_state.cmd_placements
        has_active_placement = bool(placements) and st.session_state.cmd_attach_orig is not None
        if has_active_placement:
            st.divider()
            st.markdown("#### 📌 Vị trí ghép ảnh AI đề xuất")
            if st.session_state.cmd_place_summary:
                st.caption(f"💬 {st.session_state.cmd_place_summary}")

            pl_labels = [f"{p['label']} — {p.get('reason', '')[:45]}" for p in placements]
            cur_pl_idx = min(int(st.session_state.cmd_placement_idx), len(placements) - 1)
            new_pl_idx = st.selectbox(
                "Chọn phương án vị trí đề xuất",
                list(range(len(placements))),
                index=cur_pl_idx,
                format_func=lambda idx_p: pl_labels[idx_p],
                key=f"cmd_pl_sel_{st.session_state.cmd_place_rev}",
            )
            if new_pl_idx != cur_pl_idx:
                st.session_state.cmd_placement_idx = new_pl_idx
                _apply_selected_placement(placements[new_pl_idx])
                st.rerun()

            pr = int(st.session_state.cmd_place_rev)
            pt1, pt2 = st.columns(2)
            st.session_state.cmd_place_blend = (
                "multiply"
                if pt1.checkbox("🖋️ Hòa trộn Multiply (mực thật)", value=(st.session_state.cmd_place_blend == "multiply"), key=f"cpl_mul_{pr}")
                else "normal"
            )
            st.session_state.cmd_place_clean = pt2.checkbox(
                "🧹 Xóa ảnh/chữ cũ bên dưới",
                value=bool(st.session_state.cmd_place_clean),
                key=f"cpl_cln_{pr}",
            )
            ps1, ps2, ps3 = st.columns(3)
            st.session_state.cmd_place_w = ps1.slider("Rộng (px)", 16, max(img_w, 400), min(max(16, int(st.session_state.cmd_place_w)), max(img_w, 400)), key=f"cpl_w_{pr}")
            st.session_state.cmd_place_rot = ps2.slider("Xoay (°)", -180.0, 180.0, float(st.session_state.cmd_place_rot), step=0.5, key=f"cpl_rot_{pr}")
            st.session_state.cmd_place_op = ps3.slider("Độ mờ (%)", 10, 100, int(st.session_state.cmd_place_op), key=f"cpl_op_{pr}")

            ps4, ps5 = st.columns(2)
            st.session_state.cmd_place_cx = ps4.slider("Tâm X (px)", 0, img_w, min(img_w, max(0, int(st.session_state.cmd_place_cx))), key=f"cpl_cx_{pr}")
            st.session_state.cmd_place_cy = ps5.slider("Tâm Y (px)", 0, img_h, min(img_h, max(0, int(st.session_state.cmd_place_cy))), key=f"cpl_cy_{pr}")

        # --- Zero-Token Instant Find & Replace for Selectable PDFs ---
        if has_pdf_text_layer and st.session_state.pdf_bytes is not None:
            with st.expander("⚡ Tìm & Thay thế nhanh trên PDF gốc (0 Token AI)", expanded=False):
                fr1, fr2, fr3 = st.columns([1.2, 1.2, 0.9])
                find_q = fr1.text_input("Tìm chữ", placeholder="VD: 05/12/2026", key="pdf_find_q")
                repl_q = fr2.text_input("Thay bằng", placeholder="VD: 15/12/2026", key="pdf_repl_q")
                if fr3.button("🔎 Tìm & Xem trước", width="stretch", disabled=not bool(find_q.strip())):
                    ops_fr = build_find_replace_ops_pdf(
                        pdf_bytes=st.session_state.pdf_bytes,
                        page_index=st.session_state.current_page,
                        dpi=st.session_state.pdf_dpi,
                        query=find_q,
                        replacement=repl_q,
                        pdf_lines=pdf_lines_current,
                        page_img=active_img,
                    )
                    if not ops_fr:
                        st.warning(f"Không tìm thấy `{find_q}` trên trang PDF này.")
                    else:
                        st.session_state.cmd_plan_ops = ops_fr
                        st.session_state.cmd_deskew_info = None
                        st.session_state.cmd_plan_rev += 1
                        st.session_state.cmd_plan_summary = f"Tìm thấy {len(ops_fr)} vị trí '{find_q}' → '{repl_q}'"
                        st.session_state.cmd_visual_preview = None
                        st.rerun()

        # --- Planned Text Operations Review & Combined Apply ---
        plan_ops: List[Dict[str, Any]] = st.session_state.cmd_plan_ops
        rev_tag = st.session_state.cmd_plan_rev
        fonts_list = available_fonts()

        active_deskew = st.session_state.get("cmd_deskew_info")
        use_active_deskew = bool(
            active_deskew
            and active_deskew.get("orig_img_id") == id(active_img)
            and active_deskew.get("deskew_img") is not None
            and active_deskew.get("m_inv") is not None
            and abs(float(active_deskew.get("angle", 0.0))) >= 1.5
        )

        if plan_ops:
            st.divider()
            st.markdown(f"#### 📋 Kế hoạch sửa chữ ({len(plan_ops)} thao tác)")
            if use_active_deskew:
                st.success(
                    f"📐 **Auto-Deskew v3.0:** Đã tự xoay phẳng **{active_deskew['angle']:+.1f}°** → "
                    "định vị & vẽ 2-Pass ở **0°** → ghép ngược chỉ vùng ROI (giữ 100% độ nét gốc)."
                )
            if st.session_state.cmd_plan_summary:
                st.caption(f"📝 {st.session_state.cmd_plan_summary}")
            if st.session_state.get("cmd_is_complex") and user_cmd.strip() and not use_active_deskew:
                st.info(
                    "💡 Ảnh này có nền đồ họa chuyển sắc — công cụ Khớp chữ v3.0 đã tự xóa nền gradient mịn; "
                    "nếu cần tái tạo chi tiết phức tạp hơn có thể thử **🎨 AI Tái tạo ảnh tự nhiên**."
                )

            for i, op in enumerate(plan_ops):
                tag_act = "🧹 XÓA" if (op.get("action") == "erase" or not str(op.get("text", "")).strip()) else "✍️ SỬA"
                old_s = str(op.get("old_text", ""))[:24]
                new_s = str(op.get("text", ""))[:24]
                with st.expander(f"#{i + 1} [{tag_act}] `{old_s}` → `{new_s or '(xóa)'}`", expanded=(len(plan_ops) <= 2)):
                    oc1, oc2, oc3, oc4 = st.columns([0.9, 1.0, 0.9, 0.9])
                    op["enabled"] = oc1.checkbox("Áp dụng", value=bool(op.get("enabled", True)), key=f"cmd_en_{i}_{rev_tag}")
                    op["text_color_hex"] = oc2.color_picker("Màu mực", value=_safe_hex(op.get("text_color_hex"), "#111111"), key=f"cmd_tc_{i}_{rev_tag}")
                    op["font_size_px"] = oc3.number_input("Cỡ (px)", 6, 260, int(op.get("font_size_px", 20)), key=f"cmd_sz_{i}_{rev_tag}")
                    op["rotation_deg"] = oc4.number_input("Xoay (°)", -45.0, 45.0, float(op.get("rotation_deg", 0.0)), step=0.5, key=f"cmd_rot_{i}_{rev_tag}")

                    op["text"] = st.text_input("Chữ mới (để trống = xóa)", value=str(op.get("text", "")), key=f"cmd_tx_{i}_{rev_tag}")

                    of1, of2, of3, of4, of5 = st.columns([1.6, 0.65, 0.65, 0.8, 0.8])
                    cur_f = op.get("font_name") if op.get("font_name") in fonts_list else fonts_list[0]
                    op["font_name"] = of1.selectbox("Font", fonts_list, index=fonts_list.index(cur_f), key=f"cmd_fn_{i}_{rev_tag}")
                    op["bold"] = of2.checkbox("Đậm", value=bool(op.get("bold", False)), key=f"cmd_b_{i}_{rev_tag}")
                    op["italic"] = of3.checkbox("Nghiêng", value=bool(op.get("italic", False)), key=f"cmd_it_{i}_{rev_tag}")
                    op["offset_x"] = of4.number_input("Dịch X", -100, 100, int(op.get("offset_x", 0)), key=f"cmd_ox_{i}_{rev_tag}")
                    op["offset_y"] = of5.number_input("Dịch Y", -100, 100, int(op.get("offset_y", 0)), key=f"cmd_oy_{i}_{rev_tag}")

                    if op.get("reason"):
                        st.caption(f"💬 {op['reason']} • Nguồn khớp: `{op.get('source', 'cv')}`")

        # Build combined preview (text ops with 2-pass + optional Auto-Deskew Reverse ROI Composite + image overlay!)
        if plan_ops or has_active_placement:
            if plan_ops:
                if use_active_deskew:
                    cmd_preview_img = render_text_items_with_deskew(
                        orig_img=active_img,
                        items=plan_ops,
                        deskew_img=active_deskew["deskew_img"],
                        m_inv=active_deskew["m_inv"],
                    )
                else:
                    cmd_preview_img = batch_render_text_items(active_img, plan_ops)
            else:
                cmd_preview_img = active_img.copy()
            if has_active_placement:
                eff_ov = _get_effective_cmd_overlay()
                if eff_ov is not None:
                    active_pl = placements[min(int(st.session_state.cmd_placement_idx), len(placements) - 1)]
                    cmd_preview_img = composite_overlay(
                        base_img=cmd_preview_img,
                        overlay_rgba=eff_ov,
                        center_x=int(st.session_state.cmd_place_cx),
                        center_y=int(st.session_state.cmd_place_cy),
                        target_width=int(st.session_state.cmd_place_w),
                        rotation_deg=float(st.session_state.cmd_place_rot),
                        opacity_pct=int(st.session_state.cmd_place_op),
                        blend_mode=str(st.session_state.cmd_place_blend),
                        clean_box=active_pl["box"] if st.session_state.cmd_place_clean else None,
                    )

            enabled_ops = [o for o in plan_ops if o.get("enabled", True)]
            ap_parts = []
            if enabled_ops:
                ap_parts.append(f"{len(enabled_ops)} sửa chữ")
            if has_active_placement:
                ap_parts.append("ghép ảnh")
            ap_label = f"✅ Áp dụng ({' + '.join(ap_parts)}) vào tài liệu"

            ap1, ap2 = st.columns([1.65, 1.0])
            if ap1.button(ap_label, type="primary", width="stretch", disabled=not bool(ap_parts)):
                commit_edit(cmd_preview_img)
                st.success("Đã áp dụng hoàn chỉnh vào tài liệu!")
                st.rerun()
            if ap2.button("🗑️ Hủy xem trước", width="stretch"):
                st.session_state.cmd_plan_ops = []
                st.session_state.cmd_deskew_info = None
                st.session_state.cmd_plan_summary = ""
                st.session_state.cmd_placements = []
                st.session_state.cmd_place_summary = ""
                st.rerun()
            if plan_ops:
                if st.button(
                    "✏️ Chỉnh lại khung trên Canvas",
                    width="stretch",
                    help="Đẩy ngay toàn bộ các ô AI vừa lập kế hoạch sang chế độ Sửa chữ chuẩn xác (Batch) để kéo/chỉnh từng khung trực tiếp.",
                ):
                    _push_plan_ops_to_batch_canvas(plan_ops)
                    st.rerun()
        elif st.session_state.cmd_visual_preview is not None:
            st.divider()
            ap1, ap2 = st.columns(2)
            if ap1.button("✅ Áp dụng kết quả Chỉnh Ảnh", type="primary", width="stretch"):
                commit_edit(st.session_state.cmd_visual_preview)
                st.success("Đã áp dụng lệnh chỉnh ảnh!")
                st.rerun()
            if ap2.button("❌ Hủy xem trước", width="stretch"):
                st.session_state.cmd_visual_preview = None
                st.rerun()

    # --- Left Column Live Visual Output ---
    with cmd_left:
        if cmd_preview_img is not None:
            view_choice = st.radio(
                "Chế độ xem kết quả",
                ["👁️ Bản sau khi sửa", "🌗 Chia đôi Trước/Sau", "🎯 Bản đồ vùng sửa"],
                horizontal=True,
                key="cmd_view_mode",
            )
            if view_choice == "🌗 Chia đôi Trước/Sau":
                sp = st.slider("Kéo so sánh Trước ◀━━▶ Sau", 0, 100, int(st.session_state.cmd_split_pct), key="cmd_sp_sl")
                st.session_state.cmd_split_pct = sp
                st.image(make_split_comparison_image(active_img, cmd_preview_img, split_pct=sp, max_width=1150), width="stretch")
            elif view_choice == "🎯 Bản đồ vùng sửa":
                boxes_map = [
                    {**o, "box": tuple(o.get("orig_box") or o["box"])}
                    for o in st.session_state.cmd_plan_ops
                ]
                if has_active_placement:
                    active_pl = placements[min(int(st.session_state.cmd_placement_idx), len(placements) - 1)]
                    boxes_map.append({"enabled": True, "action": "replace", "text": "IMG", "box": active_pl["box"]})
                st.image(_draw_annotated_boxes(active_img, boxes_map, max_width=1150), width="stretch")
            else:
                st.image(cmd_preview_img, caption="Xem trước bản sau khi sửa / ghép", width="stretch")

            changed_boxes = [
                tuple(o.get("orig_box") or o["box"])
                for o in st.session_state.cmd_plan_ops
                if o.get("enabled", True)
            ]
            if has_active_placement:
                cx_p, cy_p = int(st.session_state.cmd_place_cx), int(st.session_state.cmd_place_cy)
                hw_p = max(40, int(st.session_state.cmd_place_w) // 2)
                changed_boxes.append((max(0, cx_p - hw_p), max(0, cy_p - hw_p), min(img_w, cx_p + hw_p), min(img_h, cy_p + hw_p)))
            if changed_boxes:
                st.markdown("**🔍 Phóng đại cận cảnh vùng thay đổi (Trước → Sau)**")
                zc1, zc2 = st.columns(2)
                zc1.image(_crop_union_with_context(active_img, changed_boxes, pad=44), caption="Trước (Gốc)", width="stretch")
                zc2.image(_crop_union_with_context(cmd_preview_img, changed_boxes, pad=44), caption="Sau (Đã sửa)", width="stretch")

        elif st.session_state.cmd_visual_preview is not None:
            st.markdown("#### 👁️ So sánh Trước / Sau (Lệnh Ảnh trực tiếp)")
            sp = st.slider("Kéo so sánh Trước ◀━━▶ Sau", 0, 100, 50, key="cmd_vis_sp")
            st.image(
                make_split_comparison_image(active_img, st.session_state.cmd_visual_preview, split_pct=sp, max_width=1150),
                width="stretch",
            )
        elif st.session_state.cmd_scanned_regions:
            st.markdown(f"#### 🎯 Bản đồ {len(st.session_state.cmd_scanned_regions)} vùng đã quét (tích chọn ở cột bên phải)")
            scan_map_ops = [{"enabled": True, "action": "replace", "text": r.get("old_text", "x"), "box": r["box"]} for r in st.session_state.cmd_scanned_regions]
            st.image(_draw_annotated_boxes(active_img, scan_map_ops, max_width=1150), width="stretch")
        elif not st.session_state.cmd_draw_roi:
            st.markdown("#### 📄 Tài liệu hiện tại")
            st.image(work_img, width="stretch")


# ===========================================================================
# MODE 1: ✍️ MULTI-BOX BATCH TEXT EDITING (PDF NATIVE + CV EXACT + REALISM)
# ===========================================================================
elif selected_mode == "✍️ Sửa chữ chuẩn xác (Batch)":
    canvas_w, canvas_h, canvas_bg_src = _get_canvas_geometry_and_bg()
    col_left, col_right = st.columns([2.05, 1.05], gap="medium")

    with col_left:
        st.markdown("#### 1️⃣ Khoanh 1 hoặc nhiều vùng chữ (tự động đọc Font/Màu/Baseline)")
        st.caption(
            "Vẽ khung chữ nhật mới trực tiếp lên ảnh, hoặc bật nút **Edit** trên thanh công cụ Canvas để kéo / chỉnh kích thước các khung (kể cả khung chuyển từ Ra lệnh AI)."
        )

        canvas_txt_key = f"canvas_text_{st.session_state.canvas_version}_{st.session_state.current_page}_{focus_box}"
        canvas_txt = render_canvas(
            fill_color="rgba(124, 92, 255, 0.16)",
            stroke_width=2,
            stroke_color="#7C5CFF",
            background_image=canvas_bg_src,
            initial_drawing=st.session_state.get("batch_initial_drawing"),
            update_streamlit=True,
            height=canvas_h,
            width=canvas_w,
            max_display_height=740,
            drawing_mode="rect",
            return_image_data=False,
            display_toolbar=True,
            key=canvas_txt_key,
        )

        drawn_rects = extract_all_rects(
            canvas_txt.json_data,
            canvas_w,
            canvas_h,
            view_w,
            view_h,
            viewport_offset=viewport_offset,
            full_size=(img_w, img_h),
        )

        existing_map: Dict[str, Dict[str, Any]] = dict(st.session_state.batch_boxes)
        manual_entries = {k: v for k, v in existing_map.items() if str(k).startswith("m_")}

        if drawn_rects:
            st.session_state.batch_raw_rects = drawn_rects
            canvas_entries: Dict[str, Dict[str, Any]] = {}
            for idx, rect in enumerate(drawn_rects):
                ckey = f"c_{idx}"
                if ckey in existing_map:
                    entry = dict(existing_map[ckey])
                    box_delta = max(abs(a - b) for a, b in zip(entry["box"], rect))
                    if box_delta > 2:
                        # Box moved/resized -> re-enrich cleanly and bump _rev!
                        refreshed = _new_batch_box_entry(active_img, rect, source="canvas")
                        if entry.get("preserve_text_on_resize") or (entry["text"] and not refreshed["text"]):
                            refreshed["text"] = entry["text"]
                            refreshed["preserve_text_on_resize"] = bool(entry.get("preserve_text_on_resize"))
                        refreshed["_rev"] = int(entry.get("_rev", 0)) + 1
                        entry = refreshed
                    canvas_entries[ckey] = entry
                else:
                    canvas_entries[ckey] = _new_batch_box_entry(active_img, rect, source="canvas")
            st.session_state.batch_boxes = {**canvas_entries, **manual_entries}
        elif st.session_state.batch_raw_rects and canvas_txt.json_data is not None:
            objs = (canvas_txt.json_data or {}).get("objects") or []
            if len(objs) == 0 and st.session_state.get("batch_initial_drawing") is None:
                st.session_state.batch_raw_rects = []
                st.session_state.batch_boxes = manual_entries

        act_c1, act_c2, act_c3 = st.columns([1.15, 1.35, 1.5])
        if act_c1.button("🔄 Cập nhật khung vừa vẽ", width="stretch"):
            st.rerun()

        if act_c2.button("➕ Thêm ô nhập chữ thủ công", width="stretch"):
            st.session_state.manual_box_seq += 1
            m_idx = st.session_state.manual_box_seq
            mkey = f"m_{m_idx}"
            def_w = max(80, min(420, int(view_w * 0.35)))
            def_h = max(36, min(110, int(view_h * 0.1)))
            mx1 = max(0, min(img_w - def_w, viewport_offset[0] + (view_w - def_w) // 2))
            my1 = max(0, min(img_h - def_h, viewport_offset[1] + (view_h - def_h) // 2 + ((m_idx - 1) % 4) * 24))
            mbox = (mx1, my1, min(img_w, mx1 + def_w), min(img_h, my1 + def_h))
            st.session_state.batch_boxes[mkey] = _new_batch_box_entry(active_img, mbox, source="manual")
            st.rerun()

        with act_c3:
            c_cnt = len(drawn_rects)
            m_cnt = len([k for k in st.session_state.batch_boxes if str(k).startswith("m_")])
            if c_cnt > 0 or m_cnt > 0:
                st.caption(f"✅ Đã nhận **{c_cnt}** khung canvas • **{m_cnt}** ô thủ công")
            else:
                st.caption("ℹ️ Vẽ khung tím lên chữ cũ hoặc bấm **➕ Thêm ô thủ công**")

    with col_right:
        batch_map: Dict[str, Dict[str, Any]] = st.session_state.batch_boxes
        n_boxes = len(batch_map)
        st.markdown(f"#### 2️⃣ Danh sách vùng chữ ({n_boxes} ô)")

        if n_boxes == 0:
            st.info(
                "👈 Vẽ **1 hoặc nhiều khung chữ nhật** lên chữ cần sửa bên trái.\n\n"
                "✨ **Mới ở v2.0:**\n"
                "- **PDF gốc:** Tự đọc chuẩn 100% Font, Cỡ, Màu & Baseline ngay khi vẽ khung (0 Token).\n"
                "- **Ảnh/Scan:** Tự đo Màu mực thật & Baseline bằng CV + Gemini Vision OCR.\n"
                "- **Xóa đúng nét chữ:** Bảo toàn vân giấy và đường kẻ bảng!"
            )
        else:
            def _box_sort_key(k: str) -> Tuple[int, int]:
                prefix, num = (k.split("_", 1) + ["0"])[:2]
                return (0 if prefix == "c" else 1, int(num) if num.isdigit() else 0)

            sorted_ids = sorted(batch_map.keys(), key=_box_sort_key)

            ba1, ba2 = st.columns(2)
            if ba1.button(
                f"🔍 AI + CV Nhận diện tất cả ({n_boxes} ô)",
                type="primary",
                width="stretch",
                help="Dùng Gemini Vision đọc chữ/Font + CV đo chuẩn Màu mực, Cỡ chữ & Baseline cho toàn bộ các ô.",
            ):
                prog = st.progress(0.0, text="Đang phân tích các ô bằng Gemini Vision + CV...")
                fb_used = False
                try:
                    for i, bkey in enumerate(sorted_ids):
                        entry = batch_map[bkey]
                        info = analyze_text_region_gemini(
                            api_key=gemini_keys_active,
                            full_img=active_img,
                            box=entry["box"],
                            model=cfg.get("gemini_vision_model", "auto"),
                            backup_cfg=cfg,
                        )
                        _apply_ai_analysis_to_entry(entry, info)
                        if (info.get("_meta") or {}).get("fallback_triggered"):
                            fb_used = True
                        prog.progress((i + 1) / n_boxes, text=f"Đã phân tích xong ô #{i + 1}/{n_boxes}")
                    prog.empty()
                    st.rerun()
                except AIClientError as err:
                    prog.empty()
                    st.error(str(err))

            if ba2.button(
                "🔎 Focus Crop quanh vùng chọn",
                width="stretch",
                disabled=(focus_box is not None),
            ):
                all_b = [batch_map[k]["box"] for k in sorted_ids]
                pad_fc = 140
                fx1 = max(0, min(b[0] for b in all_b) - pad_fc)
                fy1 = max(0, min(b[1] for b in all_b) - pad_fc)
                fx2 = min(img_w, max(b[2] for b in all_b) + pad_fc)
                fy2 = min(img_h, max(b[3] for b in all_b) + pad_fc)
                set_focus_box((fx1, fy1, fx2, fy2))
                st.rerun()

            fonts_list = available_fonts()
            align_opts = ["left", "center", "right"]
            align_labels = {"left": "Trái", "center": "Giữa", "right": "Phải"}

            to_delete_key: Optional[str] = None
            for display_num, bkey in enumerate(sorted_ids, start=1):
                entry = batch_map[bkey]
                rev = int(entry.get("_rev", 0))
                w_sfx = f"{bkey}_r{rev}"
                is_manual = entry.get("source") == "manual" or str(bkey).startswith("m_")
                bx1, by1, bx2, by2 = entry["box"]
                src_badge = (
                    "🎯 PDF gốc"
                    if entry.get("detect_source") == "pdf_native"
                    else ("🤖 AI+CV" if entry.get("detect_source") == "gemini+cv" else "📐 CV Pixel")
                )
                preview_lbl = (
                    (entry["text"].strip().replace("\n", " ")[:20] + "…")
                    if len(entry["text"].strip()) > 20
                    else (entry["text"].strip() or "Chưa nhập chữ")
                )
                expanded_default = (bkey == sorted_ids[-1]) or (n_boxes <= 2)

                with st.expander(f"📌 Ô #{display_num} [{src_badge}] — {preview_lbl}", expanded=expanded_default):
                    if entry.get("pdf_font_raw"):
                        st.caption(f"Font gốc PDF: `{entry['pdf_font_raw']}` → `{entry['font_name']}` • Màu `{entry['text_color_hex']}` • Cỡ `{entry['font_size_px']}px`")

                    head_c1, head_c2, head_c3 = st.columns([1.1, 1.15, 1.15])
                    entry["enabled"] = head_c1.checkbox("Áp dụng", value=entry["enabled"], key=f"b_en_{w_sfx}")

                    if head_c2.button("🔍 AI+CV đọc ô", key=f"b_ocr_{w_sfx}", width="stretch"):
                        with st.spinner(f"Đang phân tích ô #{display_num}..."):
                            try:
                                info = analyze_text_region_gemini(
                                    api_key=gemini_keys_active,
                                    full_img=active_img,
                                    box=entry["box"],
                                    model=cfg.get("gemini_vision_model", "auto"),
                                    backup_cfg=cfg,
                                )
                                _apply_ai_analysis_to_entry(entry, info)
                                st.rerun()
                            except AIClientError as err:
                                st.error(str(err))

                    if head_c3.button("✨ AI xóa nền ô", key=f"b_aiwipe_{w_sfx}", width="stretch", help="Xóa sạch chữ cũ bằng AI mà vẫn giữ nguyên các ô khác!"):
                        box_mask = create_rect_mask(img_w, img_h, entry["box"], expand_px=3)
                        with st.spinner("AI đang xóa chữ cũ..."):
                            try:
                                if gemini_keys_active:
                                    cleaned = inpaint_with_gemini(
                                        api_key=gemini_keys_active,
                                        original_img=active_img,
                                        mask_img=box_mask,
                                        custom_prompt="Erase text inside marked area and restore clean paper texture without damaging table lines.",
                                        model=cfg.get("gemini_image_model", "auto"),
                                    )
                                elif cfg.get("replicate_api_key"):
                                    cleaned = inpaint_with_replicate(
                                        api_key=cfg["replicate_api_key"],
                                        original_img=active_img,
                                        mask_img=box_mask,
                                        model_slug=cfg.get("replicate_inpaint_model", "allenhooo/lama"),
                                    )
                                else:
                                    raise AIClientError("Cần Gemini hoặc Replicate Key để AI xóa nền.")
                                # Keep all remaining boxes intact! Switch only this box to 'none' bg_mode
                                entry["bg_mode_label"] = BG_MODE_OPTIONS[3]
                                entry["_rev"] = rev + 1
                                commit_edit(cleaned, keep_boxes=True)
                                st.rerun()
                            except AIClientError as err:
                                st.error(str(err))

                    if is_manual:
                        mc1, mc2 = st.columns(2)
                        new_x = mc1.slider("Tọa độ X (px)", 0, max(1, img_w - 10), bx1, key=f"b_mx_{w_sfx}")
                        new_y = mc2.slider("Tọa độ Y (px)", 0, max(1, img_h - 10), by1, key=f"b_my_{w_sfx}")
                        mc3, mc4 = st.columns(2)
                        cur_bw = max(12, bx2 - bx1)
                        cur_bh = max(12, by2 - by1)
                        new_w = mc3.slider("Chiều rộng (px)", 12, max(20, img_w - new_x), min(cur_bw, max(20, img_w - new_x)), key=f"b_mw_{w_sfx}")
                        new_h = mc4.slider("Chiều cao (px)", 12, max(20, img_h - new_y), min(cur_bh, max(20, img_h - new_y)), key=f"b_mh_{w_sfx}")
                        entry["box"] = (new_x, new_y, min(img_w, new_x + new_w), min(img_h, new_y + new_h))
                        bx1, by1, bx2, by2 = entry["box"]
                        if st.button("🗑️ Xóa ô thủ công này", key=f"b_del_{w_sfx}", width="stretch"):
                            to_delete_key = bkey

                    st.image(active_img.crop(entry["box"]), width=min(280, max(120, bx2 - bx1)))

                    entry["text"] = st.text_area(
                        "Nội dung chữ mới",
                        value=entry["text"],
                        height=64,
                        key=f"b_txt_{w_sfx}",
                        placeholder="Nhập chữ Tiếng Việt thay thế...",
                    )

                    r1c1, r1c2 = st.columns([1.85, 1.0])
                    cur_f = entry["font_name"] if entry["font_name"] in fonts_list else fonts_list[0]
                    entry["font_name"] = r1c1.selectbox("Font chữ", fonts_list, index=fonts_list.index(cur_f), key=f"b_font_{w_sfx}")
                    st.session_state.default_txt_font = entry["font_name"]

                    cur_al = entry["align"] if entry["align"] in align_opts else "left"
                    entry["align"] = r1c2.selectbox(
                        "Căn lề",
                        align_opts,
                        index=align_opts.index(cur_al),
                        format_func=lambda a: align_labels[a],
                        key=f"b_align_{w_sfx}",
                    )

                    r2c1, r2c2, r2c3, r2c4 = st.columns([1, 1, 1, 1])
                    entry["bold"] = r2c1.checkbox("Đậm (B)", value=entry["bold"], key=f"b_b_{w_sfx}")
                    entry["italic"] = r2c2.checkbox("Nghiêng", value=entry["italic"], key=f"b_i_{w_sfx}")
                    entry["text_color_hex"] = r2c3.color_picker("Màu chữ", value=_safe_hex(entry["text_color_hex"], "#111111"), key=f"b_tc_{w_sfx}")
                    entry["bg_color_hex"] = r2c4.color_picker("Màu nền", value=_safe_hex(entry["bg_color_hex"], "#FFFFFF"), key=f"b_bgc_{w_sfx}")

                    r3c1, r3c2, r3c3 = st.columns(3)
                    entry["use_exact_baseline"] = r3c1.checkbox(
                        "Khớp Baseline",
                        value=bool(entry.get("use_exact_baseline", True)),
                        key=f"b_bl_{w_sfx}",
                        help="Bám chính xác đường chân chữ gốc thay vì căn giữa khung khoanh.",
                    )
                    entry["auto_fit"] = r3c2.checkbox(
                        "Auto-fit co chữ",
                        value=entry["auto_fit"],
                        key=f"b_af_{w_sfx}",
                    )
                    entry["highlight_bg"] = r3c3.checkbox(
                        "Viền nền chữ",
                        value=entry["highlight_bg"],
                        key=f"b_hl_{w_sfx}",
                    )

                    cur_bgm = entry["bg_mode_label"] if entry["bg_mode_label"] in BG_MODE_OPTIONS else BG_MODE_OPTIONS[0]
                    entry["bg_mode_label"] = st.selectbox("Xử lý nền chữ cũ", BG_MODE_OPTIONS, index=BG_MODE_OPTIONS.index(cur_bgm), key=f"b_bgm_{w_sfx}")

                    if entry["highlight_bg"]:
                        hl1, hl2 = st.columns([1, 1.5])
                        entry["highlight_color_hex"] = hl1.color_picker(
                            "Màu viền nền",
                            value=entry.get("highlight_color_hex") or entry["bg_color_hex"],
                            key=f"b_hlc_{w_sfx}",
                        )
                        entry["highlight_pad_px"] = hl2.slider(
                            "Đệm viền nền (px)",
                            0,
                            16,
                            int(entry.get("highlight_pad_px", 3)),
                            key=f"b_hlp_{w_sfx}",
                        )

                    s1, s2 = st.columns(2)
                    entry["font_size_px"] = s1.slider("Cỡ chữ (px)", 6, 260, int(entry["font_size_px"]), key=f"b_sz_{w_sfx}")
                    entry["opacity_pct"] = s2.slider("Độ mờ (%)", 5, 100, int(entry["opacity_pct"]), key=f"b_op_{w_sfx}")

                    s3, s4 = st.columns(2)
                    entry["letter_spacing"] = s3.slider("Giãn chữ (px)", -3.0, 20.0, float(entry["letter_spacing"]), step=0.5, key=f"b_ls_{w_sfx}")
                    entry["line_spacing"] = s4.slider("Giãn dòng (px)", 0, 60, int(entry["line_spacing"]), key=f"b_ln_{w_sfx}")

                    s5, s6, s7 = st.columns(3)
                    entry["rotation_deg"] = s5.slider("Xoay (°)", -180.0, 180.0, float(entry["rotation_deg"]), step=0.5, key=f"b_rot_{w_sfx}")
                    entry["offset_x"] = s6.slider("Dịch X", -200, 200, int(entry["offset_x"]), key=f"b_ox_{w_sfx}")
                    entry["offset_y"] = s7.slider("Dịch Y", -200, 200, int(entry["offset_y"]), key=f"b_oy_{w_sfx}")

                    # Scan realism & ink blend controls
                    with st.expander("🎞️ Tiệp ảnh scan & Hòa trộn mực thật", expanded=False):
                        sr1, sr2 = st.columns([1.2, 1.0])
                        is_mult = sr1.checkbox(
                            "Hòa trộn mực Multiply (lộ vân giấy)",
                            value=(entry.get("ink_blend") == "multiply"),
                            key=f"b_mul_{w_sfx}",
                        )
                        entry["ink_blend"] = "multiply" if is_mult else "normal"
                        if sr2.button("✨ Tự đo độ scan", key=f"b_autoscan_{w_sfx}", width="stretch"):
                            cv_r = analyze_box_typography_cv(
                                active_img,
                                entry["box"],
                                known_text=entry["text"],
                                font_name=entry["font_name"],
                                bold=entry["bold"],
                                italic=entry["italic"],
                            )
                            entry["text_color_hex"] = cv_r["text_color_hex"]
                            entry["bg_color_hex"] = cv_r["bg_color_hex"]
                            entry["font_size_px"] = cv_r["font_size_px"]
                            entry["ink_box"] = cv_r["ink_box"]
                            entry["baseline_y"] = cv_r["baseline_y"]
                            entry["realism_blur"] = cv_r["est_blur"]
                            entry["realism_grain"] = cv_r["est_noise"]
                            entry["ink_blend"] = "multiply" if cv_r["est_noise"] >= 1.5 else "normal"
                            entry["_rev"] = rev + 1
                            st.rerun()

                        sr3, sr4 = st.columns(2)
                        entry["realism_blur"] = sr3.slider(
                            "Làm mềm cạnh (px)",
                            0.0,
                            1.5,
                            float(entry.get("realism_blur", 0.0)),
                            step=0.05,
                            key=f"b_rbl_{w_sfx}",
                        )
                        entry["realism_grain"] = sr4.slider(
                            "Hạt nhiễu giấy",
                            0.0,
                            15.0,
                            float(entry.get("realism_grain", 0.0)),
                            step=0.5,
                            key=f"b_rgr_{w_sfx}",
                        )

            if to_delete_key is not None:
                st.session_state.batch_boxes.pop(to_delete_key, None)
                st.rerun()

            render_specs: List[Dict[str, Any]] = []
            active_boxes_list: List[Tuple[int, int, int, int]] = []
            for bkey in sorted_ids:
                e = batch_map[bkey]
                if e["enabled"]:
                    active_boxes_list.append(e["box"])
                use_bl = bool(e.get("use_exact_baseline", True))
                render_specs.append(
                    {
                        "box": e["box"],
                        "enabled": e["enabled"],
                        "text": e["text"],
                        "font_name": e["font_name"],
                        "font_size_px": e["font_size_px"],
                        "text_color_hex": e["text_color_hex"],
                        "bg_mode": _bg_mode_label_to_key(e["bg_mode_label"]),
                        "bg_color_hex": e["bg_color_hex"],
                        "bold": e["bold"],
                        "italic": e["italic"],
                        "align": e["align"],
                        "opacity_pct": e["opacity_pct"],
                        "rotation_deg": e["rotation_deg"],
                        "offset_x": e["offset_x"],
                        "offset_y": e["offset_y"],
                        "line_spacing": e["line_spacing"],
                        "letter_spacing": e["letter_spacing"],
                        "auto_fit": e["auto_fit"],
                        "highlight_bg": e["highlight_bg"],
                        "highlight_color_hex": e.get("highlight_color_hex") or e["bg_color_hex"],
                        "highlight_pad_px": e.get("highlight_pad_px", 3),
                        "ink_box": e.get("ink_box") if use_bl else None,
                        "baseline_y": e.get("baseline_y") if use_bl else None,
                        "ink_blend": e.get("ink_blend", "normal"),
                        "realism_blur": float(e.get("realism_blur", 0.0)),
                        "realism_grain": float(e.get("realism_grain", 0.0)),
                    }
                )

            preview_batch_img = batch_render_text_items(active_img, render_specs)
            if active_boxes_list:
                st.markdown("**👁️ Xem trước trực tiếp (So sánh cận cảnh)**")
                pv1, pv2 = st.columns(2)
                pv1.image(_crop_union_with_context(active_img, active_boxes_list, pad=36), caption="Trước", width="stretch")
                pv2.image(_crop_union_with_context(preview_batch_img, active_boxes_list, pad=36), caption="Sau", width="stretch")

            enabled_cnt = len(active_boxes_list)
            if st.button(
                f"✅ Áp dụng TẤT CẢ ({enabled_cnt} ô) vào tài liệu",
                type="primary",
                width="stretch",
                disabled=(enabled_cnt == 0),
            ):
                commit_edit(preview_batch_img)
                st.success(f"Đã áp dụng đồng loạt {enabled_cnt} ô chữ!")
                st.rerun()


# ===========================================================================
# MODE 2: 🧹 OBJECT & TEXT REMOVAL (AI INPAINTING + SEAM ALIGNMENT)
# ===========================================================================
elif selected_mode == "🧹 Xóa vật thể (Inpaint)":
    canvas_w, canvas_h, canvas_bg_src = _get_canvas_geometry_and_bg()
    inp_left, inp_right = st.columns([2.15, 1.0], gap="medium")

    with inp_right:
        st.markdown("#### ⚙️ Công cụ tô chọn & Động cơ AI")
        tool_map = {
            "🖌️ Cọ vẽ": "freedraw",
            "⬜ Khung": "rect",
            "⬟ Đa giác": "polygon",
        }
        draw_tool_label = st.radio("Công cụ chọn vùng xóa", list(tool_map.keys()), horizontal=True)
        draw_mode = tool_map[draw_tool_label]

        b1, b2 = st.columns(2)
        brush_size = b1.slider("Kích thước cọ (px)", 4, 100, 26, disabled=(draw_mode != "freedraw"))
        dilate_px = b2.slider("Mở rộng viền mask", 0, 25, 6)
        feather_px = st.slider("Làm mềm viền hòa trộn (px)", 0, 18, 5)

        engine_opts = [
            "Gemini AI Inpainting (Tái tạo + tự khớp viền)",
            "Cloudflare Workers AI Inpainting (Miễn phí 10k/ngày)",
            "Replicate AI Inpainting (LaMa / Flux / SDXL)",
            "Cục bộ nhanh (OpenCV Telea — Offline)",
        ]
        default_eng_idx = 0 if gemini_ok else (1 if cloudflare_ok else (2 if replicate_ok else 3))
        inpaint_engine = st.selectbox("Động cơ xử lý", engine_opts, index=default_eng_idx)

        inpaint_prompt = st.text_input(
            "Gợi ý thêm cho AI (tùy chọn)",
            placeholder="VD: Xóa chữ đóng dấu và giữ nguyên đường kẻ bảng biểu...",
        )

    with inp_left:
        st.markdown("#### 1️⃣ Tô lên chữ hoặc vật thể cần xóa")
        st.caption("Tô phủ kín chi tiết cần xóa. Kết hợp Zoom 150–300% hoặc Focus Crop để xóa chính xác.")
        canvas_inp = render_canvas(
            fill_color="rgba(255, 59, 92, 0.45)",
            stroke_width=brush_size if draw_mode == "freedraw" else 2,
            stroke_color="rgba(255, 59, 92, 0.85)",
            background_image=canvas_bg_src,
            update_streamlit=True,
            height=canvas_h,
            width=canvas_w,
            max_display_height=740,
            drawing_mode=draw_mode,
            return_image_data=True,
            display_toolbar=True,
            key=f"canvas_inpaint_{st.session_state.canvas_version}_{st.session_state.current_page}_{focus_box}",
        )

    with inp_right:
        mask_img = extract_mask_from_canvas(
            canvas_inp.image_data,
            img_w,
            img_h,
            dilate_px=dilate_px,
            viewport_box=focus_box,
        )
        has_mask = mask_img is not None

        if st.button(
            "✨ Thực hiện Xóa & Tái tạo nền",
            type="primary",
            width="stretch",
            disabled=not has_mask,
        ):
            with st.spinner("Đang xóa vật thể, căn chỉnh viền ghép và tái tạo nền..."):
                try:
                    if inpaint_engine.startswith("Gemini"):
                        out, meta = inpaint_with_gemini(
                            api_key=gemini_keys_active,
                            original_img=active_img,
                            mask_img=mask_img,
                            custom_prompt=inpaint_prompt,
                            model=cfg.get("gemini_image_model", "auto"),
                            feather_px=feather_px,
                            return_meta=True,
                        )
                        if meta.get("fallback_triggered"):
                            st.info(
                                f"⚡ Đã tự động chuyển sang `{meta.get('used_model')}` (Key #{meta.get('used_key_index')})."
                            )
                    elif inpaint_engine.startswith("Cloudflare"):
                        out = inpaint_with_cloudflare(
                            account_id=cfg.get("cloudflare_account_id", ""),
                            api_token=cfg.get("cloudflare_api_token", ""),
                            original_img=active_img,
                            mask_img=mask_img,
                            custom_prompt=inpaint_prompt,
                            feather_px=feather_px,
                        )
                    elif inpaint_engine.startswith("Replicate"):
                        out = inpaint_with_replicate(
                            api_key=cfg.get("replicate_api_key", ""),
                            original_img=active_img,
                            mask_img=mask_img,
                            model_slug=cfg.get("replicate_inpaint_model", "allenhooo/lama"),
                            custom_prompt=inpaint_prompt,
                            feather_px=feather_px,
                        )
                    else:
                        raw_cv = local_inpaint(active_img, mask_img, method="telea", radius=6)
                        out = blend_inpainted_region(active_img, raw_cv, mask_img, feather_px=feather_px)
                    st.session_state.inpaint_preview = out
                except AIClientError as err:
                    st.error(str(err))

        if not has_mask:
            st.caption("👈 Tô hoặc khoanh vùng cần xóa trên ảnh bên trái để kích hoạt.")

        if st.session_state.inpaint_preview is not None:
            st.markdown("#### 👁️ So sánh Trước / Sau")
            prev_before = active_img.crop(focus_box) if focus_box else active_img
            prev_after = st.session_state.inpaint_preview.crop(focus_box) if focus_box else st.session_state.inpaint_preview
            cmp_a, cmp_b = st.columns(2)
            cmp_a.image(prev_before, caption="Trước khi xóa", width="stretch")
            cmp_b.image(prev_after, caption="Sau khi xóa", width="stretch")

            ap1, ap2 = st.columns(2)
            if ap1.button("✅ Áp dụng kết quả", type="primary", width="stretch"):
                commit_edit(st.session_state.inpaint_preview)
                st.success("Đã áp dụng kết quả xóa vật thể!")
                st.rerun()
            if ap2.button("❌ Hủy xem trước", width="stretch"):
                st.session_state.inpaint_preview = None
                st.rerun()


# ===========================================================================
# MODE 3: 🖼️ IMAGE COMPOSITING, BACKGROUND REMOVAL & ASSETS LIBRARY
# ===========================================================================
elif selected_mode == "🖼️ Ghép & Tách nền":
    canvas_w, canvas_h, canvas_bg_src = _get_canvas_geometry_and_bg()
    comp_left, comp_right = st.columns([2.15, 1.0], gap="medium")

    with comp_left:
        st.markdown("#### 1️⃣ Khoanh / Kéo / Xoay khung đặt Con dấu, Chữ ký, Logo")
        st.caption("Vẽ khung xanh tại vị trí muốn ghép (bật Edit trên thanh canvas để kéo thả hoặc xoay trực tiếp).")
        canvas_comp = render_canvas(
            fill_color="rgba(56, 189, 248, 0.16)",
            stroke_width=2,
            stroke_color="#38BDF8",
            background_image=canvas_bg_src,
            update_streamlit=True,
            height=canvas_h,
            width=canvas_w,
            max_display_height=740,
            drawing_mode="rect",
            return_image_data=False,
            display_toolbar=True,
            key=f"canvas_comp_{st.session_state.canvas_version}_{st.session_state.current_page}_{focus_box}",
        )
        comp_transform = extract_latest_rect_transform(
            canvas_comp.json_data,
            canvas_w,
            canvas_h,
            view_w,
            view_h,
            viewport_offset=viewport_offset,
            full_size=(img_w, img_h),
        )
        if comp_transform is not None and comp_transform != st.session_state.ov_last_transform:
            comp_box, comp_angle = comp_transform
            st.session_state.ov_last_transform = comp_transform
            st.session_state.ov_last_box = comp_box
            st.session_state.ov_cx = (comp_box[0] + comp_box[2]) // 2
            st.session_state.ov_cy = (comp_box[1] + comp_box[3]) // 2
            st.session_state.ov_width = max(24, comp_box[2] - comp_box[0])
            st.session_state.ov_rot = comp_angle

    with comp_right:
        st.markdown("#### 2️⃣ Thư viện mẫu & Tải ảnh phụ")
        saved_list = list_saved_assets()
        with st.expander(f"📁 Thư viện mẫu dùng nhanh ({len(saved_list)} mẫu)", expanded=bool(saved_list)):
            if not saved_list:
                st.caption("Chưa có mẫu nào. Tải con dấu/chữ ký/logo bên dưới, tách nền rồi bấm **Lưu vào Thư viện**!")
            else:
                sel_asset = st.selectbox("Chọn mẫu đã lưu", saved_list, key="sel_saved_asset")
                la1, la2 = st.columns(2)
                if la1.button("📥 Dùng mẫu này", type="primary", width="stretch"):
                    loaded_ov = load_asset(sel_asset)
                    if loaded_ov is not None:
                        st.session_state.ov_file_id = f"asset_{sel_asset}"
                        st.session_state.ov_orig = loaded_ov
                        st.session_state.ov_processed = loaded_ov
                        if st.session_state.ov_last_box is None:
                            st.session_state.ov_cx = viewport_offset[0] + view_w // 2
                            st.session_state.ov_cy = viewport_offset[1] + view_h // 2
                            st.session_state.ov_width = max(60, min(view_w // 3, loaded_ov.width))
                        st.success(f"Đã tải mẫu `{sel_asset}`!")
                if la2.button("🗑️ Xóa mẫu", width="stretch"):
                    if delete_asset(sel_asset):
                        st.rerun()

        ov_upload = st.file_uploader(
            "Hoặc tải ảnh phụ mới (Con dấu, Chữ ký, Logo)",
            type=["png", "jpg", "jpeg", "webp"],
            key="overlay_uploader",
        )
        if ov_upload is not None:
            ov_bytes = ov_upload.getvalue()
            ov_id = f"{ov_upload.name}_{hashlib.md5(ov_bytes).hexdigest()[:10]}"
            if st.session_state.ov_file_id != ov_id:
                st.session_state.ov_file_id = ov_id
                ov_im = Image.open(io.BytesIO(ov_bytes)).convert("RGBA")
                st.session_state.ov_orig = ov_im
                st.session_state.ov_processed = ov_im
                if st.session_state.ov_last_box is None:
                    st.session_state.ov_cx = viewport_offset[0] + view_w // 2
                    st.session_state.ov_cy = viewport_offset[1] + view_h // 2
                    st.session_state.ov_width = max(60, min(view_w // 3, ov_im.width))

        if st.session_state.ov_processed is None:
            st.info("👆 Chọn mẫu từ **Thư viện** hoặc tải lên ảnh con dấu, chữ ký, logo.")
        else:
            rmbg_modes = {
                "Tự động xóa nền giấy (Khử bóng chụp điện thoại — Con dấu/Chữ ký)": "auto_light",
                "Tách theo màu nền viền (Logo nền đơn sắc)": "auto_color",
                "Tách chủ thể ảnh (OpenCV GrabCut)": "grabcut",
                "AI Tách nền chuyên sâu (Replicate RMBG)": "replicate_rmbg",
            }
            rmbg_choice = st.selectbox("Chế độ tách nền", list(rmbg_modes.keys()))
            rmbg_key = rmbg_modes[rmbg_choice]

            r1, r2 = st.columns(2)
            rmbg_sens = r1.slider("Độ nhạy xóa nền", 5, 90, 35, disabled=(rmbg_key in ("grabcut", "replicate_rmbg")))
            rmbg_feather = r2.slider("Làm mịn viền", 0, 6, 1, disabled=(rmbg_key == "replicate_rmbg"))
            auto_trim = st.checkbox("Tự động cắt gọn viền trong suốt thừa", value=True)

            rb_btn1, rb_btn2 = st.columns(2)
            if rb_btn1.button("🪄 Tự động xóa nền", type="primary", width="stretch"):
                with st.spinner("Đang tách nền thông minh..."):
                    try:
                        if rmbg_key == "replicate_rmbg":
                            cutout = remove_bg_with_replicate(
                                api_key=cfg.get("replicate_api_key", ""),
                                img=st.session_state.ov_orig,
                                model_slug=cfg.get("replicate_rembg_model", "lucataco/remove-bg"),
                            )
                        else:
                            cutout = remove_background_smart(
                                st.session_state.ov_orig,
                                mode=rmbg_key,
                                sensitivity=rmbg_sens,
                                feather=rmbg_feather,
                            )
                        if auto_trim:
                            cutout = trim_transparent_borders(cutout)
                        st.session_state.ov_processed = cutout
                        st.success("Đã tách nền sạch đẹp!")
                    except AIClientError as err:
                        st.error(str(err))

            if rb_btn2.button("↩️ Ảnh phụ gốc", width="stretch"):
                st.session_state.ov_processed = st.session_state.ov_orig

            st.image(
                _make_checkerboard_preview(st.session_state.ov_processed, max_side=260),
                caption="Xem trước ảnh phụ (nền caro = trong suốt)",
            )

            sv1, sv2 = st.columns([1.6, 1.0])
            asset_name_in = sv1.text_input("Tên mẫu", placeholder="VD: Con_dau_cty, Chu_ky_GD", label_visibility="collapsed")
            if sv2.button("💾 Lưu Thư viện", width="stretch"):
                saved_stem = save_asset(asset_name_in or "mau_con_dau", st.session_state.ov_processed)
                st.success(f"Đã lưu mẫu `{saved_stem}`!")
                st.rerun()

            with st.expander("🎛️ Tinh chỉnh kích thước, góc xoay, độ mờ & tọa độ X/Y", expanded=True):
                c_a, c_b = st.columns(2)
                ov_w = c_a.slider(
                    "Chiều rộng (px)",
                    16,
                    max(img_w, 400),
                    min(max(16, int(st.session_state.ov_width)), max(img_w, 400)),
                )
                ov_rot = c_b.slider("Xoay góc (°)", -180.0, 180.0, float(st.session_state.ov_rot), step=0.5)

                c_c, c_d = st.columns(2)
                ov_op = c_c.slider("Độ mờ (%)", 5, 100, int(st.session_state.ov_opacity))
                blend_opts = ["Normal (Bình thường)", "Multiply (Hòa trộn mực — thật cho con dấu/chữ ký)"]
                ov_blend = c_d.selectbox(
                    "Hòa trộn",
                    blend_opts,
                    index=blend_opts.index(st.session_state.ov_blend) if st.session_state.ov_blend in blend_opts else 0,
                )

                c_e, c_f = st.columns(2)
                ov_cx = c_e.slider("Tâm X (px)", 0, img_w, min(img_w, max(0, int(st.session_state.ov_cx))))
                ov_cy = c_f.slider("Tâm Y (px)", 0, img_h, min(img_h, max(0, int(st.session_state.ov_cy))))

                st.session_state.ov_width = ov_w
                st.session_state.ov_rot = ov_rot
                st.session_state.ov_opacity = ov_op
                st.session_state.ov_blend = ov_blend
                st.session_state.ov_cx = ov_cx
                st.session_state.ov_cy = ov_cy

                clean_under = False
                if st.session_state.ov_last_box is not None:
                    clean_under = st.checkbox("Xóa sạch vùng đã khoanh bên dưới trước khi ghép", value=False)

            blend_key = "multiply" if "Multiply" in ov_blend else "normal"
            comp_preview = composite_overlay(
                base_img=active_img,
                overlay_rgba=st.session_state.ov_processed,
                center_x=ov_cx,
                center_y=ov_cy,
                target_width=ov_w,
                rotation_deg=ov_rot,
                opacity_pct=ov_op,
                blend_mode=blend_key,
                clean_box=st.session_state.ov_last_box if clean_under else None,
            )

            st.markdown("**👁️ Xem trước ghép ảnh**")
            st.image(comp_preview.crop(focus_box) if focus_box else comp_preview, width="stretch")

            if st.button("✅ Áp dụng ghép ảnh vào tài liệu", type="primary", width="stretch"):
                commit_edit(comp_preview)
                st.session_state.ov_last_box = None
                st.session_state.ov_last_transform = None
                st.success("Đã ghép ảnh thành công!")
                st.rerun()


# ===========================================================================
# MODE 4: 🎨 PRO TOOLS — EYEDROPPER, FAST REDACTION/COVER & SHAPES/ARROWS
# ===========================================================================
elif selected_mode == "🎨 Hút màu & Vẽ hình":
    canvas_w, canvas_h, canvas_bg_src = _get_canvas_geometry_and_bg()
    pro_left, pro_right = st.columns([2.15, 1.0], gap="medium")

    with pro_right:
        st.markdown("#### 🎨 Chọn công cụ Pro")
        pro_tool_opts = {
            "💉 Hút màu (Eyedropper)": ("point", "eyedropper"),
            "⬜ Che nhanh / Tô màu nền (không cần AI)": ("rect", "fill_rect"),
            "🔲 Vẽ khung chữ nhật (Outline)": ("rect", "outline_rect"),
            "📏 Vẽ đường thẳng (Sửa kẻ bảng)": ("line", "line"),
            "➡️ Vẽ mũi tên chỉ dẫn": ("line", "arrow"),
        }
        pro_tool_label = st.radio("Chế độ thao tác", list(pro_tool_opts.keys()))
        pro_canvas_mode, pro_action_mode = pro_tool_opts[pro_tool_label]

    with pro_left:
        if pro_action_mode == "eyedropper":
            st.markdown("#### 1️⃣ Chấm chuột vào bất kỳ điểm nào trên ảnh để hút mã màu")
            pro_stroke_c = "#F59E0B"
            pro_fill_c = "rgba(245, 158, 11, 0.45)"
        elif pro_action_mode == "fill_rect":
            st.markdown("#### 1️⃣ Khoanh 1 hoặc nhiều vùng cần che trắng / tô phủ màu nền")
            pro_stroke_c = "#10B981"
            pro_fill_c = "rgba(16, 185, 129, 0.22)"
        else:
            st.markdown("#### 1️⃣ Vẽ hình chữ nhật, đường thẳng hoặc mũi tên trực tiếp lên tài liệu")
            pro_stroke_c = st.session_state.shape_color
            pro_fill_c = "rgba(0, 0, 0, 0)"

        canvas_pro = render_canvas(
            fill_color=pro_fill_c,
            stroke_width=3 if pro_canvas_mode != "point" else 2,
            stroke_color=pro_stroke_c,
            background_image=canvas_bg_src,
            update_streamlit=True,
            height=canvas_h,
            width=canvas_w,
            max_display_height=740,
            drawing_mode=pro_canvas_mode,
            point_display_radius=5,
            return_image_data=False,
            display_toolbar=True,
            key=f"canvas_pro_{pro_action_mode}_{st.session_state.canvas_version}_{st.session_state.current_page}_{focus_box}",
        )

    with pro_right:
        if pro_action_mode == "eyedropper":
            sample_rad = st.radio("Vùng lấy mẫu", ["Trung bình 3×3 (chống nhiễu)", "Chính xác 1 pixel"], horizontal=True)
            rad_px = 1 if "3×3" in sample_rad else 0

            clicked_pt = extract_latest_point(
                canvas_pro.json_data,
                canvas_w,
                canvas_h,
                view_w,
                view_h,
                viewport_offset=viewport_offset,
                full_size=(img_w, img_h),
            )
            if clicked_pt is not None:
                rgb_s, hex_s = sample_color_at_point(active_img, clicked_pt[0], clicked_pt[1], radius=rad_px)
                st.session_state.picked_pt = clicked_pt
                st.session_state.picked_rgb = rgb_s
                st.session_state.picked_hex = hex_s

            p_hex = st.session_state.picked_hex
            p_rgb = st.session_state.picked_rgb
            pt_info = f"Tọa độ ({st.session_state.picked_pt[0]}, {st.session_state.picked_pt[1]})" if st.session_state.picked_pt else "Chưa chấm điểm"
            st.markdown(
                f"""
                <div class="swatch-box">
                    <span class="swatch-chip" style="background:{p_hex};"></span>
                    <div>
                        <div style="font-weight:700; font-size:1.05rem;">{p_hex}</div>
                        <div style="color:#94A3B8; font-size:0.8rem;">RGB{p_rgb} • {pt_info}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.code(p_hex, language=None)
            ep1, ep2 = st.columns(2)
            if ep1.button("🎨 Dùng cho Tô che / Vẽ hình", width="stretch", type="primary"):
                st.session_state.shape_color = p_hex
                st.success(f"Đã gán màu `{p_hex}` cho Tô che & Vẽ hình!")
            if ep2.button("✍️ Dùng cho Chữ (Batch)", width="stretch"):
                for b_item in st.session_state.batch_boxes.values():
                    b_item["text_color_hex"] = p_hex
                    b_item["_rev"] = int(b_item.get("_rev", 0)) + 1
                st.success(f"Đã đồng bộ màu `{p_hex}` cho các ô chữ đang chọn!")
        else:
            drawn_shapes = extract_shapes_from_canvas(
                canvas_pro.json_data,
                canvas_w,
                canvas_h,
                view_w,
                view_h,
                viewport_offset=viewport_offset,
                full_size=(img_w, img_h),
            )

            auto_match_bg = False
            if pro_action_mode == "fill_rect":
                fill_preset = st.radio(
                    "Màu tô phủ",
                    ["Tự động tiệp màu nền xung quanh", "Tô trắng tinh (#FFFFFF)", "Dùng màu tùy chọn / đã hút"],
                )
                if fill_preset == "Tự động tiệp màu nền xung quanh":
                    auto_match_bg = True
                elif fill_preset == "Tô trắng tinh (#FFFFFF)":
                    st.session_state.shape_color = "#FFFFFF"

            pc1, pc2 = st.columns(2)
            st.session_state.shape_color = pc1.color_picker(
                "Màu sắc",
                value=st.session_state.shape_color,
                disabled=auto_match_bg,
            )
            st.session_state.shape_opacity = pc2.slider("Độ mờ (%)", 10, 100, int(st.session_state.shape_opacity))

            if pro_action_mode != "fill_rect":
                st.session_state.shape_width = st.slider("Độ dày nét vẽ (px)", 1, 24, int(st.session_state.shape_width))

            st.caption(f"Đã vẽ: **{len(drawn_shapes)}** đối tượng")

            if drawn_shapes:
                pro_preview = render_shapes_on_image(
                    img=active_img,
                    shapes=drawn_shapes,
                    mode=pro_action_mode,
                    color_hex=st.session_state.shape_color,
                    auto_match_bg=auto_match_bg,
                    stroke_width=st.session_state.shape_width,
                    opacity_pct=st.session_state.shape_opacity,
                )
                st.markdown("**👁️ Xem trước trực tiếp**")
                st.image(pro_preview.crop(focus_box) if focus_box else pro_preview, width="stretch")

                if st.button(f"✅ Áp dụng {len(drawn_shapes)} đối tượng vào ảnh", type="primary", width="stretch"):
                    commit_edit(pro_preview)
                    st.success("Đã áp dụng lên tài liệu!")
                    st.rerun()
            else:
                st.info("👈 Vẽ trực tiếp trên khung ảnh bên trái để xem trước và áp dụng.")
