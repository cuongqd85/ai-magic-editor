"""AI MAGIC EDITOR — Pro Local & Cloud Streamlit Web App for High-Res Image & PDF Editing."""

from __future__ import annotations

import hashlib
import io
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
from PIL import Image

from core.ai_client import (
    AIClientError,
    analyze_text_region_gemini,
    inpaint_with_gemini,
    inpaint_with_replicate,
    remove_bg_with_replicate,
    test_gemini_keys,
)
from core.assets_store import delete_asset, list_saved_assets, load_asset, save_asset
from core.canvas_compat import render_canvas
from core.config_store import (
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
    get_pdf_page_count,
    load_image_from_bytes,
    render_pdf_page,
)
from core.fonts import available_fonts, map_ai_family_to_font
from core.image_ops import (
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
    rgb_to_hex,
    sample_color_at_point,
    trim_transparent_borders,
)

# ---------------------------------------------------------------------------
# Page Config & Wide Pro Studio Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI MAGIC EDITOR — Pro Studio",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 100% !important;
        padding-top: 0.75rem !important;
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
        "current_page": 0,
        "pages_history": {},
        "pages_redo": {},
        "pages_edited": set(),
        "canvas_version": 0,
        # Workspace Zoom / Focus Crop / Before-After
        "zoom_pct": 100,
        "focus_box": None,         # (vx1, vy1, vx2, vy2) in full image coords or None
        "picking_focus": False,
        "show_compare": False,
        "compare_split": 50,
        "compare_flash_orig": False,
        # Tab 1: Multi-box Batch Text Edit
        "batch_boxes": {},         # key ("c_0" / "m_1") -> dict of box params
        "batch_raw_rects": [],     # latest list of rects from canvas
        "manual_box_seq": 0,       # incrementing id for manual boxes
        "default_txt_font": default_font,
        # Tab 2: Inpaint
        "inpaint_preview": None,
        # Tab 3: Composite & Assets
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
        # Tab 4: Eyedropper & Shapes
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


def get_active_image() -> Optional[Image.Image]:
    if st.session_state.doc_type is None:
        return None
    return _ensure_page_loaded(st.session_state.current_page)


def get_original_image() -> Optional[Image.Image]:
    p = st.session_state.current_page
    hist = st.session_state.pages_history.get(p, [])
    return hist[0] if hist else None


def commit_edit(new_img: Image.Image) -> None:
    p = st.session_state.current_page
    hist = st.session_state.pages_history.setdefault(p, [])
    hist.append(new_img.convert("RGB"))
    if len(hist) > 25:
        del hist[0]
    st.session_state.pages_redo[p] = []
    st.session_state.pages_edited.add(p)
    st.session_state.canvas_version += 1
    st.session_state.inpaint_preview = None
    st.session_state.batch_boxes = {}
    st.session_state.batch_raw_rects = []


def undo_edit() -> None:
    p = st.session_state.current_page
    hist = st.session_state.pages_history.get(p, [])
    if len(hist) > 1:
        top = hist.pop()
        st.session_state.pages_redo.setdefault(p, []).append(top)
        st.session_state.canvas_version += 1
        st.session_state.inpaint_preview = None
        st.session_state.batch_boxes = {}


def redo_edit() -> None:
    p = st.session_state.current_page
    redo = st.session_state.pages_redo.get(p, [])
    if redo:
        nxt = redo.pop()
        st.session_state.pages_history.setdefault(p, []).append(nxt)
        st.session_state.pages_edited.add(p)
        st.session_state.canvas_version += 1
        st.session_state.inpaint_preview = None
        st.session_state.batch_boxes = {}


def reset_page() -> None:
    p = st.session_state.current_page
    hist = st.session_state.pages_history.get(p, [])
    if len(hist) > 1:
        st.session_state.pages_history[p] = [hist[0]]
        st.session_state.pages_redo[p] = []
        st.session_state.pages_edited.discard(p)
        st.session_state.canvas_version += 1
        st.session_state.inpaint_preview = None
        st.session_state.batch_boxes = {}


def set_focus_box(box: Optional[Tuple[int, int, int, int]]) -> None:
    st.session_state.focus_box = box
    st.session_state.picking_focus = False
    st.session_state.canvas_version += 1
    st.session_state.batch_boxes = {}
    st.session_state.batch_raw_rects = []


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


def _new_batch_box_entry(
    img: Image.Image,
    box: Tuple[int, int, int, int],
    source: str = "canvas",
) -> Dict[str, Any]:
    bh = max(1, box[3] - box[1])
    est_bg = rgb_to_hex(estimate_border_color(img, box))
    return {
        "box": box,
        "source": source,
        "enabled": True,
        "text": "",
        "font_name": st.session_state.default_txt_font,
        "font_size_px": max(10, min(220, int(round(bh * 0.62)))),
        "bold": False,
        "italic": False,
        "text_color_hex": "#111111",
        "bg_color_hex": est_bg,
        "align": "left",
        "opacity_pct": 100,
        "rotation_deg": 0.0,
        "offset_x": 0,
        "offset_y": 0,
        "line_spacing": 4,
        "letter_spacing": 0.0,
        "auto_fit": True,
        "highlight_bg": False,
        "highlight_color_hex": est_bg,
        "highlight_pad_px": 3,
        "bg_mode_label": "OpenCV Inpaint nền (giữ vân giấy)",
    }


def _bg_mode_label_to_key(label: str) -> str:
    if "Inpaint" in label:
        return "inpaint"
    if "Fill" in label:
        return "fill"
    return "none"


_init_state()
cfg = st.session_state.config
key_sources = st.session_state.key_sources
on_cloud = is_cloud_environment()

# ---------------------------------------------------------------------------
# Sidebar — API Keys, Document Upload, Page Picker, History & Export
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ✨ AI MAGIC EDITOR")
    env_label = "☁️ Cloud (Streamlit)" if on_cloud else "💻 Local (Windows)"
    st.caption(f"Pro Document & Image Studio • {env_label}")

    active_gemini_keys = normalize_key_list(cfg.get("gemini_api_keys") or cfg.get("gemini_api_key"))
    with st.expander("🔑 Token AI / API Key", expanded=not bool(active_gemini_keys or cfg.get("replicate_api_key"))):
        gem_src = key_sources.get("gemini_api_keys", key_sources.get("gemini_api_key", "none"))
        rep_src = key_sources.get("replicate_api_key", "none")

        if gem_src == "secrets":
            st.caption(
                f"☁️ **Gemini API Keys ({len(active_gemini_keys)} Key):** Đang lấy an toàn từ `st.secrets` "
                "(để trống bên dưới để giữ nguyên)."
            )
        elif gem_src == "local":
            st.caption(f"💻 **Gemini API Keys ({len(active_gemini_keys)} Key):** Đã tải từ `config.local.json`.")

        cur_k1 = "" if gem_src == "secrets" else (active_gemini_keys[0] if len(active_gemini_keys) >= 1 else "")
        cur_k2 = "" if gem_src == "secrets" else (active_gemini_keys[1] if len(active_gemini_keys) >= 2 else "")

        gemini_key_1 = st.text_input(
            "Gemini API Key 1 (Chính)",
            value=cur_k1,
            type="password",
            placeholder="Đang dùng từ Secrets (nhập để ghi đè)" if gem_src == "secrets" else "AQ.... hoặc AIzaSy...",
            help="Hỗ trợ cả Google AI Studio Key mới (AQ.) và Key cũ (AIza...).",
        )
        gemini_key_2 = st.text_input(
            "Gemini API Key 2 (Dự phòng tự động)",
            value=cur_k2,
            type="password",
            placeholder="Đang dùng từ Secrets (tùy chọn)" if gem_src == "secrets" else "AQ.... (tự chuyển khi Key 1 bị 429)",
            help="Tự động chuyển sang Key 2 nếu Key 1 hết hạn mức (429) hoặc lỗi mạng.",
        )

        if rep_src == "secrets":
            st.caption("☁️ **Replicate API Key:** Đang lấy an toàn từ `st.secrets`.")
        replicate_key_in = st.text_input(
            "Replicate API Key (tùy chọn)",
            value="" if rep_src == "secrets" else cfg.get("replicate_api_key", ""),
            type="password",
            placeholder="Đang dùng từ Secrets" if rep_src == "secrets" else "r8_...",
        )

        st.markdown("**Cấu hình Model AI**")
        gemini_vision_models = [
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.6-flash",
            "gemini-3.1-flash-lite",
            "gemini-2.5-flash",
        ]
        cur_gv = cfg.get("gemini_vision_model", "gemini-3.5-flash")
        if cur_gv not in gemini_vision_models:
            gemini_vision_models.insert(0, cur_gv)
        gv_model = st.selectbox("Gemini Nhận diện chữ", gemini_vision_models, index=gemini_vision_models.index(cur_gv))

        gemini_img_models = [
            "gemini-3.1-flash-image",
            "gemini-3.1-flash-lite-image",
            "gemini-3-pro-image",
            "gemini-2.5-flash-image",
        ]
        cur_gi = cfg.get("gemini_image_model", "gemini-3.1-flash-image")
        if cur_gi not in gemini_img_models:
            gemini_img_models.insert(0, cur_gi)
        gi_model = st.selectbox("Gemini Xóa vật thể (Image)", gemini_img_models, index=gemini_img_models.index(cur_gi))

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
            new_cfg = {
                "gemini_api_keys": eff_keys,
                "gemini_api_key": eff_keys[0] if eff_keys else "",
                "replicate_api_key": eff_replicate,
                "gemini_vision_model": gv_model,
                "gemini_image_model": gi_model,
                "replicate_inpaint_model": rep_inpaint_model.strip() or "allenhooo/lama",
                "replicate_rembg_model": rep_rembg_model.strip() or "lucataco/remove-bg",
                "pdf_dpi": st.session_state.pdf_dpi,
            }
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
                with st.spinner(f"Đang kiểm tra {len(keys_to_test)} Gemini Key với `{gv_model}`..."):
                    for res in test_gemini_keys(keys_to_test, model=gv_model):
                        if res["ok"]:
                            st.success(f"Key {res['index']} (`{res['masked']}`): {res['detail']}")
                        else:
                            st.error(f"Key {res['index']} (`{res['masked']}`): {res['detail']}")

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
        help="300 DPI cho chất lượng in ấn sắc nét (~3300×2550 px cho trang A4/Letter).",
    )
    if dpi_choice != st.session_state.pdf_dpi:
        st.session_state.pdf_dpi = dpi_choice

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        file_hash = hashlib.md5(raw_bytes).hexdigest()[:12]
        doc_key = f"{uploaded.name}_{file_hash}_{st.session_state.pdf_dpi}"
        if st.session_state.doc_id != doc_key:
            st.session_state.doc_id = doc_key
            st.session_state.doc_name = uploaded.name.rsplit(".", 1)[0]
            st.session_state.pages_history = {}
            st.session_state.pages_redo = {}
            st.session_state.pages_edited = set()
            st.session_state.current_page = 0
            st.session_state.canvas_version += 1
            st.session_state.inpaint_preview = None
            st.session_state.batch_boxes = {}
            st.session_state.batch_raw_rects = []
            st.session_state.focus_box = None
            st.session_state.picking_focus = False
            st.session_state.show_compare = False
            st.session_state.ov_last_box = None
            st.session_state.ov_last_transform = None

            if uploaded.name.lower().endswith(".pdf"):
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
            st.session_state.batch_boxes = {}
            st.session_state.batch_raw_rects = []
            st.session_state.focus_box = None
            _ensure_page_loaded(st.session_state.current_page)
            st.rerun()
        if st.session_state.pages_edited:
            edited_str = ", ".join(str(p + 1) for p in sorted(st.session_state.pages_edited))
            st.caption(f"📝 Trang đã chỉnh sửa: {edited_str}")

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
        # Cache encoded PNG/PDF bytes per active image identity so canvas interactions stay instant!
        export_sig = (
            st.session_state.doc_id,
            p_idx,
            id(active_img_sb),
            tuple(sorted((k, id(st.session_state.pages_history[k][-1])) for k in st.session_state.pages_edited if k in st.session_state.pages_history and st.session_state.pages_history[k])),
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
replicate_ok = bool(cfg.get("replicate_api_key"))
gemini_badge_text = (
    f"✅ Gemini API ({len(gemini_keys_active)} Keys — Tự động dự phòng)"
    if len(gemini_keys_active) > 1
    else ("✅ Gemini API sẵn sàng" if gemini_ok else "⚠️ Chưa nhập Gemini Key")
)
badges_html = (
    f'<span class="status-pill {"pill-ok" if gemini_ok else "pill-warn"}">{gemini_badge_text}</span>'
    f'<span class="status-pill {"pill-ok" if replicate_ok else "pill-warn"}">'
    f'{"✅ Replicate API sẵn sàng" if replicate_ok else "ℹ️ Replicate Key (tùy chọn)"}</span>'
)

st.markdown(
    f"""
    <div class="hero-banner">
        <div>
            <p class="hero-title">✨ AI MAGIC EDITOR — PRO STUDIO</p>
            <p class="hero-sub">Zoom 50–300% &amp; Focus Crop • Sửa chữ hàng loạt (Batch) • AI Inpainting • Hút màu/Che phủ/Vẽ hình • Thư viện Con dấu/Chữ ký</p>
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
            <h3>🚀 Bắt đầu chỉnh sửa tài liệu &amp; biểu mẫu chuyên nghiệp</h3>
            <p style="color:#94A3B8; max-width: 720px; margin: 0 auto 12px auto;">
                Tải lên file <b>Ảnh (PNG, JPG, WEBP)</b> hoặc <b>PDF độ phân giải cao (3300×2550 px, nhiều trang)</b> ở thanh bên trái.<br/>
                Hỗ trợ phóng to 50–300%, Kính lúp Focus Crop từng milimet, Sửa hàng loạt nhiều ô bảng biểu và Thư viện mẫu dùng nhanh.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.info("**1. ✍️ Sửa chữ & Hàng loạt**\n\nKhoanh 1 hoặc 5–10 ô bảng biểu cùng lúc → AI nhận diện Font/Size/Hex → Tự động co chữ vừa ô, viền nền giữ đường kẻ bảng.")
    c2.info("**2. 🧹 Xóa Vật thể & Chữ**\n\nCọ vẽ / Khung / Đa giác + Focus Crop chi tiết → AI Inpainting hoặc OpenCV cục bộ tái tạo nền gốc 100% sắc nét.")
    c3.info("**3. 🖼️ Ghép & Thư viện mẫu**\n\nTách nền con dấu/chữ ký/logo 1 click, lưu vào Thư viện `saved_assets/` dùng lại nhiều lần, hòa trộn Multiply tự nhiên.")
    c4.info("**4. 🎨 Hút màu & Che phủ**\n\nChấm hút mã màu bất kỳ (Eyedropper), tô trắng/che nhanh ô bảng biểu sai, vẽ đường thẳng, khung viền & mũi tên.")
    st.stop()


img_w, img_h = active_img.size

# ---------------------------------------------------------------------------
# Pro Workspace Toolbar: Zoom (50-300%), Focus Crop, Before/After & Clear
# ---------------------------------------------------------------------------
doc_badge = (
    f"📄 PDF Trang {st.session_state.current_page + 1}/{st.session_state.pdf_page_count}"
    if st.session_state.doc_type == "pdf"
    else "🖼️ Ảnh"
)

tb1, tb2, tb3, tb4, tb5, tb6, tb7, tb8 = st.columns([2.2, 0.7, 0.65, 0.65, 0.65, 1.35, 1.25, 1.0])
with tb1:
    st.caption(f"{doc_badge} • **{img_w}×{img_h} px** • `{st.session_state.doc_name}`")
with tb2:
    if st.button("Vừa khung", width="stretch", help="Đặt Zoom về vừa màn hình (100%)"):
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
        lbl_fc = "❌ Hủy chọn Focus" if st.session_state.picking_focus else "🔍 Kính lúp (Focus Crop)"
        if st.button(lbl_fc, width="stretch", type="primary" if st.session_state.picking_focus else "secondary"):
            st.session_state.picking_focus = not st.session_state.picking_focus
            st.rerun()
with tb7:
    has_changes = orig_img is not None and len(st.session_state.pages_history.get(st.session_state.current_page, [])) > 1
    if st.button(
        "🌗 Đóng So sánh" if st.session_state.show_compare else "🌗 So sánh Trước/Sau",
        width="stretch",
        disabled=not has_changes,
        help="Đối chiếu bản đã sửa với bản gốc bằng thanh kéo chia đôi.",
    ):
        st.session_state.show_compare = not st.session_state.show_compare
        st.rerun()
with tb8:
    if st.button("🧹 Xóa nét vẽ", width="stretch"):
        st.session_state.canvas_version += 1
        st.session_state.batch_boxes = {}
        st.session_state.batch_raw_rects = []
        st.rerun()

z_col1, z_col2 = st.columns([2.15, 1.0])
with z_col1:
    zoom_slider = st.slider(
        "🔎 Mức phóng to (Zoom % — hỗ trợ cuộn ngang/dọc mượt mà trên ảnh độ phân giải cao)",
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
                "Kéo thanh chia đôi màn hình Trước (Gốc) ◀━━▶ Sau (Đã sửa)",
                min_value=0,
                max_value=100,
                value=int(st.session_state.compare_split),
            )
            st.session_state.compare_split = split_val
        with cc2:
            flash_mode = st.radio(
                "Chế độ đối chiếu nhanh",
                ["Thanh kéo chia đôi", "Xem nhanh Bản gốc", "Xem nhanh Bản đã sửa"],
                horizontal=True,
            )
        with cc3:
            if st.button("✖️ Đóng đối chiếu", width="stretch"):
                st.session_state.show_compare = False
                st.rerun()

        cmp_orig = orig_img.crop(st.session_state.focus_box) if st.session_state.focus_box else orig_img
        cmp_curr = active_img.crop(st.session_state.focus_box) if st.session_state.focus_box else active_img
        if flash_mode == "Xem nhanh Bản gốc":
            st.image(cmp_orig, caption="Bản gốc ban đầu", width="stretch")
        elif flash_mode == "Xem nhanh Bản đã sửa":
            st.image(cmp_curr, caption="Bản đã chỉnh sửa hiện tại", width="stretch")
        else:
            split_img = make_split_comparison_image(cmp_orig, cmp_curr, split_pct=split_val, max_width=1350)
            st.image(split_img, width="stretch")

# --- Optional Interactive Focus Crop Picker ---
if st.session_state.picking_focus:
    with st.container(border=True):
        st.markdown("#### 🔍 Kính lúp / Cắt vùng làm việc chi tiết (Focus Crop)")
        st.caption(
            "Khoanh 1 vùng nhỏ trên trang giấy (ví dụ một góc bảng biểu) → vùng đó sẽ được phóng đại toàn khung hình "
            "để bạn sửa chi tiết từng milimet, sau đó tự động ghép trả đúng tọa độ lên trang gốc."
        )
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
            (<b>{vx2 - vx1}×{vy2 - vy1} px</b> trích từ trang gốc <b>{img_w}×{img_h} px</b>) —
            Mọi thao tác sửa/xóa/ghép sẽ tự động ghép chuẩn xác từng pixel về trang gốc!
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    work_img = active_img
    viewport_offset = (0, 0)

view_w, view_h = work_img.size
# Large 68-70% workspace base dimensions scaled smoothly by Zoom (50% - 300%)
canvas_w, canvas_h = compute_canvas_size(
    view_w,
    view_h,
    max_width=1060,
    max_height=760,
    zoom_pct=int(st.session_state.zoom_pct),
)

# Pre-encode display-sized JPEG data URL for st_canvas background (10x faster sync on 3300x2550 pages;
# all edits & exports still run at 100% lossless full resolution on `active_img`!)
_bg_sig = (id(active_img), focus_box, canvas_w, canvas_h)
if st.session_state.get("_canvas_bg_sig") != _bg_sig:
    import base64 as _b64

    _disp_img = (
        work_img.resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)
        if (view_w != canvas_w or view_h != canvas_h)
        else work_img
    )
    _jbuf = io.BytesIO()
    _disp_img.convert("RGB").save(_jbuf, format="JPEG", quality=92)
    st.session_state._canvas_bg_url = "data:image/jpeg;base64," + _b64.b64encode(_jbuf.getvalue()).decode("ascii")
    st.session_state._canvas_bg_sig = _bg_sig
canvas_bg_src = st.session_state._canvas_bg_url

# ---------------------------------------------------------------------------
# 4 Professional Operating Tabs
# ---------------------------------------------------------------------------
tab_text, tab_inpaint, tab_comp, tab_pro = st.tabs(
    [
        "✍️ Sửa chữ & Hàng loạt (Batch)",
        "🧹 Xóa Vật thể & Chữ (Inpainting)",
        "🖼️ Ghép ảnh, Tách nền & Thư viện",
        "🎨 Hút màu, Che phủ & Vẽ hình",
    ]
)


# ===========================================================================
# TAB 1: MULTI-BOX BATCH TEXT EDITING & ADVANCED TYPOGRAPHY
# ===========================================================================
with tab_text:
    col_left, col_right = st.columns([2.15, 1.0], gap="medium")

    with col_left:
        st.markdown("#### 1️⃣ Khoanh 1 hoặc nhiều vùng chữ (hỗ trợ sửa 5–10 ô bảng biểu cùng lúc)")
        st.caption(
            "Kéo chuột vẽ liên tiếp nhiều khung chữ nhật trên các ô muốn sửa. "
            "Bật nút Edit trên thanh công cụ canvas để di chuyển/chỉnh lại khung; cuộn ngang/dọc khi Zoom > 100%."
        )
        canvas_txt_key = f"canvas_text_{st.session_state.canvas_version}_{st.session_state.current_page}_{focus_box}"
        canvas_txt = render_canvas(
            fill_color="rgba(124, 92, 255, 0.16)",
            stroke_width=2,
            stroke_color="#7C5CFF",
            background_image=canvas_bg_src,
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

        # Synchronize canvas rectangles ("c_*") while preserving manual boxes ("m_*")
        existing_map: Dict[str, Dict[str, Any]] = dict(st.session_state.batch_boxes)
        manual_entries = {k: v for k, v in existing_map.items() if str(k).startswith("m_")}

        if drawn_rects:
            st.session_state.batch_raw_rects = drawn_rects
            canvas_entries: Dict[str, Dict[str, Any]] = {}
            for idx, rect in enumerate(drawn_rects):
                ckey = f"c_{idx}"
                if ckey in existing_map:
                    entry = dict(existing_map[ckey])
                    if entry["box"] != rect:
                        entry["box"] = rect
                        bh_new = max(1, rect[3] - rect[1])
                        if not entry["text"]:
                            entry["font_size_px"] = max(10, min(220, int(round(bh_new * 0.62))))
                            est_bg = rgb_to_hex(estimate_border_color(active_img, rect))
                            entry["bg_color_hex"] = est_bg
                            entry["highlight_color_hex"] = est_bg
                    canvas_entries[ckey] = entry
                else:
                    canvas_entries[ckey] = _new_batch_box_entry(active_img, rect, source="canvas")
            st.session_state.batch_boxes = {**canvas_entries, **manual_entries}
        elif st.session_state.batch_raw_rects and canvas_txt.json_data is not None:
            objs = (canvas_txt.json_data or {}).get("objects") or []
            if len(objs) == 0:
                st.session_state.batch_raw_rects = []
                st.session_state.batch_boxes = manual_entries

        # Action bar right below Tab 1 canvas: force sync + zero-stuck manual text box creator
        act_c1, act_c2, act_c3 = st.columns([1.15, 1.35, 1.5])
        if act_c1.button(
            "🔄 Cập nhật khung vừa vẽ",
            width="stretch",
            help="Ép đồng bộ ngay toàn bộ khung chữ nhật vừa vẽ trên canvas sang cột bên phải.",
        ):
            st.rerun()

        if act_c2.button(
            "➕ Thêm ô nhập chữ thủ công",
            width="stretch",
            type="secondary",
            help="Tạo ngay một ô nhập chữ mới bên cột phải kèm thanh trượt chỉnh tọa độ X, Y, Rộng, Cao.",
        ):
            st.session_state.manual_box_seq += 1
            m_idx = st.session_state.manual_box_seq
            mkey = f"m_{m_idx}"
            # Place comfortably near center of current view (or Focus Crop)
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
                st.caption(f"✅ Đã nhận **{c_cnt}** khung từ canvas • **{m_cnt}** ô thủ công")
            else:
                st.caption("ℹ️ Vẽ khung tím trên ảnh hoặc bấm **➕ Thêm ô nhập chữ thủ công**")

    with col_right:
        batch_map: Dict[str, Dict[str, Any]] = st.session_state.batch_boxes
        n_boxes = len(batch_map)
        st.markdown(f"#### 2️⃣ Danh sách vùng chữ ({n_boxes} ô)")

        if n_boxes == 0:
            st.info(
                "👈 Vẽ **1 hoặc nhiều khung chữ nhật** lên ảnh bên trái, hoặc bấm **➕ Thêm ô nhập chữ thủ công**.\n\n"
                "💡 *Mẹo xử lý bảng biểu 3300×2550 px:* Bấm **150% / 200%** hoặc **🔍 Kính lúp (Focus Crop)** "
                "để soi rõ từng ô nhỏ, rồi vẽ nhiều khung để sửa hàng loạt chỉ trong 1 lần bấm!"
            )
        else:
            def _box_sort_key(k: str) -> Tuple[int, int]:
                prefix, num = (k.split("_", 1) + ["0"])[:2]
                return (0 if prefix == "c" else 1, int(num) if num.isdigit() else 0)

            sorted_ids = sorted(batch_map.keys(), key=_box_sort_key)

            # Batch top actions
            ba1, ba2 = st.columns(2)
            if ba1.button(
                f"🔍 AI Nhận diện tất cả ({n_boxes} ô)",
                type="primary",
                width="stretch",
                help="Dùng Gemini Vision tự động đọc chữ cũ, đoán Font, Size (px) & Màu sắc cho toàn bộ các ô đã khoanh.",
            ):
                prog = st.progress(0.0, text="Đang phân tích các ô bằng Gemini Vision...")
                fb_used = False
                try:
                    for i, bkey in enumerate(sorted_ids):
                        entry = batch_map[bkey]
                        info = analyze_text_region_gemini(
                            api_key=gemini_keys_active,
                            full_img=active_img,
                            box=entry["box"],
                            model=cfg.get("gemini_vision_model", "gemini-3.5-flash"),
                        )
                        entry["text"] = info["text"]
                        entry["font_name"] = map_ai_family_to_font(info["font_family"])
                        entry["font_size_px"] = info["font_size_px"]
                        entry["bold"] = info["bold"]
                        entry["italic"] = info["italic"]
                        entry["text_color_hex"] = info["text_color_hex"]
                        entry["bg_color_hex"] = info["bg_color_hex"]
                        entry["highlight_color_hex"] = info["bg_color_hex"]
                        entry["align"] = info["alignment"]
                        entry["rotation_deg"] = info["rotation_deg"]
                        if (info.get("_meta") or {}).get("fallback_triggered"):
                            fb_used = True
                        prog.progress((i + 1) / n_boxes, text=f"Đã phân tích xong ô #{i + 1}/{n_boxes}")
                    prog.empty()
                    extra = " (⚡ Tự động dùng Key dự phòng)" if fb_used else ""
                    st.success(f"Đã nhận diện xong {n_boxes} ô{extra}!")
                except AIClientError as err:
                    prog.empty()
                    st.error(str(err))

            if ba2.button(
                "🔎 Focus Crop quanh vùng chọn",
                width="stretch",
                disabled=(focus_box is not None),
                help="Phóng đại khu vực chứa các khung đang chọn lên toàn màn hình.",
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
            bg_mode_opts = [
                "OpenCV Inpaint nền (giữ vân giấy)",
                "Tô màu nền (Fill)",
                "Không xóa nền (dùng kèm Viền nền giữ kẻ bảng)",
            ]
            align_opts = ["left", "center", "right"]
            align_labels = {"left": "Trái", "center": "Giữa", "right": "Phải"}

            # Per-box cards
            to_delete_key: Optional[str] = None
            for display_num, bkey in enumerate(sorted_ids, start=1):
                entry = batch_map[bkey]
                is_manual = entry.get("source") == "manual" or str(bkey).startswith("m_")
                bx1, by1, bx2, by2 = entry["box"]
                tag_src = " [Thủ công]" if is_manual else ""
                preview_lbl = (entry["text"].strip().replace("\n", " ")[:22] + "…") if len(entry["text"].strip()) > 22 else (entry["text"].strip() or "Chưa nhập chữ")
                expanded_default = (bkey == sorted_ids[-1]) or (n_boxes <= 2)

                with st.expander(f"📌 Ô #{display_num}{tag_src} ({bx2 - bx1}×{by2 - by1} px) — {preview_lbl}", expanded=expanded_default):
                    head_c1, head_c2, head_c3 = st.columns([1.2, 1.1, 1.1])
                    entry["enabled"] = head_c1.checkbox("Áp dụng ô này", value=entry["enabled"], key=f"b_en_{bkey}")
                    if head_c2.button("🔍 AI đọc ô", key=f"b_ocr_{bkey}", width="stretch"):
                        with st.spinner(f"Đang phân tích ô #{display_num}..."):
                            try:
                                info = analyze_text_region_gemini(
                                    api_key=gemini_keys_active,
                                    full_img=active_img,
                                    box=entry["box"],
                                    model=cfg.get("gemini_vision_model", "gemini-3.5-flash"),
                                )
                                entry["text"] = info["text"]
                                entry["font_name"] = map_ai_family_to_font(info["font_family"])
                                entry["font_size_px"] = info["font_size_px"]
                                entry["bold"] = info["bold"]
                                entry["italic"] = info["italic"]
                                entry["text_color_hex"] = info["text_color_hex"]
                                entry["bg_color_hex"] = info["bg_color_hex"]
                                entry["highlight_color_hex"] = info["bg_color_hex"]
                                entry["align"] = info["alignment"]
                                entry["rotation_deg"] = info["rotation_deg"]
                                st.rerun()
                            except AIClientError as err:
                                st.error(str(err))

                    if head_c3.button("✨ AI xóa nền ô", key=f"b_aiwipe_{bkey}", width="stretch"):
                        box_mask = create_rect_mask(img_w, img_h, entry["box"], expand_px=3)
                        with st.spinner("AI đang xóa chữ cũ..."):
                            try:
                                if gemini_keys_active:
                                    cleaned = inpaint_with_gemini(
                                        api_key=gemini_keys_active,
                                        original_img=active_img,
                                        mask_img=box_mask,
                                        custom_prompt="Erase text inside marked area and restore clean paper texture without damaging table lines.",
                                        model=cfg.get("gemini_image_model", "gemini-3.1-flash-image"),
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
                                commit_edit(cleaned)
                                st.rerun()
                            except AIClientError as err:
                                st.error(str(err))

                    # Manual coordinate sliders (always shown for manual boxes, optional for canvas boxes)
                    if is_manual:
                        mc1, mc2 = st.columns(2)
                        new_x = mc1.slider("Tọa độ X (px)", 0, max(1, img_w - 10), bx1, key=f"b_mx_{bkey}")
                        new_y = mc2.slider("Tọa độ Y (px)", 0, max(1, img_h - 10), by1, key=f"b_my_{bkey}")
                        mc3, mc4 = st.columns(2)
                        cur_bw = max(12, bx2 - bx1)
                        cur_bh = max(12, by2 - by1)
                        new_w = mc3.slider("Chiều rộng (px)", 12, max(20, img_w - new_x), min(cur_bw, max(20, img_w - new_x)), key=f"b_mw_{bkey}")
                        new_h = mc4.slider("Chiều cao (px)", 12, max(20, img_h - new_y), min(cur_bh, max(20, img_h - new_y)), key=f"b_mh_{bkey}")
                        entry["box"] = (new_x, new_y, min(img_w, new_x + new_w), min(img_h, new_y + new_h))
                        bx1, by1, bx2, by2 = entry["box"]
                        if st.button("🗑️ Xóa ô thủ công này", key=f"b_del_{bkey}", width="stretch"):
                            to_delete_key = bkey

                    st.image(active_img.crop(entry["box"]), width=min(280, max(120, bx2 - bx1)))

                    entry["text"] = st.text_area(
                        "Nội dung chữ mới",
                        value=entry["text"],
                        height=66,
                        key=f"b_txt_{bkey}",
                        placeholder="Nhập chữ Tiếng Việt thay thế...",
                    )

                    r1c1, r1c2 = st.columns([1.8, 1.0])
                    cur_f = entry["font_name"] if entry["font_name"] in fonts_list else fonts_list[0]
                    entry["font_name"] = r1c1.selectbox("Font chữ", fonts_list, index=fonts_list.index(cur_f), key=f"b_font_{bkey}")
                    st.session_state.default_txt_font = entry["font_name"]

                    cur_al = entry["align"] if entry["align"] in align_opts else "left"
                    entry["align"] = r1c2.selectbox(
                        "Căn lề",
                        align_opts,
                        index=align_opts.index(cur_al),
                        format_func=lambda a: align_labels[a],
                        key=f"b_align_{bkey}",
                    )

                    r2c1, r2c2, r2c3, r2c4 = st.columns([1, 1, 1, 1])
                    entry["bold"] = r2c1.checkbox("Đậm (B)", value=entry["bold"], key=f"b_b_{bkey}")
                    entry["italic"] = r2c2.checkbox("Nghiêng", value=entry["italic"], key=f"b_i_{bkey}")
                    entry["text_color_hex"] = r2c3.color_picker("Màu chữ", value=entry["text_color_hex"], key=f"b_tc_{bkey}")
                    entry["bg_color_hex"] = r2c4.color_picker("Màu nền", value=entry["bg_color_hex"], key=f"b_bgc_{bkey}")

                    r3c1, r3c2 = st.columns(2)
                    entry["auto_fit"] = r3c1.checkbox(
                        "Auto-fit vừa khung",
                        value=entry["auto_fit"],
                        key=f"b_af_{bkey}",
                        help="Tự động thu nhỏ cỡ chữ để nằm gọn bên trong khung đã khoanh.",
                    )
                    entry["highlight_bg"] = r3c2.checkbox(
                        "Viền nền chữ (giữ kẻ bảng)",
                        value=entry["highlight_bg"],
                        key=f"b_hl_{bkey}",
                        help="Tô nền gọn chỉ sau con chữ để không làm mất đường kẻ ô bảng biểu.",
                    )

                    cur_bgm = entry["bg_mode_label"] if entry["bg_mode_label"] in bg_mode_opts else bg_mode_opts[0]
                    entry["bg_mode_label"] = st.selectbox("Xử lý nền chữ cũ", bg_mode_opts, index=bg_mode_opts.index(cur_bgm), key=f"b_bgm_{bkey}")

                    if entry["highlight_bg"]:
                        hl1, hl2 = st.columns([1, 1.5])
                        entry["highlight_color_hex"] = hl1.color_picker(
                            "Màu viền nền",
                            value=entry.get("highlight_color_hex") or entry["bg_color_hex"],
                            key=f"b_hlc_{bkey}",
                        )
                        entry["highlight_pad_px"] = hl2.slider(
                            "Đệm viền nền (px)",
                            0,
                            16,
                            int(entry.get("highlight_pad_px", 3)),
                            key=f"b_hlp_{bkey}",
                        )

                    s1, s2 = st.columns(2)
                    entry["font_size_px"] = s1.slider("Cỡ chữ (px)", 8, 240, int(entry["font_size_px"]), key=f"b_sz_{bkey}")
                    entry["opacity_pct"] = s2.slider("Độ mờ (%)", 5, 100, int(entry["opacity_pct"]), key=f"b_op_{bkey}")

                    s3, s4 = st.columns(2)
                    entry["letter_spacing"] = s3.slider(
                        "Giãn cách chữ (px)",
                        -3.0,
                        20.0,
                        float(entry["letter_spacing"]),
                        step=0.5,
                        key=f"b_ls_{bkey}",
                    )
                    entry["line_spacing"] = s4.slider("Giãn dòng (px)", 0, 60, int(entry["line_spacing"]), key=f"b_ln_{bkey}")

                    s5, s6, s7 = st.columns(3)
                    entry["rotation_deg"] = s5.slider("Xoay (°)", -180.0, 180.0, float(entry["rotation_deg"]), step=0.5, key=f"b_rot_{bkey}")
                    entry["offset_x"] = s6.slider("Dịch X", -200, 200, int(entry["offset_x"]), key=f"b_ox_{bkey}")
                    entry["offset_y"] = s7.slider("Dịch Y", -200, 200, int(entry["offset_y"]), key=f"b_oy_{bkey}")

            if to_delete_key is not None:
                st.session_state.batch_boxes.pop(to_delete_key, None)
                st.rerun()

            # Build unified batch spec & live preview
            render_specs: List[Dict[str, Any]] = []
            active_boxes_list: List[Tuple[int, int, int, int]] = []
            for bkey in sorted_ids:
                e = batch_map[bkey]
                if e["enabled"]:
                    active_boxes_list.append(e["box"])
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
                    }
                )

            preview_batch_img = batch_render_text_items(active_img, render_specs)
            if active_boxes_list:
                st.markdown("**👁️ Xem trước trực tiếp (Toàn bộ các ô đang sửa)**")
                st.image(_crop_union_with_context(preview_batch_img, active_boxes_list, pad=44), width="stretch")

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
# TAB 2: OBJECT & TEXT REMOVAL (AI INPAINTING + FOCUS CROP SUPPORT)
# ===========================================================================
with tab_inpaint:
    inp_left, inp_right = st.columns([2.15, 1.0], gap="medium")

    with inp_right:
        st.markdown("#### ⚙️ Công cụ tô chọn & Động cơ AI")
        tool_map = {
            "🖌️ Cọ vẽ (Brush)": "freedraw",
            "⬜ Khung (Rect)": "rect",
            "⬟ Đa giác": "polygon",
        }
        draw_tool_label = st.radio("Công cụ chọn vùng xóa", list(tool_map.keys()), horizontal=True)
        draw_mode = tool_map[draw_tool_label]

        b1, b2 = st.columns(2)
        brush_size = b1.slider("Kích thước cọ (px)", 4, 100, 26, disabled=(draw_mode != "freedraw"))
        dilate_px = b2.slider("Mở rộng viền mask", 0, 25, 6)
        feather_px = st.slider("Làm mềm viền hòa trộn (px)", 0, 18, 5)

        engine_opts = [
            "Gemini AI Inpainting (Tái tạo thông minh)",
            "Replicate AI Inpainting (LaMa / Flux / SDXL)",
            "Cục bộ nhanh (OpenCV Telea — Miễn phí / Offline)",
        ]
        default_eng_idx = 0 if gemini_ok else (1 if replicate_ok else 2)
        inpaint_engine = st.selectbox("Động cơ xử lý", engine_opts, index=default_eng_idx)

        inpaint_prompt = st.text_input(
            "Gợi ý thêm cho AI (tùy chọn)",
            placeholder="VD: Xóa chữ đóng dấu và giữ nguyên đường kẻ bảng biểu...",
        )

    with inp_left:
        st.markdown("#### 1️⃣ Tô lên chữ hoặc vật thể cần xóa")
        st.caption("Tô màu đỏ phủ kín chi tiết cần xóa. Kết hợp Zoom 150–300% hoặc Focus Crop để xóa chính xác từng milimet.")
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
            with st.spinner("Đang xóa vật thể và tái tạo nền tự nhiên..."):
                try:
                    if inpaint_engine.startswith("Gemini"):
                        out, meta = inpaint_with_gemini(
                            api_key=gemini_keys_active,
                            original_img=active_img,
                            mask_img=mask_img,
                            custom_prompt=inpaint_prompt,
                            model=cfg.get("gemini_image_model", "gemini-3.1-flash-image"),
                            feather_px=feather_px,
                            return_meta=True,
                        )
                        if meta.get("fallback_triggered"):
                            st.info(f"⚡ Đã tự động chuyển sang Gemini Key dự phòng #{meta.get('used_key_index')}.")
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
# TAB 3: IMAGE COMPOSITING, BACKGROUND REMOVAL & ASSETS LIBRARY
# ===========================================================================
with tab_comp:
    comp_left, comp_right = st.columns([2.15, 1.0], gap="medium")

    with comp_left:
        st.markdown("#### 1️⃣ Khoanh / Kéo / Xoay khung đặt Con dấu, Chữ ký, Logo")
        st.caption(
            "Vẽ khung chữ nhật màu xanh tại vị trí muốn ghép (bật nút Edit trên canvas để kéo thả, phóng to hoặc xoay góc trực tiếp)."
        )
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

        # --- Reusable Assets Library (`saved_assets/`) ---
        saved_list = list_saved_assets()
        with st.expander(f"📁 Thư viện mẫu dùng nhanh ({len(saved_list)} mẫu đã lưu)", expanded=bool(saved_list)):
            if not saved_list:
                st.caption("Chưa có mẫu nào. Tải con dấu/chữ ký/logo bên dưới, tách nền rồi bấm **Lưu vào Thư viện** để dùng lại 1 click!")
            else:
                sel_asset = st.selectbox("Chọn mẫu đã lưu (Con dấu / Chữ ký / Logo)", saved_list, key="sel_saved_asset")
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
                        st.info(f"Đã xóa mẫu `{sel_asset}`.")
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
                "Tự động xóa nền trắng/giấy (Con dấu, Chữ ký, Logo)": "auto_light",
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

            # Save processed overlay into Assets Library
            sv1, sv2 = st.columns([1.6, 1.0])
            asset_name_in = sv1.text_input("Tên mẫu để lưu", placeholder="VD: Con_dau_cty, Chu_ky_GD", label_visibility="collapsed")
            if sv2.button("💾 Lưu vào Thư viện", width="stretch"):
                saved_stem = save_asset(asset_name_in or "mau_con_dau", st.session_state.ov_processed)
                st.success(f"Đã lưu mẫu `{saved_stem}` vào `saved_assets/`!")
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
            comp_view_img = comp_preview.crop(focus_box) if focus_box else comp_preview
            st.image(comp_view_img, width="stretch")

            if st.button("✅ Áp dụng ghép ảnh vào tài liệu", type="primary", width="stretch"):
                commit_edit(comp_preview)
                st.session_state.ov_last_box = None
                st.session_state.ov_last_transform = None
                st.success("Đã ghép ảnh thành công!")
                st.rerun()


# ===========================================================================
# TAB 4: PRO TOOLS — EYEDROPPER, FAST REDACTION/COVER & SHAPES/ARROWS
# ===========================================================================
with tab_pro:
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
            st.caption("Mỗi lần click sẽ lấy chính xác mã màu Hex & RGB tại điểm đó (hỗ trợ Zoom & Focus Crop).")
            pro_stroke_c = "#F59E0B"
            pro_fill_c = "rgba(245, 158, 11, 0.45)"
        elif pro_action_mode == "fill_rect":
            st.markdown("#### 1️⃣ Khoanh 1 hoặc nhiều vùng cần che trắng / tô phủ màu nền")
            st.caption("Khoanh nhanh nhiều dòng/ô bảng biểu bị sai để tô trắng hoặc tô tiệp màu giấy ngay lập tức — không tốn Token AI.")
            pro_stroke_c = "#10B981"
            pro_fill_c = "rgba(16, 185, 129, 0.22)"
        else:
            st.markdown("#### 1️⃣ Vẽ hình chữ nhật, đường thẳng hoặc mũi tên trực tiếp lên tài liệu")
            st.caption("Kéo chuột để vẽ nhiều nét/khung liên tiếp, sau đó tinh chỉnh độ dày, màu sắc và bấm Áp dụng.")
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
            sample_rad = st.radio("Vùng lấy mẫu", ["Trung bình 3×3 (chống nhiễu ảnh scan)", "Chính xác 1 pixel"], horizontal=True)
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
                st.success(f"Đã gán màu `{p_hex}` cho công cụ Tô che & Vẽ hình!")
            if ep2.button("✍️ Dùng cho Chữ (Tab 1)", width="stretch"):
                for b_item in st.session_state.batch_boxes.values():
                    b_item["text_color_hex"] = p_hex
                st.success(f"Đã gán màu `{p_hex}` cho các ô chữ đang chọn ở Tab 1!")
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
