"""AI MAGIC EDITOR — Local Streamlit Web App for AI-Powered Image & PDF Editing."""

from __future__ import annotations

import hashlib
import io
from typing import Optional, Tuple

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

from core.ai_client import (
    AIClientError,
    analyze_text_region_gemini,
    inpaint_with_gemini,
    inpaint_with_replicate,
    remove_bg_with_replicate,
    test_gemini_keys,
)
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
    blend_inpainted_region,
    composite_overlay,
    compute_canvas_size,
    create_rect_mask,
    estimate_border_color,
    extract_latest_rect,
    extract_latest_rect_transform,
    extract_mask_from_canvas,
    local_inpaint,
    remove_background_smart,
    render_text_on_image,
    rgb_to_hex,
    trim_transparent_borders,
)

# Canvas wrapper handles both streamlit-drawable-canvas 0.9.x and 0.13+ (Components v2)

# ---------------------------------------------------------------------------
# Page Config & Custom Professional Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI MAGIC EDITOR",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.1rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(135deg, rgba(124,92,255,0.22), rgba(56,189,248,0.14));
        border: 1px solid rgba(124,92,255,0.35);
        border-radius: 14px;
        padding: 14px 20px;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
    }
    .hero-title {
        font-size: 1.45rem;
        font-weight: 800;
        letter-spacing: 0.4px;
        background: linear-gradient(90deg, #C4B5FD, #38BDF8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-sub { color: #94A3B8; font-size: 0.88rem; margin: 2px 0 0 0; }
    .status-pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .pill-ok { background: rgba(34,197,94,0.18); color: #86EFAC; border: 1px solid rgba(34,197,94,0.4); }
    .pill-warn { background: rgba(245,158,11,0.16); color: #FCD34D; border: 1px solid rgba(245,158,11,0.35); }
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
    defaults = {
        "doc_id": None,
        "doc_name": "edited_document",
        "doc_type": None,  # "image" | "pdf"
        "pdf_bytes": None,
        "pdf_page_count": 0,
        "pdf_dpi": int(st.session_state.config.get("pdf_dpi", 200)),
        "current_page": 0,
        "pages_history": {},  # page_idx -> list[PIL.Image]
        "pages_redo": {},     # page_idx -> list[PIL.Image]
        "pages_edited": set(),
        "canvas_version": 0,
        # Tab 1: Text Edit state
        "txt_last_box": None,
        "txt_text": "",
        "txt_font": default_font,
        "txt_size": 28,
        "txt_bold": False,
        "txt_italic": False,
        "txt_color": "#111111",
        "txt_bg_color": "#FFFFFF",
        "txt_align": "left",
        "txt_rot": 0.0,
        "txt_opacity": 100,
        "txt_off_x": 0,
        "txt_off_y": 0,
        "txt_line_spacing": 4,
        "txt_bg_mode": "OpenCV Inpaint nền (giữ vân giấy)",
        # Tab 2: Inpaint state
        "inpaint_preview": None,
        # Tab 3: Overlay/Composite state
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


def commit_edit(new_img: Image.Image) -> None:
    p = st.session_state.current_page
    hist = st.session_state.pages_history.setdefault(p, [])
    hist.append(new_img.convert("RGB"))
    # Cap undo stack to 20 states per page to keep RAM tidy
    if len(hist) > 20:
        del hist[0]
    st.session_state.pages_redo[p] = []
    st.session_state.pages_edited.add(p)
    st.session_state.canvas_version += 1
    st.session_state.inpaint_preview = None


def undo_edit() -> None:
    p = st.session_state.current_page
    hist = st.session_state.pages_history.get(p, [])
    if len(hist) > 1:
        top = hist.pop()
        st.session_state.pages_redo.setdefault(p, []).append(top)
        st.session_state.canvas_version += 1
        st.session_state.inpaint_preview = None


def redo_edit() -> None:
    p = st.session_state.current_page
    redo = st.session_state.pages_redo.get(p, [])
    if redo:
        nxt = redo.pop()
        st.session_state.pages_history.setdefault(p, []).append(nxt)
        st.session_state.pages_edited.add(p)
        st.session_state.canvas_version += 1
        st.session_state.inpaint_preview = None


def reset_page() -> None:
    p = st.session_state.current_page
    hist = st.session_state.pages_history.get(p, [])
    if len(hist) > 1:
        st.session_state.pages_history[p] = [hist[0]]
        st.session_state.pages_redo[p] = []
        st.session_state.pages_edited.discard(p)
        st.session_state.canvas_version += 1
        st.session_state.inpaint_preview = None


def _make_checkerboard_preview(rgba_img: Image.Image, max_side: int = 340) -> Image.Image:
    """Render an RGBA image on a subtle dark checkerboard so transparency is clearly visible."""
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


def _crop_with_context(img: Image.Image, box: Tuple[int, int, int, int], pad: int = 40) -> Image.Image:
    x1, y1, x2, y2 = box
    return img.crop(
        (
            max(0, x1 - pad),
            max(0, y1 - pad),
            min(img.width, x2 + pad),
            min(img.height, y2 + pad),
        )
    )


_init_state()
cfg = st.session_state.config
key_sources = st.session_state.key_sources
on_cloud = is_cloud_environment()

# ---------------------------------------------------------------------------
# Sidebar — API Keys, Document Upload, Page Picker, History & Export
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ✨ AI MAGIC EDITOR")
    env_label = "☁️ Chế độ Cloud (Streamlit)" if on_cloud else "💻 Chế độ Local (Windows)"
    st.caption(f"Studio chỉnh sửa Ảnh & PDF thông minh • {env_label}")

    # --- 1. API Key Configuration (st.secrets -> config.local.json -> UI session) ---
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
            st.caption(f"💻 **Gemini API Keys ({len(active_gemini_keys)} Key):** Đã tải từ `config.local.json` (hỗ trợ `AQ.` & `AIza...`).")

        cur_k1 = "" if gem_src == "secrets" else (active_gemini_keys[0] if len(active_gemini_keys) >= 1 else "")
        cur_k2 = "" if gem_src == "secrets" else (active_gemini_keys[1] if len(active_gemini_keys) >= 2 else "")

        gemini_key_1 = st.text_input(
            "Gemini API Key 1 (Chính)",
            value=cur_k1,
            type="password",
            placeholder="Đang dùng từ Secrets (nhập để ghi đè)" if gem_src == "secrets" else "AQ.... hoặc AIzaSy...",
            help="Hỗ trợ cả định dạng Google AI Studio mới (AQ.) và định dạng cũ (AIza...).",
        )
        gemini_key_2 = st.text_input(
            "Gemini API Key 2 (Dự phòng tự động)",
            value=cur_k2,
            type="password",
            placeholder="Đang dùng từ Secrets (tùy chọn)" if gem_src == "secrets" else "AQ.... (tự chuyển khi Key 1 bị 429)",
            help="Tự động chuyển sang Key 2 nếu Key 1 hết hạn mức (429 Quota Exceeded) hoặc lỗi kết nối.",
        )

        if rep_src == "secrets":
            st.caption("☁️ **Replicate API Key:** Đang lấy an toàn từ `st.secrets`.")
        replicate_key_in = st.text_input(
            "Replicate API Key (tùy chọn)",
            value="" if rep_src == "secrets" else cfg.get("replicate_api_key", ""),
            type="password",
            placeholder="Đang dùng từ Streamlit Secrets" if rep_src == "secrets" else "r8_...",
            help="Dùng cho AI Inpainting chuyên sâu (LaMa / Flux Fill) và AI Tách nền (RMBG).",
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
            help="VD: allenhooo/lama, black-forest-labs/flux-fill-pro, hoặc owner/model:version",
        )
        rep_rembg_model = st.text_input(
            "Replicate Tách nền Model",
            value=cfg.get("replicate_rembg_model", "lucataco/remove-bg"),
            help="VD: lucataco/remove-bg hoặc bria/remove-background",
        )

        col_save, col_clear = st.columns(2)
        save_label = "💾 Áp dụng Key" if on_cloud else "💾 Lưu cấu hình"
        if col_save.button(save_label, use_container_width=True, type="primary"):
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
                st.success(f"Đã áp dụng {len(eff_keys)} Gemini Key cho phiên này! (Để lưu vĩnh viễn trên Cloud, hãy dán vào Settings → Secrets.)")
            else:
                _, msg = save_config(new_cfg)
                st.success(msg)

        if col_clear.button("🗑️ Xóa Key", use_container_width=True):
            clear_keys()
            reloaded_cfg, reloaded_src = load_config_with_sources()
            st.session_state.config = reloaded_cfg
            st.session_state.key_sources = reloaded_src
            cfg = reloaded_cfg
            st.info("Đã xóa các API Key lưu cục bộ.")
            st.rerun()

        if st.button("🧪 Kiểm tra kết nối Gemini Key", use_container_width=True):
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
        help="DPI càng cao chữ PDF càng sắc nét (khuyên dùng 200 DPI).",
    )
    if dpi_choice != st.session_state.pdf_dpi:
        st.session_state.pdf_dpi = dpi_choice

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        file_hash = hashlib.md5(raw_bytes).hexdigest()[:12]
        doc_key = f"{uploaded.name}_{file_hash}_{st.session_state.pdf_dpi}"
        if st.session_state.doc_id != doc_key:
            st.session_state.doc_id = doc_key
            base_name = uploaded.name.rsplit(".", 1)[0]
            st.session_state.doc_name = base_name
            st.session_state.pages_history = {}
            st.session_state.pages_redo = {}
            st.session_state.pages_edited = set()
            st.session_state.current_page = 0
            st.session_state.canvas_version += 1
            st.session_state.inpaint_preview = None
            st.session_state.txt_last_box = None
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
            st.session_state.txt_last_box = None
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
        if c_u.button("↩️ Hoàn tác", disabled=not can_undo, use_container_width=True):
            undo_edit()
            st.rerun()
        if c_r.button("↪️ Làm lại", disabled=not can_redo, use_container_width=True):
            redo_edit()
            st.rerun()
        if c_rst.button("🔄 Gốc", disabled=not can_undo, use_container_width=True):
            reset_page()
            st.rerun()

        st.divider()
        st.markdown("### 💾 Xuất file thành phẩm")
        png_bytes = export_image_to_png_bytes(active_img_sb)
        page_suffix = f"_trang{p_idx + 1}" if st.session_state.doc_type == "pdf" else ""
        st.download_button(
            "⬇️ Tải Ảnh PNG chất lượng cao",
            data=png_bytes,
            file_name=f"{st.session_state.doc_name}{page_suffix}_edited.png",
            mime="image/png",
            use_container_width=True,
            type="primary",
        )

        if st.session_state.doc_type == "pdf" and st.session_state.pdf_bytes is not None:
            edited_map = {
                idx: st.session_state.pages_history[idx][-1]
                for idx in st.session_state.pages_edited
                if idx in st.session_state.pages_history and st.session_state.pages_history[idx]
            }
            pdf_out = export_edited_pdf_bytes(st.session_state.pdf_bytes, edited_map)
            pdf_label = "⬇️ Tải PDF hoàn chỉnh (đủ trang)"
        else:
            pdf_out = export_image_to_single_page_pdf_bytes(active_img_sb)
            pdf_label = "⬇️ Tải file PDF"

        st.download_button(
            pdf_label,
            data=pdf_out,
            file_name=f"{st.session_state.doc_name}_edited.pdf",
            mime="application/pdf",
            use_container_width=True,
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
    f'<span class="status-pill {"pill-ok" if gemini_ok else "pill-warn"}">'
    f"{gemini_badge_text}</span>"
    f'<span class="status-pill {"pill-ok" if replicate_ok else "pill-warn"}">'
    f'{"✅ Replicate API sẵn sàng" if replicate_ok else "ℹ️ Replicate Key (tùy chọn)"}</span>'
)

st.markdown(
    f"""
    <div class="hero-banner">
        <div>
            <p class="hero-title">✨ AI MAGIC EDITOR</p>
            <p class="hero-sub">Sửa chữ giữ nguyên định dạng • Xóa vật thể & chữ AI Inpainting • Tách nền & Ghép con dấu / chữ ký / ảnh</p>
        </div>
        <div>{badges_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

active_img = get_active_image()

if active_img is None:
    st.markdown(
        """
        <div class="section-card" style="padding: 28px; text-align: center;">
            <h3>🚀 Bắt đầu chỉnh sửa ngay</h3>
            <p style="color:#94A3B8; max-width: 680px; margin: 0 auto 14px auto;">
                Tải lên một file <b>Ảnh (PNG, JPG, WEBP)</b> hoặc <b>PDF nhiều trang</b> ở thanh công cụ bên trái.<br/>
                Nhập <b>Gemini API Key</b> hoặc <b>Replicate API Key</b> và bấm <i>Lưu cấu hình</i> để sử dụng đầy đủ sức mạnh AI.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("**1. ✍️ Sửa & Nhận diện chữ**\n\nKhoanh vùng chữ cũ → AI tự đoán Font, Cỡ chữ (px), Mã màu (Hex) → Gõ chữ mới đè lên chuẩn định dạng.")
    with c2:
        st.info("**2. 🧹 Xóa Vật thể & Chữ (Inpainting)**\n\nDùng cọ vẽ hoặc khung khoanh vùng bất kỳ chữ/vật thể nào → AI xóa sạch & tái tạo nền giấy/ảnh tự nhiên.")
    with c3:
        st.info("**3. 🖼️ Ghép & Tách nền ảnh**\n\nTải con dấu, chữ ký, logo → 1 click tự động xóa nền → Phóng to/thu nhỏ, xoay góc, chỉnh độ mờ và đặt chuẩn vị trí.")
    st.stop()


img_w, img_h = active_img.size
canvas_w, canvas_h = compute_canvas_size(img_w, img_h, max_width=820, max_height=650)

meta_cols = st.columns([3, 1, 1])
with meta_cols[0]:
    doc_badge = f"📄 PDF — Trang {st.session_state.current_page + 1}/{st.session_state.pdf_page_count}" if st.session_state.doc_type == "pdf" else "🖼️ Ảnh"
    st.caption(f"{doc_badge}  |  Kích thước gốc: **{img_w} × {img_h} px**  |  File: `{st.session_state.doc_name}`")
with meta_cols[2]:
    if st.button("🧹 Xóa nét vẽ trên khung", use_container_width=True):
        st.session_state.canvas_version += 1
        st.rerun()

# ---------------------------------------------------------------------------
# 3 Main Operating Modes (Tabs)
# ---------------------------------------------------------------------------
tab_text, tab_inpaint, tab_comp = st.tabs(
    [
        "✍️ Sửa & Nhận diện chữ",
        "🧹 Xóa Vật thể & Chữ (Inpainting)",
        "🖼️ Ghép & Tách nền ảnh",
    ]
)


# ===========================================================================
# TAB 1: AI TEXT DETECTION & REPLACEMENT
# ===========================================================================
with tab_text:
    col_left, col_right = st.columns([1.35, 1.0], gap="large")

    with col_left:
        st.markdown("#### 1️⃣ Khoanh vùng chữ cũ cần sửa")
        st.caption("Kéo chuột vẽ khung hình chữ nhật bao quanh dòng chữ muốn thay thế.")
        canvas_txt = render_canvas(
            fill_color="rgba(124, 92, 255, 0.16)",
            stroke_width=2,
            stroke_color="#7C5CFF",
            background_image=active_img,
            update_streamlit=True,
            height=canvas_h,
            width=canvas_w,
            drawing_mode="rect",
            return_image_data=False,
            display_toolbar=True,
            key=f"canvas_text_{st.session_state.canvas_version}_{st.session_state.current_page}",
        )

        rect_box = extract_latest_rect(canvas_txt.json_data, canvas_w, canvas_h, img_w, img_h)
        if rect_box is not None and rect_box != st.session_state.txt_last_box:
            st.session_state.txt_last_box = rect_box
            # Auto-seed sensible defaults for newly drawn box
            bw_box = rect_box[2] - rect_box[0]
            bh_box = rect_box[3] - rect_box[1]
            st.session_state.txt_size = max(10, min(220, int(round(bh_box * 0.62))))
            st.session_state.txt_bg_color = rgb_to_hex(estimate_border_color(active_img, rect_box))
            st.session_state.txt_off_x = 0
            st.session_state.txt_off_y = 0

        active_box = rect_box or st.session_state.txt_last_box
        if active_box is not None:
            x1, y1, x2, y2 = active_box
            st.caption(f"Vùng chọn: X={x1}..{x2}, Y={y1}..{y2} ({x2 - x1} × {y2 - y1} px)")
            st.image(active_img.crop(active_box), caption="Vùng chữ đang chọn", width=min(360, max(140, x2 - x1)))

    with col_right:
        st.markdown("#### 2️⃣ Phân tích AI & Tinh chỉnh chữ mới")
        if active_box is None:
            st.info("👈 Hãy vẽ một khung chữ nhật lên vùng chữ cũ ở ảnh bên trái.")
        else:
            btn_col1, btn_col2 = st.columns(2)
            if btn_col1.button(
                "🔍 AI Nhận diện Font & Chữ",
                type="primary",
                use_container_width=True,
                help="Dùng Gemini Vision phân tích chữ cũ, đoán Font, Size (px), Mã màu (Hex).",
            ):
                with st.spinner("Gemini đang phân tích Font, Cỡ chữ & Màu sắc..."):
                    try:
                        info = analyze_text_region_gemini(
                            api_key=gemini_keys_active,
                            full_img=active_img,
                            box=active_box,
                            model=cfg.get("gemini_vision_model", "gemini-3.5-flash"),
                        )
                        st.session_state.txt_text = info["text"]
                        st.session_state.txt_font = map_ai_family_to_font(info["font_family"])
                        st.session_state.txt_size = info["font_size_px"]
                        st.session_state.txt_bold = info["bold"]
                        st.session_state.txt_italic = info["italic"]
                        st.session_state.txt_color = info["text_color_hex"]
                        st.session_state.txt_bg_color = info["bg_color_hex"]
                        st.session_state.txt_align = info["alignment"]
                        st.session_state.txt_rot = info["rotation_deg"]
                        st.session_state.txt_off_x = 0
                        st.session_state.txt_off_y = 0
                        meta = info.get("_meta") or {}
                        fb_note = (
                            f" (⚡ Tự động dùng Key dự phòng #{meta.get('used_key_index')})"
                            if meta.get("fallback_triggered")
                            else ""
                        )
                        st.success(
                            f"Đã nhận diện: Font `{info['font_family']}`, Size `{info['font_size_px']}px`, "
                            f"Màu `{info['text_color_hex']}`{fb_note}"
                        )
                    except AIClientError as err:
                        st.error(str(err))

            if btn_col2.button(
                "✨ AI Xóa nền chữ cũ trước",
                use_container_width=True,
                help="Dùng AI Inpainting (Gemini/Replicate) xóa sạch chữ cũ trong khung trước khi chèn chữ mới.",
            ):
                box_mask = create_rect_mask(img_w, img_h, active_box, expand_px=4)
                with st.spinner("AI đang xóa sạch chữ cũ và tái tạo nền gốc..."):
                    try:
                        if gemini_keys_active:
                            cleaned = inpaint_with_gemini(
                                api_key=gemini_keys_active,
                                original_img=active_img,
                                mask_img=box_mask,
                                custom_prompt="Erase all text in the marked region and restore clean original paper/background texture.",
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
                            raise AIClientError("Cần Gemini API Key hoặc Replicate API Key để dùng AI xóa nền.")
                        commit_edit(cleaned)
                        st.session_state.txt_bg_mode = "Không xóa nền (ghi đè trực tiếp)"
                        st.success("Đã xóa sạch chữ cũ bằng AI! Giờ hãy nhập chữ mới và áp dụng.")
                        st.rerun()
                    except AIClientError as err:
                        st.error(str(err))

            new_text = st.text_area(
                "Nội dung chữ mới",
                value=st.session_state.txt_text,
                height=78,
                placeholder="Nhập chữ thay thế (hỗ trợ đầy đủ Tiếng Việt có dấu)...",
            )
            st.session_state.txt_text = new_text

            fonts_list = available_fonts()
            cur_font = st.session_state.txt_font if st.session_state.txt_font in fonts_list else fonts_list[0]
            f_col1, f_col2 = st.columns([2, 1])
            font_choice = f_col1.selectbox("Font chữ", fonts_list, index=fonts_list.index(cur_font))
            st.session_state.txt_font = font_choice

            align_opts = ["left", "center", "right"]
            align_choice = f_col2.selectbox(
                "Căn lề",
                align_opts,
                index=align_opts.index(st.session_state.txt_align if st.session_state.txt_align in align_opts else "left"),
            )
            st.session_state.txt_align = align_choice

            s_col1, s_col2, s_col3, s_col4 = st.columns([1, 1, 1, 1])
            bold_chk = s_col1.checkbox("Đậm (B)", value=st.session_state.txt_bold)
            italic_chk = s_col2.checkbox("Nghiêng (I)", value=st.session_state.txt_italic)
            txt_color = s_col3.color_picker("Màu chữ", value=st.session_state.txt_color)
            bg_color = s_col4.color_picker("Màu nền", value=st.session_state.txt_bg_color)
            st.session_state.txt_bold = bold_chk
            st.session_state.txt_italic = italic_chk
            st.session_state.txt_color = txt_color
            st.session_state.txt_bg_color = bg_color

            bg_modes = [
                "OpenCV Inpaint nền (giữ vân giấy)",
                "Tô màu nền (Fill)",
                "Không xóa nền (ghi đè trực tiếp)",
            ]
            bg_mode_idx = bg_modes.index(st.session_state.txt_bg_mode) if st.session_state.txt_bg_mode in bg_modes else 0
            bg_mode_label = st.selectbox("Cách xử lý nền chữ cũ", bg_modes, index=bg_mode_idx)
            st.session_state.txt_bg_mode = bg_mode_label
            bg_mode_key = (
                "inpaint"
                if "Inpaint" in bg_mode_label
                else ("fill" if "Fill" in bg_mode_label else "none")
            )

            with st.expander("🎛️ Thanh công cụ tinh chỉnh thủ công (Size, Opacity, Xoay, X/Y)", expanded=True):
                t1, t2 = st.columns(2)
                font_size = t1.slider("Cỡ chữ (px)", 8, 260, int(st.session_state.txt_size))
                opacity_pct = t2.slider("Độ mờ / Opacity (%)", 5, 100, int(st.session_state.txt_opacity))
                t3, t4 = st.columns(2)
                rot_deg = t3.slider("Xoay góc (°)", -180.0, 180.0, float(st.session_state.txt_rot), step=0.5)
                line_sp = t4.slider("Giãn dòng (px)", 0, 60, int(st.session_state.txt_line_spacing))
                t5, t6 = st.columns(2)
                off_x = t5.slider("Dịch chuyển X (px)", -250, 250, int(st.session_state.txt_off_x))
                off_y = t6.slider("Dịch chuyển Y (px)", -250, 250, int(st.session_state.txt_off_y))

                st.session_state.txt_size = font_size
                st.session_state.txt_opacity = opacity_pct
                st.session_state.txt_rot = rot_deg
                st.session_state.txt_line_spacing = line_sp
                st.session_state.txt_off_x = off_x
                st.session_state.txt_off_y = off_y

            # Live Preview
            preview_txt_img = render_text_on_image(
                img=active_img,
                box=active_box,
                text=new_text,
                font_name=font_choice,
                font_size_px=font_size,
                text_color_hex=txt_color,
                bg_mode=bg_mode_key,
                bg_color_hex=bg_color,
                bold=bold_chk,
                italic=italic_chk,
                align=align_choice,
                opacity_pct=opacity_pct,
                rotation_deg=rot_deg,
                offset_x=off_x,
                offset_y=off_y,
                line_spacing=line_sp,
            )

            st.markdown("**👁️ Xem trước trực tiếp (Cận cảnh vùng sửa)**")
            st.image(_crop_with_context(preview_txt_img, active_box, pad=48), use_container_width=True)

            if st.button("✅ Áp dụng chữ mới vào ảnh", type="primary", use_container_width=True):
                commit_edit(preview_txt_img)
                st.session_state.txt_last_box = None
                st.success("Đã áp dụng thay đổi chữ!")
                st.rerun()


# ===========================================================================
# TAB 2: OBJECT & TEXT REMOVAL (AI INPAINTING)
# ===========================================================================
with tab_inpaint:
    inp_left, inp_right = st.columns([1.35, 1.0], gap="large")

    with inp_right:
        st.markdown("#### ⚙️ Công cụ tô chọn & Cấu hình AI")
        tool_map = {
            "🖌️ Cọ vẽ tự do (Brush)": "freedraw",
            "⬜ Khung chữ nhật (Rectangle)": "rect",
            "⬟ Đa giác tự do (Polygon)": "polygon",
        }
        draw_tool_label = st.radio("Công cụ chọn vùng xóa", list(tool_map.keys()), horizontal=True)
        draw_mode = tool_map[draw_tool_label]

        b1, b2 = st.columns(2)
        brush_size = b1.slider("Kích thước cọ (px)", 5, 100, 28, disabled=(draw_mode != "freedraw"))
        dilate_px = b2.slider("Mở rộng viền mask (px)", 0, 25, 6, help="Giúp AI xóa sạch cả viền bóng/răng cưa quanh chữ & vật thể.")
        feather_px = st.slider("Làm mềm viền hòa trộn (px)", 0, 18, 5, help="Giúp vùng tái tạo hòa quyện tự nhiên vào nền gốc.")

        engine_opts = [
            "Gemini AI Inpainting (Tái tạo thông minh)",
            "Replicate AI Inpainting (LaMa / Flux / SDXL)",
            "Cục bộ nhanh (OpenCV Telea — Không tốn Token)",
        ]
        default_eng_idx = 0 if gemini_ok else (1 if replicate_ok else 2)
        inpaint_engine = st.selectbox("Động cơ xử lý Inpainting", engine_opts, index=default_eng_idx)

        inpaint_prompt = st.text_input(
            "Gợi ý thêm cho AI (tùy chọn)",
            placeholder="VD: Xóa chữ và giữ nguyên nền giấy có đường kẻ ngang tự nhiên...",
        )

    with inp_left:
        st.markdown("#### 1️⃣ Tô lên chữ hoặc vật thể cần xóa")
        st.caption("Tô màu đỏ phủ kín vùng cần xóa. Phần ảnh ngoài vùng tô sẽ được giữ nguyên gốc 100%.")
        canvas_inp = render_canvas(
            fill_color="rgba(255, 59, 92, 0.45)",
            stroke_width=brush_size if draw_mode == "freedraw" else 2,
            stroke_color="rgba(255, 59, 92, 0.85)",
            background_image=active_img,
            update_streamlit=True,
            height=canvas_h,
            width=canvas_w,
            drawing_mode=draw_mode,
            return_image_data=True,
            display_toolbar=True,
            key=f"canvas_inpaint_{st.session_state.canvas_version}_{st.session_state.current_page}",
        )

    with inp_right:
        mask_img = extract_mask_from_canvas(canvas_inp.image_data, img_w, img_h, dilate_px=dilate_px)
        has_mask = mask_img is not None

        if st.button(
            "✨ Thực hiện Xóa & Tái tạo nền",
            type="primary",
            use_container_width=True,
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
            st.caption("👈 Hãy tô hoặc khoanh vùng cần xóa trên ảnh bên trái để kích hoạt nút xử lý.")

        if st.session_state.inpaint_preview is not None:
            st.markdown("#### 👁️ So sánh Trước / Sau")
            cmp_a, cmp_b = st.columns(2)
            cmp_a.image(active_img, caption="Trước khi xóa", use_container_width=True)
            cmp_b.image(st.session_state.inpaint_preview, caption="Sau khi xóa (AI)", use_container_width=True)

            ap1, ap2 = st.columns(2)
            if ap1.button("✅ Áp dụng kết quả", type="primary", use_container_width=True):
                commit_edit(st.session_state.inpaint_preview)
                st.success("Đã áp dụng kết quả xóa vật thể!")
                st.rerun()
            if ap2.button("❌ Hủy xem trước", use_container_width=True):
                st.session_state.inpaint_preview = None
                st.rerun()


# ===========================================================================
# TAB 3: IMAGE COMPOSITING & BACKGROUND REMOVAL
# ===========================================================================
with tab_comp:
    comp_left, comp_right = st.columns([1.25, 1.0], gap="large")

    with comp_left:
        st.markdown("#### 1️⃣ Khoanh vùng vị trí muốn ghép / thay thế (tùy chọn)")
        st.caption("Vẽ khung hình chữ nhật tại vị trí muốn đặt con dấu, chữ ký hoặc logo — hoặc tinh chỉnh tự do bằng thanh trượt X/Y.")
        canvas_comp = render_canvas(
            fill_color="rgba(56, 189, 248, 0.16)",
            stroke_width=2,
            stroke_color="#38BDF8",
            background_image=active_img,
            update_streamlit=True,
            height=canvas_h,
            width=canvas_w,
            drawing_mode="rect",
            return_image_data=False,
            display_toolbar=True,
            key=f"canvas_comp_{st.session_state.canvas_version}_{st.session_state.current_page}",
        )
        comp_transform = extract_latest_rect_transform(canvas_comp.json_data, canvas_w, canvas_h, img_w, img_h)
        if comp_transform is not None and comp_transform != st.session_state.ov_last_transform:
            comp_box, comp_angle = comp_transform
            st.session_state.ov_last_transform = comp_transform
            st.session_state.ov_last_box = comp_box
            st.session_state.ov_cx = (comp_box[0] + comp_box[2]) // 2
            st.session_state.ov_cy = (comp_box[1] + comp_box[3]) // 2
            st.session_state.ov_width = max(24, comp_box[2] - comp_box[0])
            st.session_state.ov_rot = comp_angle

    with comp_right:
        st.markdown("#### 2️⃣ Tải ảnh phụ & Tự động tách nền")
        ov_upload = st.file_uploader(
            "Tải con dấu, chữ ký, logo hoặc ảnh cần ghép",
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
                    st.session_state.ov_cx = img_w // 2
                    st.session_state.ov_cy = img_h // 2
                    st.session_state.ov_width = max(40, min(img_w // 3, ov_im.width))

        if st.session_state.ov_processed is None:
            st.info("👆 Tải lên ảnh phụ (con dấu, chữ ký, logo...) để tách nền và ghép vào tài liệu.")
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
            if rb_btn1.button("🪄 Tự động xóa nền / Tách phông", type="primary", use_container_width=True):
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
                        st.success("Đã tách nền thành công!")
                    except AIClientError as err:
                        st.error(str(err))

            if rb_btn2.button("↩️ Ảnh phụ gốc", use_container_width=True):
                st.session_state.ov_processed = st.session_state.ov_orig

            st.image(
                _make_checkerboard_preview(st.session_state.ov_processed, max_side=280),
                caption="Xem trước ảnh phụ (nền caro = trong suốt)",
            )

            with st.expander("🎛️ Tinh chỉnh kích thước, góc xoay, độ mờ & tọa độ X/Y", expanded=True):
                c_a, c_b = st.columns(2)
                ov_w = c_a.slider(
                    "Chiều rộng ảnh ghép (px)",
                    16,
                    max(img_w, 400),
                    min(max(16, int(st.session_state.ov_width)), max(img_w, 400)),
                )
                ov_rot = c_b.slider("Xoay góc (°)", -180.0, 180.0, float(st.session_state.ov_rot), step=0.5)

                c_c, c_d = st.columns(2)
                ov_op = c_c.slider("Độ mờ / Opacity (%)", 5, 100, int(st.session_state.ov_opacity))
                blend_opts = ["Normal (Bình thường)", "Multiply (Hòa trộn mực — thật cho con dấu/chữ ký)"]
                ov_blend = c_d.selectbox(
                    "Chế độ hòa trộn",
                    blend_opts,
                    index=blend_opts.index(st.session_state.ov_blend) if st.session_state.ov_blend in blend_opts else 0,
                )

                c_e, c_f = st.columns(2)
                ov_cx = c_e.slider("Vị trí tâm X (px)", 0, img_w, min(img_w, max(0, int(st.session_state.ov_cx))))
                ov_cy = c_f.slider("Vị trí tâm Y (px)", 0, img_h, min(img_h, max(0, int(st.session_state.ov_cy))))

                st.session_state.ov_width = ov_w
                st.session_state.ov_rot = ov_rot
                st.session_state.ov_opacity = ov_op
                st.session_state.ov_blend = ov_blend
                st.session_state.ov_cx = ov_cx
                st.session_state.ov_cy = ov_cy

                clean_under = False
                if st.session_state.ov_last_box is not None:
                    clean_under = st.checkbox(
                        "Xóa sạch vùng đã khoanh bên dưới trước khi ghép (thay thế ảnh/dấu cũ)",
                        value=False,
                    )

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

            st.markdown("**👁️ Xem trước kết quả ghép ảnh**")
            st.image(comp_preview, use_container_width=True)

            if st.button("✅ Áp dụng ghép ảnh vào tài liệu", type="primary", use_container_width=True):
                commit_edit(comp_preview)
                st.session_state.ov_last_box = None
                st.session_state.ov_last_transform = None
                st.success("Đã ghép ảnh thành công!")
                st.rerun()
