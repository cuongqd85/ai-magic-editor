"""FastAPI Local Studio Backend for AI Magic Editor v3.0.

Runs locally on 127.0.0.1:8766, reuses all deterministic & AI modules in `core/`,
enforces strict localhost CORS, prevents path traversal on all file/asset operations,
and serves the built React/Vite frontend (`web-ui/dist`) when available.
"""

from __future__ import annotations

import base64
import hashlib
import io
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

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
from core.assets_store import ASSETS_DIR, delete_asset, list_saved_assets, load_asset, save_asset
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
    load_config_with_sources,
    mask_api_key,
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
from core.fonts import available_fonts, register_custom_font
from core.image_ops import (
    batch_render_text_items,
    blend_inpainted_region,
    composite_overlay,
    local_inpaint,
    remove_background_smart,
    render_shapes_on_image,
    render_text_items_with_deskew,
    sample_color_at_point,
    scan_text_regions_cv,
    trim_transparent_borders,
)

BASE_DIR = Path(__file__).resolve().parent
DIST_DIR = BASE_DIR / "web-ui" / "dist"

ALLOWED_FONT_EXTS = {".ttf", ".otf", ".ttc"}
SAFE_ASSET_RE = re.compile(r"^[A-Za-z0-9_\-\s\u00C0-\u1EF9]{1,100}$")
SAFE_DOC_ID_RE = re.compile(r"^[a-f0-9]{8,32}$")


# ---------------------------------------------------------------------------
# Security & Validation Helpers
# ---------------------------------------------------------------------------
def _validate_asset_name(raw_name: str) -> str:
    """Strictly validate an asset stem to prevent path traversal (`..`, `/`, `\\`, null)."""
    if not raw_name or "\x00" in raw_name:
        raise HTTPException(status_code=400, detail="Tên mẫu không hợp lệ.")
    if "/" in raw_name or "\\" in raw_name or ".." in raw_name or "." in raw_name:
        raise HTTPException(status_code=400, detail="Tên mẫu không được chứa ký tự đường dẫn.")
    cleaned = raw_name.strip()
    if not SAFE_ASSET_RE.fullmatch(cleaned):
        raise HTTPException(status_code=400, detail="Tên mẫu chứa ký tự không được phép.")
    root = ASSETS_DIR.resolve()
    target = (root / f"{cleaned}.png").resolve()
    if target.parent != root or not target.is_relative_to(root):
        raise HTTPException(status_code=400, detail="Đường dẫn mẫu vượt ngoài phạm vi cho phép.")
    return cleaned


def _validate_font_filename(filename: Optional[str]) -> str:
    if not filename or "\x00" in filename:
        raise HTTPException(status_code=400, detail="Tên file font không hợp lệ.")
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Tên file font không được chứa đường dẫn.")
    p = Path(filename)
    if p.name != filename or p.suffix.lower() not in ALLOWED_FONT_EXTS:
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ định dạng font .ttf, .otf, .ttc.")
    return p.name


def _validate_doc_id(doc_id: str) -> str:
    if not SAFE_DOC_ID_RE.fullmatch(doc_id or ""):
        raise HTTPException(status_code=400, detail="Mã tài liệu không hợp lệ.")
    return doc_id


def _safe_hex(val: Any, default: str = "#111111") -> str:
    s = str(val or "").strip()
    if len(s) == 6 and all(c in "0123456789abcdefABCDEF" for c in s):
        return "#" + s.upper()
    if len(s) == 7 and s.startswith("#") and all(c in "0123456789abcdefABCDEF" for c in s[1:]):
        return s.upper()
    return default


def _img_to_data_url(img: Image.Image, fmt: str = "PNG", quality: int = 92) -> str:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG", optimize=False)
        mime = "image/png"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def _data_url_to_img(data_url: str, mode: str = "RGBA") -> Image.Image:
    if not data_url:
        raise HTTPException(status_code=400, detail="Thiếu dữ liệu ảnh.")
    payload = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Dữ liệu ảnh base64 không hợp lệ.") from exc
    if len(raw) > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Kích thước ảnh vượt giới hạn 50 MB.")
    try:
        return Image.open(io.BytesIO(raw)).convert(mode)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Không thể giải mã ảnh.") from exc


# ---------------------------------------------------------------------------
# In-Memory Document Session Store
# ---------------------------------------------------------------------------
@dataclass
class DocumentSession:
    doc_id: str
    doc_name: str
    doc_type: str  # "pdf" | "image"
    pdf_bytes: Optional[bytes]
    page_count: int
    pdf_dpi: int
    current_page: int = 0
    pages_history: Dict[int, List[Image.Image]] = field(default_factory=dict)
    pages_redo: Dict[int, List[Image.Image]] = field(default_factory=dict)
    pages_edited: set = field(default_factory=set)
    pdf_lines_cache: Dict[Tuple[int, int], List[Dict[str, Any]]] = field(default_factory=dict)
    deskew_info: Optional[Dict[str, Any]] = None
    pending_visual_img: Optional[Image.Image] = None
    pending_inpaint_img: Optional[Image.Image] = None
    temp_overlays: Dict[str, Image.Image] = field(default_factory=dict)
    revision: int = 0


_STORE_LOCK = threading.RLock()
_SESSIONS: Dict[str, DocumentSession] = {}
_SESSION_ORDER: List[str] = []
MAX_SESSIONS = 6


def _get_session(doc_id: str) -> DocumentSession:
    _validate_doc_id(doc_id)
    with _STORE_LOCK:
        sess = _SESSIONS.get(doc_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên tài liệu. Vui lòng tải lại file.")
        return sess


def _save_session(sess: DocumentSession) -> None:
    with _STORE_LOCK:
        _SESSIONS[sess.doc_id] = sess
        if sess.doc_id in _SESSION_ORDER:
            _SESSION_ORDER.remove(sess.doc_id)
        _SESSION_ORDER.append(sess.doc_id)
        while len(_SESSION_ORDER) > MAX_SESSIONS:
            old_id = _SESSION_ORDER.pop(0)
            _SESSIONS.pop(old_id, None)


def _ensure_page_loaded(sess: DocumentSession, page_idx: int) -> Image.Image:
    if page_idx < 0 or page_idx >= sess.page_count:
        raise HTTPException(status_code=400, detail="Số trang vượt ngoài phạm vi.")
    hist = sess.pages_history.get(page_idx)
    if hist:
        return hist[-1]
    if sess.doc_type == "pdf" and sess.pdf_bytes is not None:
        img = render_pdf_page(sess.pdf_bytes, page_idx, dpi=sess.pdf_dpi)
        sess.pages_history[page_idx] = [img]
        sess.pages_redo[page_idx] = []
        return img
    raise HTTPException(status_code=404, detail="Không thể tải trang tài liệu.")


def _get_active_image(sess: DocumentSession) -> Image.Image:
    return _ensure_page_loaded(sess, sess.current_page)


def _get_original_image(sess: DocumentSession) -> Image.Image:
    _ensure_page_loaded(sess, sess.current_page)
    return sess.pages_history[sess.current_page][0]


def _get_pdf_lines(sess: DocumentSession) -> List[Dict[str, Any]]:
    if sess.doc_type != "pdf" or sess.pdf_bytes is None:
        return []
    key = (sess.current_page, sess.pdf_dpi)
    if key not in sess.pdf_lines_cache:
        sess.pdf_lines_cache[key] = extract_pdf_text_lines(
            sess.pdf_bytes,
            sess.current_page,
            dpi=sess.pdf_dpi,
        )
    return sess.pdf_lines_cache[key]


def _commit_edit(sess: DocumentSession, new_img: Image.Image) -> None:
    p = sess.current_page
    hist = sess.pages_history.setdefault(p, [])
    hist.append(new_img.convert("RGB"))
    if len(hist) > 25:
        del hist[0]
    sess.pages_redo[p] = []
    sess.pages_edited.add(p)
    sess.pending_inpaint_img = None
    sess.pending_visual_img = None
    sess.deskew_info = None
    sess.revision += 1


def _serialize_session_state(sess: DocumentSession) -> Dict[str, Any]:
    active_img = _get_active_image(sess)
    orig_img = _get_original_image(sess)
    pdf_lines = _get_pdf_lines(sess)
    p = sess.current_page
    hist = sess.pages_history.get(p, [])
    redo = sess.pages_redo.get(p, [])
    return {
        "doc_id": sess.doc_id,
        "doc_name": sess.doc_name,
        "doc_type": sess.doc_type,
        "page_count": sess.page_count,
        "current_page": p,
        "dpi": sess.pdf_dpi,
        "width": active_img.width,
        "height": active_img.height,
        "can_undo": len(hist) > 1,
        "can_redo": len(redo) > 0,
        "pages_edited": sorted(sess.pages_edited),
        "has_pdf_text_layer": len(pdf_lines) > 0,
        "pdf_lines_count": len(pdf_lines),
        "revision": sess.revision,
        "active_image_url": f"/api/document/{sess.doc_id}/image?kind=active&rev={sess.revision}&p={p}",
        "original_image_url": f"/api/document/{sess.doc_id}/image?kind=original&rev={sess.revision}&p={p}",
    }


# ---------------------------------------------------------------------------
# Config Helpers (Strict Redaction — Never Leak Secrets)
# ---------------------------------------------------------------------------
_RUNTIME_CFG_OVERRIDES: Dict[str, Any] = {}


def _current_config() -> Tuple[Dict[str, Any], Dict[str, str]]:
    cfg, sources = load_config_with_sources()
    for k, v in _RUNTIME_CFG_OVERRIDES.items():
        if v is not None:
            cfg[k] = v
    return cfg, sources


def _public_config_payload() -> Dict[str, Any]:
    cfg, sources = _current_config()
    gem_keys = normalize_key_list(cfg.get("gemini_api_keys") or cfg.get("gemini_api_key"))
    gh_key = str(cfg.get("github_models_key", "")).strip()
    or_key = str(cfg.get("openrouter_api_key", "")).strip()
    gq_key = str(cfg.get("groq_api_key", "")).strip()
    cf_acc = str(cfg.get("cloudflare_account_id", "")).strip()
    cf_tok = str(cfg.get("cloudflare_api_token", "")).strip()
    rep_key = str(cfg.get("replicate_api_key", "")).strip()

    return {
        "providers": {
            "gemini": {
                "configured": bool(gem_keys),
                "key_count": len(gem_keys),
                "masked_keys": [mask_api_key(k) for k in gem_keys],
                "source": sources.get("gemini_api_keys", "none"),
                "vision_model": cfg.get("gemini_vision_model", "auto"),
                "image_model": cfg.get("gemini_image_model", "auto"),
            },
            "github": {
                "configured": bool(gh_key),
                "masked_key": mask_api_key(gh_key),
                "source": sources.get("github_models_key", "none"),
                "model": cfg.get("github_models_model", GITHUB_VISION_MODELS[0]),
            },
            "openrouter": {
                "configured": bool(or_key),
                "masked_key": mask_api_key(or_key),
                "source": sources.get("openrouter_api_key", "none"),
                "model": cfg.get("openrouter_model", OPENROUTER_VISION_MODELS[0]),
            },
            "groq": {
                "configured": bool(gq_key),
                "masked_key": mask_api_key(gq_key),
                "source": sources.get("groq_api_key", "none"),
                "model": cfg.get("groq_model", GROQ_VISION_MODELS[0]),
            },
            "cloudflare": {
                "configured": bool(cf_acc and cf_tok),
                "masked_account_id": mask_api_key(cf_acc),
                "masked_token": mask_api_key(cf_tok),
                "source": sources.get("cloudflare_api_token", "none"),
            },
            "replicate": {
                "configured": bool(rep_key),
                "masked_key": mask_api_key(rep_key),
                "source": sources.get("replicate_api_key", "none"),
                "inpaint_model": cfg.get("replicate_inpaint_model", "allenhooo/lama"),
                "rembg_model": cfg.get("replicate_rembg_model", "lucataco/remove-bg"),
            },
        },
        "vision_provider_mode": cfg.get("vision_provider_mode", "auto"),
        "pdf_dpi": int(cfg.get("pdf_dpi", 200)),
        "catalogs": {
            "github_models": GITHUB_VISION_MODELS,
            "openrouter_models": OPENROUTER_VISION_MODELS,
            "groq_models": GROQ_VISION_MODELS,
            "gemini_vision_defaults": [
                "auto",
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
                "gemini-3.6-flash",
                "gemini-3.5-flash",
                "gemini-3.7-flash",
                "gemini-3.8-flash",
            ],
            "gemini_image_defaults": [
                "auto",
                "gemini-3.1-flash-lite-image",
                "gemini-3.1-flash-image",
                "gemini-3-pro-image",
                "gemini-nano-banana-3",
            ],
            "fonts": available_fonts(),
        },
    }


def _format_provider_note(meta: Optional[Dict[str, Any]]) -> str:
    if not meta:
        return ""
    prov_lbl = meta.get("provider_label") or meta.get("provider", "AI")
    mdl = meta.get("used_model", "")
    if meta.get("provider_fallback_triggered"):
        return f"Tự động chuyển dự phòng sang {prov_lbl} ({mdl})"
    if meta.get("model_fallback_triggered"):
        return f"{prov_lbl} tự động chuyển model sang {mdl}"
    if meta.get("fallback_triggered"):
        return f"{prov_lbl} dùng Key #{meta.get('used_key_index', 1)} ({mdl})"
    return f"Xử lý bởi {prov_lbl} ({mdl})"


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------
class ConfigUpdateRequest(BaseModel):
    vision_provider_mode: Optional[str] = None
    pdf_dpi: Optional[int] = None
    gemini_vision_model: Optional[str] = None
    gemini_image_model: Optional[str] = None
    gemini_api_keys: Optional[List[str]] = None
    github_models_key: Optional[str] = None
    github_models_model: Optional[str] = None
    openrouter_api_key: Optional[str] = None
    openrouter_model: Optional[str] = None
    groq_api_key: Optional[str] = None
    groq_model: Optional[str] = None
    cloudflare_account_id: Optional[str] = None
    cloudflare_api_token: Optional[str] = None
    replicate_api_key: Optional[str] = None
    replicate_inpaint_model: Optional[str] = None
    replicate_rembg_model: Optional[str] = None


class TestBackupRequest(BaseModel):
    provider: str  # "github" | "openrouter" | "groq"
    api_key: Optional[str] = None
    model: Optional[str] = None


class PageChangeRequest(BaseModel):
    page_index: int
    dpi: Optional[int] = None


class CommandPlanRequest(BaseModel):
    command: str
    roi_box: Optional[List[int]] = None


class VisualCommandRequest(BaseModel):
    instruction: str


class FindReplaceRequest(BaseModel):
    query: str
    replacement: str = ""


class ScanRegionsRequest(BaseModel):
    mode: str = "cv"  # "pdf" | "ai" | "cv"
    roi_box: Optional[List[int]] = None


class PlacementPlanRequest(BaseModel):
    command: str = ""
    attachment_id: Optional[str] = None
    asset_name: Optional[str] = None
    roi_box: Optional[List[int]] = None


class PlacementOverlaySpec(BaseModel):
    attachment_id: Optional[str] = None
    asset_name: Optional[str] = None
    center_x: int
    center_y: int
    target_width: int
    rotation_deg: float = 0.0
    opacity_pct: int = 95
    blend_mode: str = "normal"
    clean_box: Optional[List[int]] = None


class CommandRenderRequest(BaseModel):
    operations: List[Dict[str, Any]] = Field(default_factory=list)
    overlay: Optional[PlacementOverlaySpec] = None
    use_visual_pending: bool = False


class BoxRequest(BaseModel):
    box: List[int]


class BoxWipeRequest(BaseModel):
    box: List[int]
    engine: str = "auto"  # "auto" | "gemini" | "cloudflare" | "replicate" | "opencv"


class BatchTextRenderRequest(BaseModel):
    items: List[Dict[str, Any]]


class InpaintRunRequest(BaseModel):
    mask_data_url: str
    dilate_px: int = 6
    feather_px: int = 5
    engine: str = "auto"  # "auto" | "gemini" | "cloudflare" | "replicate" | "opencv"
    custom_prompt: str = ""


class RemoveBgRequest(BaseModel):
    image_data_url: Optional[str] = None
    asset_name: Optional[str] = None
    mode: str = "auto_light"  # "auto_light" | "auto_color" | "grabcut" | "replicate_rmbg"
    sensitivity: int = 35
    feather: int = 1
    auto_trim: bool = True


class OverlayRenderRequest(BaseModel):
    image_data_url: Optional[str] = None
    asset_name: Optional[str] = None
    center_x: int
    center_y: int
    target_width: int
    rotation_deg: float = 0.0
    opacity_pct: int = 100
    blend_mode: str = "normal"
    clean_box: Optional[List[int]] = None


class SaveAssetRequest(BaseModel):
    name: str
    image_data_url: str


class EyedropperRequest(BaseModel):
    x: int
    y: int
    radius: int = 1


class ShapesRenderRequest(BaseModel):
    shapes: List[Dict[str, Any]]
    mode: str = "fill_rect"  # "fill_rect" | "outline_rect" | "line" | "arrow"
    color_hex: str = "#FFFFFF"
    auto_match_bg: bool = False
    stroke_width: int = 3
    opacity_pct: int = 100


# ---------------------------------------------------------------------------
# FastAPI App & Strict Localhost CORS
# ---------------------------------------------------------------------------
app = FastAPI(title="AI Magic Studio API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(AIClientError)
async def _ai_client_error_handler(_request: Request, exc: AIClientError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


# ---------------------------------------------------------------------------
# Health & Config Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "service": "ai-magic-api", "version": "3.0"}


@app.get("/api/config")
def get_config() -> Dict[str, Any]:
    return _public_config_payload()


@app.post("/api/config")
def update_config(req: ConfigUpdateRequest) -> Dict[str, Any]:
    cfg, _ = load_config_with_sources()
    upd = dict(cfg)

    if req.vision_provider_mode in ("auto", "gemini", "github", "openrouter", "groq", "custom"):
        upd["vision_provider_mode"] = req.vision_provider_mode
        _RUNTIME_CFG_OVERRIDES["vision_provider_mode"] = req.vision_provider_mode
    if req.pdf_dpi is not None and 72 <= req.pdf_dpi <= 400:
        upd["pdf_dpi"] = int(req.pdf_dpi)
        _RUNTIME_CFG_OVERRIDES["pdf_dpi"] = int(req.pdf_dpi)
    if req.gemini_vision_model is not None and req.gemini_vision_model.strip():
        upd["gemini_vision_model"] = req.gemini_vision_model.strip()
    if req.gemini_image_model is not None and req.gemini_image_model.strip():
        upd["gemini_image_model"] = req.gemini_image_model.strip()
    if req.gemini_api_keys is not None:
        cleaned_gem = normalize_key_list(req.gemini_api_keys)
        if cleaned_gem:
            upd["gemini_api_keys"] = cleaned_gem
            upd["gemini_api_key"] = cleaned_gem[0]
    if req.github_models_key is not None and req.github_models_key.strip():
        upd["github_models_key"] = req.github_models_key.strip()
    if req.github_models_model is not None and req.github_models_model.strip():
        upd["github_models_model"] = req.github_models_model.strip()
    if req.openrouter_api_key is not None and req.openrouter_api_key.strip():
        upd["openrouter_api_key"] = req.openrouter_api_key.strip()
    if req.openrouter_model is not None and req.openrouter_model.strip():
        upd["openrouter_model"] = req.openrouter_model.strip()
    if req.groq_api_key is not None and req.groq_api_key.strip():
        upd["groq_api_key"] = req.groq_api_key.strip()
    if req.groq_model is not None and req.groq_model.strip():
        upd["groq_model"] = req.groq_model.strip()
    if req.cloudflare_account_id is not None and req.cloudflare_account_id.strip():
        upd["cloudflare_account_id"] = req.cloudflare_account_id.strip()
    if req.cloudflare_api_token is not None and req.cloudflare_api_token.strip():
        upd["cloudflare_api_token"] = req.cloudflare_api_token.strip()
    if req.replicate_api_key is not None and req.replicate_api_key.strip():
        upd["replicate_api_key"] = req.replicate_api_key.strip()
    if req.replicate_inpaint_model is not None and req.replicate_inpaint_model.strip():
        upd["replicate_inpaint_model"] = req.replicate_inpaint_model.strip()
    if req.replicate_rembg_model is not None and req.replicate_rembg_model.strip():
        upd["replicate_rembg_model"] = req.replicate_rembg_model.strip()

    ok, msg = save_config(upd)
    return {"saved": ok, "message": msg, "config": _public_config_payload()}


@app.post("/api/config/clear-keys")
def clear_saved_keys() -> Dict[str, Any]:
    clear_keys()
    return {"message": "Đã xóa API Key lưu cục bộ.", "config": _public_config_payload()}


@app.post("/api/config/discover-models")
def discover_gemini_models() -> Dict[str, Any]:
    cfg, _ = _current_config()
    gem_keys = normalize_key_list(cfg.get("gemini_api_keys") or cfg.get("gemini_api_key"))
    if not gem_keys:
        raise HTTPException(status_code=400, detail="Chưa có Gemini API Key.")
    v_mods, i_mods = list_available_gemini_models(gem_keys)
    return {"vision_models": v_mods, "image_models": i_mods}


@app.post("/api/config/test-gemini")
def test_gemini_connection() -> Dict[str, Any]:
    cfg, _ = _current_config()
    gem_keys = normalize_key_list(cfg.get("gemini_api_keys") or cfg.get("gemini_api_key"))
    if not gem_keys:
        raise HTTPException(status_code=400, detail="Chưa có Gemini API Key.")
    results = test_gemini_keys(gem_keys, model=cfg.get("gemini_vision_model", "auto"))
    return {"results": results}


@app.post("/api/config/test-backup")
def test_backup_connection(req: TestBackupRequest) -> Dict[str, Any]:
    cfg, _ = _current_config()
    prov = req.provider.lower()
    if prov == "github":
        key = (req.api_key or "").strip() or cfg.get("github_models_key", "")
        base_url = GITHUB_MODELS_BASE_URL
        model = req.model or cfg.get("github_models_model", GITHUB_VISION_MODELS[0])
    elif prov == "openrouter":
        key = (req.api_key or "").strip() or cfg.get("openrouter_api_key", "")
        base_url = OPENROUTER_BASE_URL
        model = req.model or cfg.get("openrouter_model", OPENROUTER_VISION_MODELS[0])
    elif prov == "groq":
        key = (req.api_key or "").strip() or cfg.get("groq_api_key", "")
        base_url = GROQ_BASE_URL
        model = req.model or cfg.get("groq_model", GROQ_VISION_MODELS[0])
    else:
        raise HTTPException(status_code=400, detail="Provider dự phòng không hợp lệ.")
    ok, detail = test_backup_vision_key(key, base_url, model)
    return {"ok": ok, "detail": detail}


# ---------------------------------------------------------------------------
# Document Lifecycle, History & Export
# ---------------------------------------------------------------------------
@app.post("/api/document/upload")
async def upload_document(
    file: UploadFile = File(...),
    dpi: int = Form(200),
) -> Dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File tải lên trống.")
    if len(raw_bytes) > 80 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Kích thước file vượt quá 80 MB.")

    safe_dpi = max(72, min(400, int(dpi)))
    filename = Path(file.filename or "document").name
    doc_stem = filename.rsplit(".", 1)[0] or "edited_document"
    doc_id = hashlib.md5(raw_bytes + str(uuid.uuid4()).encode()).hexdigest()[:16]

    if filename.lower().endswith(".pdf"):
        try:
            page_count = get_pdf_page_count(raw_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Không thể đọc PDF: {exc}") from exc
        sess = DocumentSession(
            doc_id=doc_id,
            doc_name=doc_stem,
            doc_type="pdf",
            pdf_bytes=raw_bytes,
            page_count=max(1, page_count),
            pdf_dpi=safe_dpi,
        )
        _ensure_page_loaded(sess, 0)
    else:
        try:
            img_loaded = load_image_from_bytes(raw_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Không thể đọc ảnh: {exc}") from exc
        sess = DocumentSession(
            doc_id=doc_id,
            doc_name=doc_stem,
            doc_type="image",
            pdf_bytes=None,
            page_count=1,
            pdf_dpi=safe_dpi,
            pages_history={0: [img_loaded]},
            pages_redo={0: []},
        )

    _save_session(sess)
    return _serialize_session_state(sess)


@app.get("/api/document/{doc_id}/state")
def get_document_state(doc_id: str) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    return _serialize_session_state(sess)


@app.get("/api/document/{doc_id}/image")
def get_document_image(doc_id: str, kind: str = "active") -> Response:
    sess = _get_session(doc_id)
    img = _get_original_image(sess) if kind == "original" else _get_active_image(sess)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return Response(
        content=buf.getvalue(),
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/document/{doc_id}/page")
def change_document_page(doc_id: str, req: PageChangeRequest) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    if req.dpi is not None and req.dpi != sess.pdf_dpi and sess.doc_type == "pdf":
        sess.pdf_dpi = max(72, min(400, int(req.dpi)))
        sess.pages_history = {}
        sess.pages_redo = {}
        sess.pages_edited = set()
        sess.pdf_lines_cache = {}
    if req.page_index < 0 or req.page_index >= sess.page_count:
        raise HTTPException(status_code=400, detail="Trang không hợp lệ.")
    sess.current_page = req.page_index
    sess.deskew_info = None
    sess.pending_visual_img = None
    sess.pending_inpaint_img = None
    _ensure_page_loaded(sess, sess.current_page)
    sess.revision += 1
    return _serialize_session_state(sess)


@app.post("/api/document/{doc_id}/undo")
def undo_document(doc_id: str) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    p = sess.current_page
    hist = sess.pages_history.get(p, [])
    if len(hist) > 1:
        top = hist.pop()
        sess.pages_redo.setdefault(p, []).append(top)
        sess.deskew_info = None
        sess.pending_inpaint_img = None
        sess.pending_visual_img = None
        sess.revision += 1
    return _serialize_session_state(sess)


@app.post("/api/document/{doc_id}/redo")
def redo_document(doc_id: str) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    p = sess.current_page
    redo = sess.pages_redo.get(p, [])
    if redo:
        nxt = redo.pop()
        sess.pages_history.setdefault(p, []).append(nxt)
        sess.pages_edited.add(p)
        sess.deskew_info = None
        sess.pending_inpaint_img = None
        sess.pending_visual_img = None
        sess.revision += 1
    return _serialize_session_state(sess)


@app.post("/api/document/{doc_id}/reset")
def reset_document(doc_id: str) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    p = sess.current_page
    hist = sess.pages_history.get(p, [])
    if len(hist) > 1:
        sess.pages_history[p] = [hist[0]]
        sess.pages_redo[p] = []
        sess.pages_edited.discard(p)
        sess.deskew_info = None
        sess.pending_inpaint_img = None
        sess.pending_visual_img = None
        sess.revision += 1
    return _serialize_session_state(sess)


@app.get("/api/document/{doc_id}/export/png")
def export_png(doc_id: str) -> Response:
    sess = _get_session(doc_id)
    img = _get_active_image(sess)
    data = export_image_to_png_bytes(img)
    suffix = f"_trang{sess.current_page + 1}" if sess.doc_type == "pdf" else ""
    fname = f"{sess.doc_name}{suffix}_edited.png"
    return Response(
        content=data,
        media_type="image/png",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.get("/api/document/{doc_id}/export/pdf")
def export_pdf(doc_id: str) -> Response:
    sess = _get_session(doc_id)
    img = _get_active_image(sess)
    if sess.doc_type == "pdf" and sess.pdf_bytes is not None:
        edited_map = {
            idx: sess.pages_history[idx][-1]
            for idx in sess.pages_edited
            if idx in sess.pages_history and sess.pages_history[idx]
        }
        data = export_edited_pdf_bytes(sess.pdf_bytes, edited_map)
    else:
        data = export_image_to_single_page_pdf_bytes(img)
    fname = f"{sess.doc_name}_edited.pdf"
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


# ---------------------------------------------------------------------------
# Mode 0: AI Command, Region Scan & Smart Image Placement
# ---------------------------------------------------------------------------
def _normalize_box(raw_box: Optional[List[int]], w: int, h: int) -> Optional[Tuple[int, int, int, int]]:
    if not raw_box or len(raw_box) != 4:
        return None
    x1, y1, x2, y2 = [int(v) for v in raw_box]
    x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
    y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return (x1, y1, x2, y2)


@app.post("/api/document/{doc_id}/command/plan")
def command_plan(doc_id: str, req: CommandPlanRequest) -> Dict[str, Any]:
    if not req.command.strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập lệnh chỉnh sửa.")
    sess = _get_session(doc_id)
    active_img = _get_active_image(sess)
    pdf_lines = _get_pdf_lines(sess)
    cfg, _ = _current_config()
    gem_keys = normalize_key_list(cfg.get("gemini_api_keys") or cfg.get("gemini_api_key"))
    roi = _normalize_box(req.roi_box, active_img.width, active_img.height)

    if pdf_lines and sess.pdf_bytes is not None:
        plan = plan_command_on_pdf_lines_gemini(
            api_key=gem_keys,
            command=req.command,
            pdf_lines=pdf_lines,
            page_img=active_img,
            model=cfg.get("gemini_vision_model", "auto"),
            backup_cfg=cfg,
        )
        ops = resolve_pdf_command_operations(
            raw_ops=plan["operations"],
            pdf_bytes=sess.pdf_bytes,
            page_index=sess.current_page,
            dpi=sess.pdf_dpi,
            pdf_lines=pdf_lines,
            page_img=active_img,
        )
        sess.deskew_info = None
    else:
        plan = plan_command_on_image_gemini(
            api_key=gem_keys,
            command=req.command,
            full_img=active_img,
            model=cfg.get("gemini_vision_model", "auto"),
            roi_box=roi,
            backup_cfg=cfg,
        )
        ops = plan["operations"]
        if abs(float(plan.get("deskew_angle", 0.0))) >= 1.5 and plan.get("deskew_img") is not None:
            sess.deskew_info = {
                "angle": float(plan["deskew_angle"]),
                "deskew_img": plan["deskew_img"],
                "m_inv": plan["deskew_m_inv"],
                "orig_img_id": id(active_img),
            }
        else:
            sess.deskew_info = None

    visual_data_url: Optional[str] = None
    if not ops and plan.get("needs_visual_ai"):
        vis_out, v_meta = execute_visual_command_gemini(
            api_key=gem_keys,
            original_img=active_img,
            instruction=plan.get("visual_prompt") or req.command,
            model=cfg.get("gemini_image_model", "auto"),
        )
        sess.pending_visual_img = vis_out
        visual_data_url = _img_to_data_url(vis_out, fmt="JPEG", quality=92)
        provider_note = _format_provider_note(v_meta)
    else:
        sess.pending_visual_img = None
        provider_note = _format_provider_note(plan.get("_meta"))

    return {
        "operations": ops,
        "summary": plan.get("summary", ""),
        "provider_note": provider_note,
        "needs_visual_ai": bool(plan.get("needs_visual_ai", False)),
        "is_complex_graphic": bool(plan.get("is_complex_graphic", False)),
        "visual_prompt": plan.get("visual_prompt", ""),
        "deskew_angle": float(plan.get("deskew_angle", 0.0)),
        "visual_preview_data_url": visual_data_url,
    }


@app.post("/api/document/{doc_id}/command/visual")
def command_visual(doc_id: str, req: VisualCommandRequest) -> Dict[str, Any]:
    if not req.instruction.strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập mô tả chỉnh ảnh.")
    sess = _get_session(doc_id)
    active_img = _get_active_image(sess)
    cfg, _ = _current_config()
    gem_keys = normalize_key_list(cfg.get("gemini_api_keys") or cfg.get("gemini_api_key"))

    vis_out, v_meta = execute_visual_command_gemini(
        api_key=gem_keys,
        original_img=active_img,
        instruction=req.instruction,
        model=cfg.get("gemini_image_model", "auto"),
    )
    sess.pending_visual_img = vis_out
    return {
        "preview_data_url": _img_to_data_url(vis_out, fmt="JPEG", quality=92),
        "provider_note": _format_provider_note(v_meta),
    }


@app.post("/api/document/{doc_id}/command/find-replace")
def command_find_replace(doc_id: str, req: FindReplaceRequest) -> Dict[str, Any]:
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập từ cần tìm.")
    sess = _get_session(doc_id)
    active_img = _get_active_image(sess)
    pdf_lines = _get_pdf_lines(sess)
    if not pdf_lines or sess.pdf_bytes is None:
        raise HTTPException(status_code=400, detail="Trang hiện tại không phải PDF có lớp chữ gốc.")
    ops = build_find_replace_ops_pdf(
        pdf_bytes=sess.pdf_bytes,
        page_index=sess.current_page,
        dpi=sess.pdf_dpi,
        query=req.query,
        replacement=req.replacement,
        pdf_lines=pdf_lines,
        page_img=active_img,
    )
    sess.deskew_info = None
    return {
        "operations": ops,
        "summary": f"Tìm thấy {len(ops)} vị trí '{req.query}'",
    }


@app.post("/api/document/{doc_id}/command/scan-regions")
def command_scan_regions(doc_id: str, req: ScanRegionsRequest) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    active_img = _get_active_image(sess)
    pdf_lines = _get_pdf_lines(sess)
    cfg, _ = _current_config()
    gem_keys = normalize_key_list(cfg.get("gemini_api_keys") or cfg.get("gemini_api_key"))
    roi = _normalize_box(req.roi_box, active_img.width, active_img.height)

    provider_note = ""
    if req.mode == "pdf" and pdf_lines:
        regions: List[Dict[str, Any]] = []
        for ln in pdf_lines:
            lb = ln["box"]
            if roi is not None:
                cx_l = (lb[0] + lb[2]) * 0.5
                cy_l = (lb[1] + lb[3]) * 0.5
                if not (roi[0] <= cx_l <= roi[2] and roi[1] <= cy_l <= roi[3]):
                    continue
            op_item = build_direct_pdf_line_op(ln, ln["text"], active_img)
            op_item["id"] = len(regions)
            op_item["selected"] = False
            regions.append(op_item)
        provider_note = "PDF Native Layer (0 Token)"
    elif req.mode == "ai":
        regions, s_meta = scan_regions_on_image_ai(
            api_key=gem_keys,
            full_img=active_img,
            roi_box=roi,
            model=cfg.get("gemini_vision_model", "auto"),
            backup_cfg=cfg,
        )
        provider_note = _format_provider_note(s_meta)
    else:
        regions = scan_text_regions_cv(
            img=active_img,
            roi_box=roi,
            default_font=available_fonts()[0],
        )
        provider_note = "OpenCV Scan (0 Token)"

    return {"regions": regions, "provider_note": provider_note}


@app.post("/api/document/{doc_id}/command/upload-attachment")
async def upload_command_attachment(
    doc_id: str,
    file: UploadFile = File(...),
    remove_bg: bool = Form(True),
) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    raw = await file.read()
    if not raw or len(raw) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Ảnh đính kèm không hợp lệ hoặc quá lớn.")
    try:
        orig = Image.open(io.BytesIO(raw)).convert("RGBA")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Không thể đọc ảnh đính kèm.") from exc

    att_id = uuid.uuid4().hex[:12]
    sess.temp_overlays[att_id] = orig
    if len(sess.temp_overlays) > 10:
        oldest = next(iter(sess.temp_overlays))
        sess.temp_overlays.pop(oldest, None)

    eff = trim_transparent_borders(remove_background_smart(orig, mode="auto_light", sensitivity=34, feather=1)) if remove_bg else orig
    return {
        "attachment_id": att_id,
        "width": eff.width,
        "height": eff.height,
        "preview_data_url": _img_to_data_url(eff, fmt="PNG"),
    }


def _resolve_overlay_rgba(sess: DocumentSession, attachment_id: Optional[str], asset_name: Optional[str], remove_bg: bool = False) -> Image.Image:
    if attachment_id:
        img = sess.temp_overlays.get(attachment_id)
        if img is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy ảnh đính kèm.")
        return trim_transparent_borders(remove_background_smart(img, mode="auto_light", sensitivity=34, feather=1)) if remove_bg else img
    if asset_name:
        safe = _validate_asset_name(asset_name)
        loaded = load_asset(safe)
        if loaded is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy mẫu trong thư viện.")
        return loaded
    raise HTTPException(status_code=400, detail="Cần attachment_id hoặc asset_name.")


@app.post("/api/document/{doc_id}/command/plan-placement")
def command_plan_placement(doc_id: str, req: PlacementPlanRequest) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    active_img = _get_active_image(sess)
    cfg, _ = _current_config()
    gem_keys = normalize_key_list(cfg.get("gemini_api_keys") or cfg.get("gemini_api_key"))
    roi = _normalize_box(req.roi_box, active_img.width, active_img.height)
    overlay_orig = _resolve_overlay_rgba(sess, req.attachment_id, req.asset_name, remove_bg=False)

    pl_res = plan_image_placement_ai(
        api_key=gem_keys,
        base_img=active_img,
        overlay_img=overlay_orig,
        command=req.command,
        roi_box=roi,
        model=cfg.get("gemini_vision_model", "auto"),
        backup_cfg=cfg,
    )
    auto_rmbg = bool(pl_res.get("auto_remove_bg", True))
    cutout = trim_transparent_borders(remove_background_smart(overlay_orig, mode="auto_light", sensitivity=34, feather=1)) if auto_rmbg else overlay_orig
    return {
        "placements": pl_res.get("placements", []),
        "summary": pl_res.get("summary", ""),
        "auto_remove_bg": auto_rmbg,
        "recommended_blend": pl_res.get("recommended_blend", "multiply"),
        "clean_under": bool(pl_res.get("clean_under", False)),
        "cutout_data_url": _img_to_data_url(cutout, fmt="PNG"),
        "provider_note": _format_provider_note(pl_res.get("_meta")),
    }


def _render_command_result(sess: DocumentSession, req: CommandRenderRequest) -> Image.Image:
    active_img = _get_active_image(sess)
    if req.use_visual_pending and sess.pending_visual_img is not None:
        return sess.pending_visual_img.copy()

    if req.operations:
        d_info = sess.deskew_info
        use_deskew = bool(
            d_info
            and d_info.get("orig_img_id") == id(active_img)
            and d_info.get("deskew_img") is not None
            and d_info.get("m_inv") is not None
            and abs(float(d_info.get("angle", 0.0))) >= 1.5
        )
        if use_deskew:
            out = render_text_items_with_deskew(
                orig_img=active_img,
                items=req.operations,
                deskew_img=d_info["deskew_img"],
                m_inv=d_info["m_inv"],
            )
        else:
            out = batch_render_text_items(active_img, req.operations)
    else:
        out = active_img.copy()

    if req.overlay is not None:
        ov_img = _resolve_overlay_rgba(sess, req.overlay.attachment_id, req.overlay.asset_name, remove_bg=False)
        clean_box = tuple(int(v) for v in req.overlay.clean_box) if req.overlay.clean_box and len(req.overlay.clean_box) == 4 else None
        out = composite_overlay(
            base_img=out,
            overlay_rgba=ov_img,
            center_x=req.overlay.center_x,
            center_y=req.overlay.center_y,
            target_width=max(8, req.overlay.target_width),
            rotation_deg=req.overlay.rotation_deg,
            opacity_pct=req.overlay.opacity_pct,
            blend_mode=req.overlay.blend_mode,
            clean_box=clean_box,
        )
    return out


@app.post("/api/document/{doc_id}/command/preview")
def command_preview(doc_id: str, req: CommandRenderRequest) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    out = _render_command_result(sess, req)
    return {"preview_data_url": _img_to_data_url(out, fmt="JPEG", quality=92)}


@app.post("/api/document/{doc_id}/command/apply")
def command_apply(doc_id: str, req: CommandRenderRequest) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    out = _render_command_result(sess, req)
    _commit_edit(sess, out)
    return _serialize_session_state(sess)


# ---------------------------------------------------------------------------
# Mode 1: Batch Precision Text Edit
# ---------------------------------------------------------------------------
@app.post("/api/document/{doc_id}/text/enrich-box")
def text_enrich_box(doc_id: str, req: BoxRequest) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    active_img = _get_active_image(sess)
    box = _normalize_box(req.box, active_img.width, active_img.height)
    if box is None:
        raise HTTPException(status_code=400, detail="Khung tọa độ không hợp lệ.")
    pdf_lines = _get_pdf_lines(sess) if sess.doc_type == "pdf" else None
    enriched = enrich_box_from_image_or_pdf(
        active_img=active_img,
        box=box,
        default_font=available_fonts()[0],
        pdf_bytes=sess.pdf_bytes if sess.doc_type == "pdf" else None,
        page_index=sess.current_page,
        pdf_dpi=sess.pdf_dpi,
        cached_pdf_lines=pdf_lines,
    )
    return {"box": list(box), "enriched": enriched}


@app.post("/api/document/{doc_id}/text/analyze-box")
def text_analyze_box(doc_id: str, req: BoxRequest) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    active_img = _get_active_image(sess)
    box = _normalize_box(req.box, active_img.width, active_img.height)
    if box is None:
        raise HTTPException(status_code=400, detail="Khung tọa độ không hợp lệ.")
    cfg, _ = _current_config()
    gem_keys = normalize_key_list(cfg.get("gemini_api_keys") or cfg.get("gemini_api_key"))
    info = analyze_text_region_gemini(
        api_key=gem_keys,
        full_img=active_img,
        box=box,
        model=cfg.get("gemini_vision_model", "auto"),
        backup_cfg=cfg,
    )
    return {"box": list(box), "analysis": info, "provider_note": _format_provider_note(info.get("_meta"))}


@app.post("/api/document/{doc_id}/text/wipe-box")
def text_wipe_box(doc_id: str, req: BoxWipeRequest) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    active_img = _get_active_image(sess)
    box = _normalize_box(req.box, active_img.width, active_img.height)
    if box is None:
        raise HTTPException(status_code=400, detail="Khung tọa độ không hợp lệ.")
    cfg, _ = _current_config()
    gem_keys = normalize_key_list(cfg.get("gemini_api_keys") or cfg.get("gemini_api_key"))
    from core.image_ops import create_rect_mask

    mask = create_rect_mask(active_img.width, active_img.height, box, expand_px=3)
    eng = req.engine
    if eng == "auto":
        if gem_keys:
            eng = "gemini"
        elif cfg.get("cloudflare_account_id") and cfg.get("cloudflare_api_token"):
            eng = "cloudflare"
        elif cfg.get("replicate_api_key"):
            eng = "replicate"
        else:
            eng = "opencv"

    if eng == "gemini":
        cleaned = inpaint_with_gemini(
            api_key=gem_keys,
            original_img=active_img,
            mask_img=mask,
            custom_prompt="Erase text inside marked area and restore clean paper texture without damaging table lines.",
            model=cfg.get("gemini_image_model", "auto"),
        )
    elif eng == "cloudflare":
        cleaned = inpaint_with_cloudflare(
            account_id=cfg.get("cloudflare_account_id", ""),
            api_token=cfg.get("cloudflare_api_token", ""),
            original_img=active_img,
            mask_img=mask,
        )
    elif eng == "replicate":
        cleaned = inpaint_with_replicate(
            api_key=cfg.get("replicate_api_key", ""),
            original_img=active_img,
            mask_img=mask,
            model_slug=cfg.get("replicate_inpaint_model", "allenhooo/lama"),
        )
    else:
        raw_cv = local_inpaint(active_img, mask, method="telea", radius=6)
        cleaned = blend_inpainted_region(active_img, raw_cv, mask, feather_px=4)

    _commit_edit(sess, cleaned)
    return _serialize_session_state(sess)


@app.post("/api/document/{doc_id}/text/preview")
def text_preview(doc_id: str, req: BatchTextRenderRequest) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    active_img = _get_active_image(sess)
    out = batch_render_text_items(active_img, req.items)
    return {"preview_data_url": _img_to_data_url(out, fmt="JPEG", quality=92)}


@app.post("/api/document/{doc_id}/text/apply")
def text_apply(doc_id: str, req: BatchTextRenderRequest) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    active_img = _get_active_image(sess)
    out = batch_render_text_items(active_img, req.items)
    _commit_edit(sess, out)
    return _serialize_session_state(sess)


# ---------------------------------------------------------------------------
# Mode 2: Object & Text Removal (Inpaint)
# ---------------------------------------------------------------------------
def _decode_mask_to_pil(mask_data_url: str, img_w: int, img_h: int, dilate_px: int) -> Image.Image:
    rgba = _data_url_to_img(mask_data_url, mode="RGBA")
    if rgba.size != (img_w, img_h):
        rgba = rgba.resize((img_w, img_h), Image.Resampling.NEAREST)
    arr = np.array(rgba)
    alpha = arr[:, :, 3]
    lum = np.max(arr[:, :, :3], axis=2)
    # Support both transparent-bg brush masks (alpha > 15) and black-bg white masks
    if int(alpha.min()) < 240:
        binary = np.where(alpha > 15, 255, 0).astype(np.uint8)
    else:
        binary = np.where(lum > 24, 255, 0).astype(np.uint8)
    if int(binary.max()) == 0:
        raise HTTPException(status_code=400, detail="Vùng tô xóa đang trống. Hãy tô lên vùng cần xóa.")
    if dilate_px > 0:
        k = dilate_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        binary = cv2.dilate(binary, kernel, iterations=1)
    return Image.fromarray(binary, mode="L")


@app.post("/api/document/{doc_id}/inpaint/run")
def inpaint_run(doc_id: str, req: InpaintRunRequest) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    active_img = _get_active_image(sess)
    mask_img = _decode_mask_to_pil(req.mask_data_url, active_img.width, active_img.height, max(0, min(30, req.dilate_px)))
    feather_px = max(0, min(25, int(req.feather_px)))

    cfg, _ = _current_config()
    gem_keys = normalize_key_list(cfg.get("gemini_api_keys") or cfg.get("gemini_api_key"))

    eng = req.engine
    if eng == "auto":
        if gem_keys:
            eng = "gemini"
        elif cfg.get("cloudflare_account_id") and cfg.get("cloudflare_api_token"):
            eng = "cloudflare"
        elif cfg.get("replicate_api_key"):
            eng = "replicate"
        else:
            eng = "opencv"

    meta_note = ""
    if eng == "gemini":
        out, meta = inpaint_with_gemini(
            api_key=gem_keys,
            original_img=active_img,
            mask_img=mask_img,
            custom_prompt=req.custom_prompt,
            model=cfg.get("gemini_image_model", "auto"),
            feather_px=feather_px,
            return_meta=True,
        )
        meta_note = _format_provider_note(meta)
    elif eng == "cloudflare":
        out = inpaint_with_cloudflare(
            account_id=cfg.get("cloudflare_account_id", ""),
            api_token=cfg.get("cloudflare_api_token", ""),
            original_img=active_img,
            mask_img=mask_img,
            custom_prompt=req.custom_prompt,
            feather_px=feather_px,
        )
        meta_note = "Cloudflare Workers AI Inpainting"
    elif eng == "replicate":
        out = inpaint_with_replicate(
            api_key=cfg.get("replicate_api_key", ""),
            original_img=active_img,
            mask_img=mask_img,
            model_slug=cfg.get("replicate_inpaint_model", "allenhooo/lama"),
            custom_prompt=req.custom_prompt,
            feather_px=feather_px,
        )
        meta_note = "Replicate Inpainting"
    else:
        raw_cv = local_inpaint(active_img, mask_img, method="telea", radius=6)
        out = blend_inpainted_region(active_img, raw_cv, mask_img, feather_px=feather_px)
        meta_note = "OpenCV Telea (Offline)"

    sess.pending_inpaint_img = out
    return {
        "preview_data_url": _img_to_data_url(out, fmt="JPEG", quality=92),
        "provider_note": meta_note,
    }


@app.post("/api/document/{doc_id}/inpaint/apply")
def inpaint_apply(doc_id: str) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    if sess.pending_inpaint_img is None:
        raise HTTPException(status_code=400, detail="Chưa có kết quả xóa vật thể để áp dụng.")
    _commit_edit(sess, sess.pending_inpaint_img)
    return _serialize_session_state(sess)


# ---------------------------------------------------------------------------
# Mode 3: Saved Assets Library, Background Removal & Composite
# ---------------------------------------------------------------------------
@app.get("/api/assets")
def api_list_assets() -> Dict[str, Any]:
    return {"assets": list_saved_assets()}


@app.get("/api/assets/{name:path}")
def api_get_asset(name: str) -> Response:
    safe_name = _validate_asset_name(name)
    img = load_asset(safe_name)
    if img is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy mẫu.")
    buf = io.BytesIO()
    img.convert("RGBA").save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.post("/api/assets")
def api_save_asset(req: SaveAssetRequest) -> Dict[str, Any]:
    safe_name = _validate_asset_name(req.name)
    img = _data_url_to_img(req.image_data_url, mode="RGBA")
    saved_stem = save_asset(safe_name, img)
    return {"name": saved_stem, "assets": list_saved_assets()}


@app.delete("/api/assets/{name:path}")
def api_delete_asset(name: str) -> Dict[str, Any]:
    safe_name = _validate_asset_name(name)
    ok = delete_asset(safe_name)
    if not ok:
        raise HTTPException(status_code=404, detail="Không tìm thấy mẫu để xóa.")
    return {"deleted": safe_name, "assets": list_saved_assets()}


@app.post("/api/overlay/remove-bg")
def api_remove_bg(req: RemoveBgRequest) -> Dict[str, Any]:
    if req.image_data_url:
        src_img = _data_url_to_img(req.image_data_url, mode="RGBA")
    elif req.asset_name:
        safe = _validate_asset_name(req.asset_name)
        loaded = load_asset(safe)
        if loaded is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy mẫu.")
        src_img = loaded
    else:
        raise HTTPException(status_code=400, detail="Thiếu ảnh nguồn để tách nền.")

    cfg, _ = _current_config()
    if req.mode == "replicate_rmbg":
        cutout = remove_bg_with_replicate(
            api_key=cfg.get("replicate_api_key", ""),
            img=src_img,
            model_slug=cfg.get("replicate_rembg_model", "lucataco/remove-bg"),
        )
    else:
        mode = req.mode if req.mode in ("auto_light", "auto_color", "grabcut") else "auto_light"
        cutout = remove_background_smart(
            src_img,
            mode=mode,
            sensitivity=max(5, min(90, int(req.sensitivity))),
            feather=max(0, min(6, int(req.feather))),
        )
    if req.auto_trim:
        cutout = trim_transparent_borders(cutout)
    return {
        "cutout_data_url": _img_to_data_url(cutout, fmt="PNG"),
        "width": cutout.width,
        "height": cutout.height,
    }


def _render_overlay_result(sess: DocumentSession, req: OverlayRenderRequest) -> Image.Image:
    active_img = _get_active_image(sess)
    if req.image_data_url:
        ov_img = _data_url_to_img(req.image_data_url, mode="RGBA")
    elif req.asset_name:
        safe = _validate_asset_name(req.asset_name)
        loaded = load_asset(safe)
        if loaded is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy mẫu.")
        ov_img = loaded
    else:
        raise HTTPException(status_code=400, detail="Thiếu ảnh phụ để ghép.")

    clean_box = tuple(int(v) for v in req.clean_box) if req.clean_box and len(req.clean_box) == 4 else None
    return composite_overlay(
        base_img=active_img,
        overlay_rgba=ov_img,
        center_x=req.center_x,
        center_y=req.center_y,
        target_width=max(8, req.target_width),
        rotation_deg=req.rotation_deg,
        opacity_pct=req.opacity_pct,
        blend_mode=req.blend_mode,
        clean_box=clean_box,
    )


@app.post("/api/document/{doc_id}/overlay/preview")
def overlay_preview(doc_id: str, req: OverlayRenderRequest) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    out = _render_overlay_result(sess, req)
    return {"preview_data_url": _img_to_data_url(out, fmt="JPEG", quality=92)}


@app.post("/api/document/{doc_id}/overlay/apply")
def overlay_apply(doc_id: str, req: OverlayRenderRequest) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    out = _render_overlay_result(sess, req)
    _commit_edit(sess, out)
    return _serialize_session_state(sess)


# ---------------------------------------------------------------------------
# Mode 4: Eyedropper & Shapes
# ---------------------------------------------------------------------------
@app.post("/api/document/{doc_id}/tools/eyedropper")
def tools_eyedropper(doc_id: str, req: EyedropperRequest) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    active_img = _get_active_image(sess)
    rgb, hex_code = sample_color_at_point(active_img, req.x, req.y, radius=max(0, min(5, req.radius)))
    return {"rgb": list(rgb), "hex": hex_code}


@app.post("/api/document/{doc_id}/tools/shapes/preview")
def tools_shapes_preview(doc_id: str, req: ShapesRenderRequest) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    active_img = _get_active_image(sess)
    out = render_shapes_on_image(
        img=active_img,
        shapes=req.shapes,
        mode=req.mode,
        color_hex=_safe_hex(req.color_hex, "#FFFFFF"),
        auto_match_bg=req.auto_match_bg,
        stroke_width=max(1, min(32, req.stroke_width)),
        opacity_pct=max(5, min(100, req.opacity_pct)),
    )
    return {"preview_data_url": _img_to_data_url(out, fmt="JPEG", quality=92)}


@app.post("/api/document/{doc_id}/tools/shapes/apply")
def tools_shapes_apply(doc_id: str, req: ShapesRenderRequest) -> Dict[str, Any]:
    sess = _get_session(doc_id)
    active_img = _get_active_image(sess)
    out = render_shapes_on_image(
        img=active_img,
        shapes=req.shapes,
        mode=req.mode,
        color_hex=_safe_hex(req.color_hex, "#FFFFFF"),
        auto_match_bg=req.auto_match_bg,
        stroke_width=max(1, min(32, req.stroke_width)),
        opacity_pct=max(5, min(100, req.opacity_pct)),
    )
    _commit_edit(sess, out)
    return _serialize_session_state(sess)


# ---------------------------------------------------------------------------
# Custom Fonts
# ---------------------------------------------------------------------------
@app.get("/api/fonts")
def api_list_fonts() -> Dict[str, Any]:
    return {"fonts": available_fonts()}


@app.post("/api/fonts/upload")
async def api_upload_font(file: UploadFile = File(...)) -> Dict[str, Any]:
    safe_filename = _validate_font_filename(file.filename)
    data = await file.read()
    if not data or len(data) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File font trống hoặc vượt quá 20 MB.")
    try:
        disp_name = register_custom_font(safe_filename, data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"font_name": disp_name, "fonts": available_fonts()}


# ---------------------------------------------------------------------------
# Static Frontend Serving (`web-ui/dist`) with Traversal Guard
# ---------------------------------------------------------------------------
@app.get("/{full_path:path}")
def serve_spa(full_path: str) -> Response:
    if full_path.startswith("api/") or full_path == "api" or full_path == "health":
        raise HTTPException(status_code=404, detail="Not found")
    if "\x00" in full_path or ".." in full_path.split("/"):
        raise HTTPException(status_code=400, detail="Đường dẫn không hợp lệ.")
    if not DIST_DIR.exists():
        return JSONResponse(
            status_code=200,
            content={
                "status": "api_ready",
                "message": "web-ui/dist chưa được build. Hãy chạy start_web_ui.ps1 hoặc Vite dev server.",
            },
        )

    dist_root = DIST_DIR.resolve()
    rel = full_path.lstrip("/")
    if rel:
        candidate = (dist_root / rel).resolve()
        if not candidate.is_relative_to(dist_root):
            raise HTTPException(status_code=400, detail="Đường dẫn không hợp lệ.")
        if candidate.is_file():
            return FileResponse(candidate)

    index_file = (dist_root / "index.html").resolve()
    if index_file.is_file() and index_file.is_relative_to(dist_root):
        return FileResponse(index_file)
    raise HTTPException(status_code=404, detail="index.html not found")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api_server:app", host="127.0.0.1", port=8766, reload=False)
