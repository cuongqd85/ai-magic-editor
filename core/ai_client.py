"""AI Client for Gemini API (multi-key + multi-model automatic fallback),
Free OpenAI-compatible Vision backups (GitHub Models / OpenRouter / Groq / Custom),
Cloudflare Workers AI Free Inpainting, and Replicate REST API.

Handles:
1. Precision Text Region OCR & Style Analysis (Vision + CV exact color/size/baseline)
2. PDFSimpli-style Natural Language Command Planner (Text-Layer PDFs & Scanned Images)
3. Page / ROI Region Scanner (scan all editable text blocks so user can pick which to change)
4. AI Smart Image Placement Planner (paste/attach a stamp, signature, logo, photo -> AI proposes exact placement)
5. Direct Visual Command Execution & Smart Inpainting (Gemini / Cloudflare / Replicate)
6. Live API key connectivity verification & dynamic available-model discovery
"""

from __future__ import annotations

import base64
import io
import json
import re
import time
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

import numpy as np
import requests
from PIL import Image

from core.config_store import (
    GITHUB_MODELS_BASE_URL,
    GITHUB_VISION_MODELS,
    GROQ_BASE_URL,
    GROQ_VISION_MODELS,
    OPENROUTER_BASE_URL,
    OPENROUTER_VISION_MODELS,
    mask_api_key,
    normalize_key_list,
)
from core.fonts import map_ai_family_to_font
from core.image_ops import (
    analyze_box_typography_cv,
    blend_inpainted_region,
    deskew_image_with_matrix,
    detect_global_document_angle,
    map_box_affine,
)

T = TypeVar("T")

GEMINI_VISION_FALLBACK_ORDER: Tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
)

# For box_2d localization on images: prefer full Gemini Flash tiers BEFORE flash-lite!
GEMINI_LOCALIZATION_FALLBACK_ORDER: Tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)

GEMINI_IMAGE_FALLBACK_ORDER: Tuple[str, ...] = (
    "gemini-3.1-flash-lite-image",
    "gemini-3.1-flash-image",
    "gemini-3-pro-image",
    "gemini-nano-banana-3",
    "gemini-nano-banana-2.1",
)

# Runtime caches: discovered live models (30m), sticky last-working model, and cooldown for 503/504/404 models
_LIVE_MODELS_CACHE: Dict[str, Tuple[float, List[str], List[str]]] = {}
_LAST_GOOD_GEMINI_MODEL: Dict[str, str] = {}
_MODEL_COOLDOWN_UNTIL: Dict[str, float] = {}


class AIClientError(RuntimeError):
    """Raised when an AI provider call fails with an actionable user message."""


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _pil_to_jpeg_bytes(img: Image.Image, max_side: int = 1600, quality: int = 90) -> Tuple[bytes, Tuple[int, int]]:
    im = img.convert("RGB")
    scale = min(max_side / max(1, im.width), max_side / max(1, im.height), 1.0)
    if scale < 1.0:
        im = im.resize(
            (max(64, int(round(im.width * scale))), max(64, int(round(im.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue(), im.size


def _pil_to_data_uri(img: Image.Image, fmt: str = "PNG", quality: int = 90) -> str:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _bytes_to_data_uri(raw: bytes, mime: str = "image/jpeg") -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def _extract_json_block(text: str) -> Dict[str, Any]:
    """Robustly parse a JSON object from LLM text output."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(1)
    return json.loads(cleaned)


def _is_model_level_error(exc: Exception) -> bool:
    """Return True if the error is model-wide (503 high demand / 504 deadline / 404 deprecated)
    so we immediately switch to the next working model instead of trying all keys on the same broken model.
    """
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(
        m in msg
        for m in (
            "503",
            "504",
            "unavailable",
            "high demand",
            "overloaded",
            "deadline",
            "timed out",
            "timeout",
            "404",
            "not_found",
            "not found",
            "no longer available",
            "is not supported",
        )
    )


def _is_permanent_model_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(m in msg for m in ("404", "not_found", "no longer available", "is not supported"))


def _summarize_short_error(exc: Exception) -> str:
    txt = str(exc).strip().replace("\n", " ")
    if "503" in txt or "UNAVAILABLE" in txt or "high demand" in txt.lower():
        return "503 Model quá tải tạm thời"
    if "504" in txt or "DEADLINE_EXCEEDED" in txt or "timeout" in txt.lower():
        return "504 Model phản hồi quá lâu"
    if "429" in txt or "RESOURCE_EXHAUSTED" in txt:
        return "429 Hết hạn mức (Quota Exceeded)"
    if "401" in txt or "403" in txt or "API_KEY_INVALID" in txt:
        return "Lỗi xác thực Key (401/403)"
    if "404" in txt or "NOT_FOUND" in txt or "no longer available" in txt.lower():
        return "Model không còn hỗ trợ (404)"
    return txt[:160]


def _extract_version_tuple(model_name: str) -> Tuple[int, int]:
    m = re.search(r"gemini-(\d+)(?:\.(\d+))?", model_name.lower())
    if m:
        return int(m.group(1)), int(m.group(2) or 0)
    m2 = re.search(r"nano-banana-(\d+)(?:\.(\d+))?", model_name.lower())
    if m2:
        return int(m2.group(1)), int(m2.group(2) or 0)
    return (0, 0)


def _is_deprecated_legacy_gemini(model_name: str) -> bool:
    """Filter out legacy <=2.5 models from auto-discovery (Google deprecated 2.5 for new AQ keys)."""
    maj, min_v = _extract_version_tuple(model_name)
    if maj > 0 and (maj < 3):
        return True
    return False


def _rank_vision_model(name: str) -> Tuple[int, int, int, int]:
    low = name.lower()
    maj, min_v = _extract_version_tuple(low)
    # Prioritize fast reliable flash-lite & latest flash tiers on Gemini 3.x+
    is_latest_alias = 1 if "latest" in low else 0
    is_flash_lite = 1 if "flash-lite" in low else 0
    is_flash = 1 if "flash" in low else 0
    return (is_latest_alias, is_flash_lite, is_flash, maj * 100 + min_v)


def _rank_vision_model_localization(name: str) -> Tuple[int, int, int, int]:
    """Rank Gemini models for high-accuracy `box_2d` coordinate localization:
    full Gemini Flash > Pro > flash-lite (higher spatial precision than flash-lite).
    """
    low = name.lower()
    maj, min_v = _extract_version_tuple(low)
    is_full_flash = 1 if ("flash" in low and "lite" not in low) else 0
    is_pro = 1 if "pro" in low else 0
    is_not_lite = 0 if "lite" in low else 1
    return (is_full_flash, is_not_lite, is_pro, maj * 100 + min_v)


def _is_quota_zero_free_tier_error(exc: Exception) -> bool:
    """Detect Gemini Image Generation/Edit Free Tier quota=0 (429 RESOURCE_EXHAUSTED)."""
    msg = f"{type(exc).__name__}: {exc}".lower()
    has_429 = ("429" in msg) or ("resource_exhausted" in msg) or ("quota" in msg)
    if not has_429:
        return False
    return any(
        m in msg
        for m in (
            "limit: 0",
            "limit:0",
            "free_tier",
            "free tier",
            "quota",
            "resource_exhausted",
            "429",
        )
    )


def _rank_image_model(name: str) -> Tuple[int, int, int]:
    low = name.lower()
    maj, min_v = _extract_version_tuple(low)
    is_flash_image = 1 if "flash" in low and "image" in low else 0
    is_image = 1 if "image" in low else 0
    return (is_flash_image, is_image, maj * 100 + min_v)


def _discover_live_gemini_models_cached(keys: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Query `client.models.list()` once per 30 minutes to get live supported latest models."""
    if not keys:
        return [], []
    cache_key = mask_api_key(keys[0])
    now = time.time()
    cached = _LIVE_MODELS_CACHE.get(cache_key)
    if cached and (now - cached[0]) < 1800.0:
        return cached[1], cached[2]

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=keys[0], http_options=types.HttpOptions(timeout=8000))
        v_raw: List[str] = []
        i_raw: List[str] = []
        for m in client.models.list():
            name = str(getattr(m, "name", "") or "")
            if name.startswith("models/"):
                name = name[len("models/") :]
            low = name.lower()
            if "gemini" not in low:
                continue
            if any(skip in low for skip in ("embedding", "aqa", "tts", "live", "native-audio", "omni")):
                continue
            if _is_deprecated_legacy_gemini(name):
                continue
            if "image" in low or "nano-banana" in low:
                i_raw.append(name)
            else:
                v_raw.append(name)

        v_sorted = sorted(set(v_raw), key=_rank_vision_model, reverse=True)
        i_sorted = sorted(set(i_raw), key=_rank_image_model, reverse=True)
        _LIVE_MODELS_CACHE[cache_key] = (now, v_sorted, i_sorted)
        return v_sorted, i_sorted
    except Exception:
        return [], []


def _build_model_chain(
    primary: str,
    defaults: Sequence[str],
    live_models: Sequence[str] = (),
    kind: str = "vision",
) -> List[str]:
    """Build an intelligent ordered model chain:
    - If `primary` is `'auto'` (or empty/legacy 2.5), automatically prioritizes the sticky
      last-working model -> live latest supported models -> static 3.x fallbacks!
    - Moves temporarily cooled-down (503/504) models to the end and skips 404 models.
    """
    chain: List[str] = []
    p_clean = (primary or "").strip()
    is_auto = (not p_clean) or p_clean.lower() in ("auto", "latest", "gemini-flash-latest")

    if not is_auto:
        chain.append(p_clean)

    # Sticky last-working model goes first in auto mode -> instant <1s response!
    sticky = _LAST_GOOD_GEMINI_MODEL.get(kind)
    if sticky and sticky not in chain:
        chain.append(sticky)

    for m in live_models:
        if m not in chain:
            chain.append(m)
    for m in defaults:
        if m not in chain:
            chain.append(m)

    now = time.time()
    healthy: List[str] = []
    cooling: List[str] = []
    for m in chain:
        until = _MODEL_COOLDOWN_UNTIL.get(m, 0.0)
        if until <= now:
            healthy.append(m)
        elif (until - now) < 3600.0:
            # Temporary 503/504 cooldown: keep at the tail as last resort
            cooling.append(m)
        # Else (>=1h cooldown = permanent 404): drop from auto chain unless explicitly chosen
        elif not is_auto and m == p_clean:
            cooling.append(m)

    return healthy + cooling or chain


def _run_gemini_with_fallback(
    api_keys: str | Sequence[str],
    call_fn: Callable[[Any, str], T],
    primary_model: str,
    fallback_models: Sequence[str] = GEMINI_VISION_FALLBACK_ORDER,
    operation_label: str = "Gemini API",
    kind: str = "vision",
    timeout_ms: int = 28000,
) -> Tuple[T, Dict[str, Any]]:
    """Execute a `google-genai` call across auto-discovered latest live models AND backup API keys.
    - Automatically discovers latest supported models via `client.models.list()` when `primary_model='auto'`.
    - Fails fast on 503/504/404 and caches the sticky working model for instant follow-up calls!
    """
    keys = normalize_key_list(api_keys)
    if not keys:
        raise AIClientError(
            "Chưa có Gemini API Key. Vui lòng nhập Gemini Key hoặc Key dự phòng (GitHub Models / OpenRouter / Groq) ở Sidebar."
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise AIClientError(f"Chưa cài thư viện google-genai: {exc}") from exc

    live_v, live_i = _discover_live_gemini_models_cached(keys) if kind in ("vision", "vision_loc", "image") else ([], [])
    if kind == "image":
        live_list = live_i
    elif kind == "vision_loc":
        live_list = sorted(live_v, key=_rank_vision_model_localization, reverse=True)
    else:
        live_list = live_v
    models_to_try = _build_model_chain(primary_model, fallback_models, live_models=live_list, kind=kind)
    errors: List[str] = []
    saw_quota_zero_image = False
    now = time.time()

    for m_idx, mdl in enumerate(models_to_try):
        for k_idx, key in enumerate(keys, start=1):
            try:
                client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=timeout_ms))
                result = call_fn(client, mdl)
                if kind in ("vision", "vision_loc", "image"):
                    _LAST_GOOD_GEMINI_MODEL[kind] = mdl
                meta = {
                    "provider": "gemini",
                    "used_model": mdl,
                    "used_key_index": k_idx,
                    "total_keys": len(keys),
                    "used_key_masked": mask_api_key(key),
                    "fallback_triggered": (k_idx > 1 or m_idx > 0),
                    "model_fallback_triggered": m_idx > 0,
                    "previous_errors": errors,
                }
                return result, meta
            except Exception as exc:
                if kind == "image" and _is_quota_zero_free_tier_error(exc):
                    saw_quota_zero_image = True
                short_err = _summarize_short_error(exc)
                errors.append(f"{mdl} [Key {k_idx}]: {short_err}")
                if _is_permanent_model_error(exc):
                    _MODEL_COOLDOWN_UNTIL[mdl] = now + 86400.0  # 24h skip for 404 deprecated models
                    break
                if _is_model_level_error(exc):
                    _MODEL_COOLDOWN_UNTIL[mdl] = now + 300.0  # 5m cooldown for 503/504 overloaded models
                    break
                continue

    detail = " | ".join(errors[-5:])
    if kind == "image" and saw_quota_zero_image:
        raise AIClientError(
            "🚫 Gemini Image Edit bị chặn 429 Free Tier (quota = 0): Google hiện khóa tính năng "
            "tạo/chỉnh ảnh trực tiếp (Image Generation/Edit) trên gói Free chưa bật Billing.\n\n"
            "💡 Giải pháp miễn phí ngay lập tức:\n"
            "1) Dùng nút **✨ Thực thi Lệnh AI (Khớp chữ v3.0 — Auto-Deskew + Xóa nền Gradient + 2-Pass)** "
            "để sửa chữ miễn phí, sắc nét 100% không cần Gemini Image Edit.\n"
            "2) Hoặc cấu hình **☁️ Cloudflare Workers AI Free (10.000 neurons/ngày)** ở Sidebar "
            "(mục AI Miễn phí) để xóa vật thể / Inpaint miễn phí.\n"
            "3) Hoặc bật Billing cho Google AI Studio Project nếu muốn mở khóa Gemini Image Edit.\n"
            f"(Chi tiết API: {detail})"
        )
    raise AIClientError(
        f"Lỗi {operation_label} (đã thử {len(models_to_try)} model × {len(keys)} Key): {detail}. "
        "Gợi ý: Hãy thêm 1 Key dự phòng miễn phí (GitHub Models / OpenRouter / Groq) ở Sidebar để tự động thay thế."
    )


def _call_openai_compat_vision(
    api_key: str,
    base_url: str,
    model: str,
    prompt: str,
    image_data_uris: Sequence[str],
    expect_json: bool = True,
    timeout_sec: int = 75,
) -> Tuple[str, Dict[str, Any]]:
    """Call any OpenAI-compatible Vision API (GitHub Models, OpenRouter, Groq, OpenAI, Custom)."""
    key = (api_key or "").strip()
    if not key:
        raise AIClientError("Chưa cấu hình Backup Vision API Key.")

    url_base = (base_url or "https://models.github.ai/inference").strip().rstrip("/")
    endpoint = url_base if url_base.endswith("/chat/completions") else f"{url_base}/chat/completions"

    headers: Dict[str, str] = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    if "openrouter.ai" in url_base.lower():
        headers["HTTP-Referer"] = "https://github.com/cuongqd85/ai-magic-editor"
        headers["X-Title"] = "AI MAGIC EDITOR"

    content_parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    for uri in image_data_uris:
        content_parts.append({"type": "image_url", "image_url": {"url": uri}})

    body: Dict[str, Any] = {
        "model": model.strip(),
        "messages": [{"role": "user", "content": content_parts}],
        "temperature": 0.1,
    }
    if expect_json:
        body["response_format"] = {"type": "json_object"}

    resp = requests.post(endpoint, headers=headers, json=body, timeout=timeout_sec)
    # Retry once without `response_format` if a provider/model rejects json_object mode
    if resp.status_code == 400 and expect_json:
        body.pop("response_format", None)
        resp = requests.post(endpoint, headers=headers, json=body, timeout=timeout_sec)

    if resp.status_code not in (200, 201):
        raise AIClientError(f"Backup Vision API ({model}) HTTP {resp.status_code}: {resp.text[:260]}")

    payload = resp.json()
    choices = payload.get("choices") or []
    if not choices:
        raise AIClientError(f"Backup Vision API ({model}) không trả về nội dung.")
    msg = choices[0].get("message") or {}
    txt = msg.get("content") or ""
    if isinstance(txt, list):
        txt = "".join(str(p.get("text", "")) for p in txt if isinstance(p, dict))
    txt = str(txt).strip()
    if not txt:
        raise AIClientError(f"Backup Vision API ({model}) trả về rỗng.")

    meta = {
        "provider": "backup_openai_compat",
        "used_model": model,
        "used_key_masked": mask_api_key(key),
        "fallback_triggered": True,
    }
    return txt, meta


def _run_openai_provider_with_model_fallback(
    provider_id: str,
    provider_label: str,
    api_key: str,
    base_url: str,
    primary_model: str,
    fallback_models: Sequence[str],
    prompt: str,
    image_data_uris: Sequence[str],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    models = _build_model_chain(primary_model, fallback_models)
    errors: List[str] = []
    for idx, mdl in enumerate(models):
        try:
            raw_txt, meta = _call_openai_compat_vision(
                api_key=api_key,
                base_url=base_url,
                model=mdl,
                prompt=prompt,
                image_data_uris=image_data_uris,
                expect_json=True,
            )
            data = _extract_json_block(raw_txt)
            meta["provider"] = provider_id
            meta["provider_label"] = provider_label
            meta["model_fallback_triggered"] = idx > 0
            return data, meta
        except Exception as exc:
            errors.append(f"{mdl}: {str(exc)[:110]}")
            # Auth error -> no point trying other models on the same provider
            if any(code in str(exc) for code in ("HTTP 401", "HTTP 403")):
                break
            continue
    raise AIClientError(f"{provider_label}: {' | '.join(errors[-3:])}")


def _run_vision_json_smart(
    api_keys: str | Sequence[str],
    gemini_model: str,
    prompt: str,
    images_bytes_and_mime: Sequence[Tuple[bytes, str]],
    backup_cfg: Optional[Dict[str, Any]] = None,
    operation_label: str = "AI Vision",
    task_type: str = "general",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Unified multi-provider Vision JSON executor supporting BOTH:
    - Direct user selection: `gemini` | `github` | `openrouter` | `groq` | `custom`
    - Automatic task-aware failover chain (`auto`):
      * `task_type="localization"` (`box_2d` coordinate tasks on images):
        GitHub Models (GPT-4o) -> OpenRouter (Qwen2.5-VL-72B) -> Gemini (Full Flash -> flash-lite) -> Groq -> Custom!
      * `task_type="general"` (PDF line planner, cropped-box OCR):
        Gemini (auto-latest) -> GitHub Models -> OpenRouter -> Groq -> Custom!
    """
    bcfg = backup_cfg or {}
    mode = str(bcfg.get("vision_provider_mode", "auto")).strip().lower()
    is_loc = (task_type or "general").strip().lower() == "localization"

    has_gemini = bool(normalize_key_list(api_keys))
    gh_key = str(bcfg.get("github_models_key", "")).strip()
    gh_model = str(bcfg.get("github_models_model", "openai/gpt-4o")).strip() or "openai/gpt-4o"
    or_key = str(bcfg.get("openrouter_api_key", "")).strip()
    or_model = str(bcfg.get("openrouter_model", "qwen/qwen2.5-vl-72b-instruct:free")).strip() or "qwen/qwen2.5-vl-72b-instruct:free"
    gq_key = str(bcfg.get("groq_api_key", "")).strip()
    gq_model = str(bcfg.get("groq_model", "meta-llama/llama-4-scout-17b-16e-instruct")).strip() or "meta-llama/llama-4-scout-17b-16e-instruct"
    cu_key = str(bcfg.get("custom_vision_api_key", "")).strip()
    cu_url = str(bcfg.get("custom_vision_base_url", "")).strip()
    cu_model = str(bcfg.get("custom_vision_model", "")).strip()

    uris_cache: Optional[List[str]] = None

    def _get_uris() -> List[str]:
        nonlocal uris_cache
        if uris_cache is None:
            uris_cache = [_bytes_to_data_uri(raw, mime) for raw, mime in images_bytes_and_mime]
        return uris_cache

    def _run_gemini() -> Tuple[Dict[str, Any], Dict[str, Any]]:
        try:
            from google.genai import types
        except ImportError as exc:
            raise AIClientError(f"Chưa cài thư viện google-genai: {exc}") from exc

        parts = [types.Part.from_bytes(data=raw, mime_type=mime) for raw, mime in images_bytes_and_mime]
        parts.append(prompt)

        def _invoke(client: Any, mdl: str) -> Any:
            return client.models.generate_content(
                model=mdl,
                contents=parts,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )

        resp, meta = _run_gemini_with_fallback(
            api_keys=api_keys,
            call_fn=_invoke,
            primary_model=gemini_model,
            fallback_models=GEMINI_LOCALIZATION_FALLBACK_ORDER if is_loc else GEMINI_VISION_FALLBACK_ORDER,
            operation_label=operation_label,
            kind="vision_loc" if is_loc else "vision",
        )
        raw_txt = getattr(resp, "text", None) or ""
        if not raw_txt:
            raise AIClientError("Gemini không trả về dữ liệu văn bản.")
        meta["provider_label"] = "Gemini"
        return _extract_json_block(raw_txt), meta

    def _run_github() -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if not gh_key:
            raise AIClientError("Chưa nhập GitHub Models Key (Fine-grained PAT quyền Models: Read-only).")
        return _run_openai_provider_with_model_fallback(
            provider_id="github",
            provider_label="GitHub Models",
            api_key=gh_key,
            base_url=GITHUB_MODELS_BASE_URL,
            primary_model=gh_model,
            fallback_models=GITHUB_VISION_MODELS,
            prompt=prompt,
            image_data_uris=_get_uris(),
        )

    def _run_openrouter() -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if not or_key:
            raise AIClientError("Chưa nhập OpenRouter API Key (lấy miễn phí tại openrouter.ai/keys).")
        return _run_openai_provider_with_model_fallback(
            provider_id="openrouter",
            provider_label="OpenRouter",
            api_key=or_key,
            base_url=OPENROUTER_BASE_URL,
            primary_model=or_model,
            fallback_models=OPENROUTER_VISION_MODELS,
            prompt=prompt,
            image_data_uris=_get_uris(),
        )

    def _run_groq() -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if not gq_key:
            raise AIClientError("Chưa nhập Groq API Key.")
        return _run_openai_provider_with_model_fallback(
            provider_id="groq",
            provider_label="Groq",
            api_key=gq_key,
            base_url=GROQ_BASE_URL,
            primary_model=gq_model,
            fallback_models=GROQ_VISION_MODELS,
            prompt=prompt,
            image_data_uris=_get_uris(),
        )

    def _run_custom() -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if not (cu_key and cu_url and cu_model):
            raise AIClientError("Chưa cấu hình đầy đủ Custom Vision API (Key, Base URL, Model).")
        return _run_openai_provider_with_model_fallback(
            provider_id="custom",
            provider_label="Custom Vision",
            api_key=cu_key,
            base_url=cu_url,
            primary_model=cu_model,
            fallback_models=(),
            prompt=prompt,
            image_data_uris=_get_uris(),
        )

    # Direct single-provider choice by user
    direct_map: Dict[str, Callable[[], Tuple[Dict[str, Any], Dict[str, Any]]]] = {
        "gemini": _run_gemini,
        "github": _run_github,
        "openrouter": _run_openrouter,
        "groq": _run_groq,
        "custom": _run_custom,
    }
    if mode in direct_map:
        return direct_map[mode]()

    # Automatic task-aware failover chain
    candidates: List[Tuple[str, Callable[[], Tuple[Dict[str, Any], Dict[str, Any]]]]] = []
    if is_loc:
        # High-precision box_2d localization priority: GitHub GPT-4o -> OpenRouter Qwen-VL-72B -> Gemini Full Flash -> Groq -> Custom
        if gh_key:
            candidates.append(("GitHub Models", _run_github))
        if or_key:
            candidates.append(("OpenRouter", _run_openrouter))
        if has_gemini:
            candidates.append(("Gemini", _run_gemini))
        if gq_key:
            candidates.append(("Groq", _run_groq))
        if cu_key and cu_url and cu_model:
            candidates.append(("Custom", _run_custom))
    else:
        # General OCR & PDF line planner: Gemini auto-latest first for speed
        if has_gemini:
            candidates.append(("Gemini", _run_gemini))
        if gh_key:
            candidates.append(("GitHub Models", _run_github))
        if or_key:
            candidates.append(("OpenRouter", _run_openrouter))
        if gq_key:
            candidates.append(("Groq", _run_groq))
        if cu_key and cu_url and cu_model:
            candidates.append(("Custom", _run_custom))

    if not candidates:
        raise AIClientError(
            "Chưa có API Key nào (Gemini, GitHub Models, OpenRouter hoặc Groq). Vui lòng nhập ít nhất 1 Key ở Sidebar."
        )

    errs: List[str] = []
    for idx_p, (label, runner) in enumerate(candidates):
        try:
            data, meta = runner()
            if idx_p > 0:
                meta["provider_fallback_triggered"] = True
                meta["fallback_triggered"] = True
            else:
                # Primary selected provider succeeded cleanly
                meta["fallback_triggered"] = bool(meta.get("model_fallback_triggered", False))
            return data, meta
        except Exception as exc:
            errs.append(f"[{label}] {str(exc)[:140]}")
            continue

    raise AIClientError(f"Lỗi {operation_label} trên toàn bộ {len(candidates)} nhà cung cấp: {' || '.join(errs)}")


def test_gemini_keys(
    api_keys: str | Sequence[str],
    model: str = "auto",
) -> List[Dict[str, Any]]:
    """Test each configured Gemini key individually (auto-picking latest live working model when `model='auto'`)."""
    keys = normalize_key_list(api_keys)
    if not keys:
        return []

    from google import genai
    from google.genai import types

    live_v, _ = _discover_live_gemini_models_cached(keys)
    chain = _build_model_chain(model, GEMINI_VISION_FALLBACK_ORDER, live_models=live_v, kind="vision")

    results: List[Dict[str, Any]] = []
    for idx, key in enumerate(keys, start=1):
        last_err = ""
        ok_mdl = ""
        ok_txt = ""
        for mdl in chain[:4]:
            try:
                client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=15000))
                resp = client.models.generate_content(
                    model=mdl,
                    contents="Reply with exact word: OK",
                )
                ok_mdl = mdl
                ok_txt = (getattr(resp, "text", None) or "").strip()
                _LAST_GOOD_GEMINI_MODEL["vision"] = mdl
                break
            except Exception as exc:
                last_err = f"{mdl}: {_summarize_short_error(exc)}"
                if _is_model_level_error(exc):
                    continue
                break
        if ok_mdl:
            results.append(
                {
                    "index": idx,
                    "masked": mask_api_key(key),
                    "ok": True,
                    "detail": f"Kết nối thành công (`{ok_mdl}`) → {ok_txt[:24] or 'OK'}",
                }
            )
        else:
            results.append(
                {
                    "index": idx,
                    "masked": mask_api_key(key),
                    "ok": False,
                    "detail": last_err or "Không kết nối được",
                }
            )
    return results


def test_backup_vision_key(api_key: str, base_url: str, model: str) -> Tuple[bool, str]:
    """Test connectivity of a free backup OpenAI-compatible Vision API key."""
    try:
        key = (api_key or "").strip()
        if not key:
            return False, "Chưa nhập Backup Vision Key."
        url_base = (base_url or "").strip().rstrip("/")
        endpoint = url_base if url_base.endswith("/chat/completions") else f"{url_base}/chat/completions"
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        if "openrouter.ai" in url_base.lower():
            headers["HTTP-Referer"] = "https://github.com/cuongqd85/ai-magic-editor"
            headers["X-Title"] = "AI MAGIC EDITOR"
        resp = requests.post(
            endpoint,
            headers=headers,
            json={"model": model.strip(), "messages": [{"role": "user", "content": "Reply with exact word: OK"}], "max_tokens": 12},
            timeout=25,
        )
        if resp.status_code not in (200, 201):
            return False, f"HTTP {resp.status_code}: {resp.text[:180]}"
        txt = ((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content", "OK")
        return True, f"Kết nối thành công ({model}) → {str(txt).strip()[:24]}"
    except Exception as exc:
        return False, str(exc)[:180]


def list_available_gemini_models(api_keys: str | Sequence[str]) -> Tuple[List[str], List[str]]:
    """Query Google GenAI API for available vision/text models and image-edit models."""
    def _invoke(client: Any, _mdl: str) -> Tuple[List[str], List[str]]:
        vision_models: List[str] = []
        image_models: List[str] = []
        for m in client.models.list():
            name = str(getattr(m, "name", "") or "")
            if name.startswith("models/"):
                name = name[len("models/") :]
            if "gemini" not in name.lower():
                continue
            low = name.lower()
            if any(skip in low for skip in ("embedding", "aqa", "tts", "live", "native-audio")):
                continue
            if "image" in low:
                image_models.append(name)
            else:
                vision_models.append(name)
        return sorted(set(vision_models), reverse=True), sorted(set(image_models), reverse=True)

    (v_list, i_list), _ = _run_gemini_with_fallback(
        api_keys, _invoke, primary_model="list", fallback_models=(), operation_label="List Gemini Models", kind="meta"
    )
    v_clean = sorted([m for m in v_list if not _is_deprecated_legacy_gemini(m)], key=_rank_vision_model, reverse=True)
    i_clean = sorted([m for m in i_list if not _is_deprecated_legacy_gemini(m)], key=_rank_image_model, reverse=True)
    return v_clean or v_list, i_clean or i_list


def _compute_context_crop(
    img: Image.Image,
    mask: Image.Image,
    min_pad: int = 180,
) -> Tuple[Tuple[int, int, int, int], Image.Image, Image.Image]:
    """Crop a generous context window around the masked region to preserve full DPI sharpness."""
    mask_l = mask.convert("L")
    if mask_l.size != img.size:
        mask_l = mask_l.resize(img.size, Image.Resampling.NEAREST)
    bbox = mask_l.getbbox()
    if not bbox:
        raise AIClientError("Chưa phát hiện vùng tô mask. Vui lòng dùng cọ hoặc khung chọn vùng cần xóa.")

    mx1, my1, mx2, my2 = bbox
    mw, mh = mx2 - mx1, my2 - my1
    w, h = img.size

    if (w <= 1280 and h <= 1280) or (mw * mh > 0.45 * w * h):
        return (0, 0, w, h), img.convert("RGB"), mask_l

    pad_x = max(min_pad, int(mw * 1.4))
    pad_y = max(min_pad, int(mh * 1.4))
    cx1 = max(0, mx1 - pad_x)
    cy1 = max(0, my1 - pad_y)
    cx2 = min(w, mx2 + pad_x)
    cy2 = min(h, my2 + pad_y)

    if cx2 - cx1 < 384 and w >= 384:
        extra = (384 - (cx2 - cx1)) // 2 + 1
        cx1 = max(0, cx1 - extra)
        cx2 = min(w, cx2 + extra)
    if cy2 - cy1 < 384 and h >= 384:
        extra = (384 - (cy2 - cy1)) // 2 + 1
        cy1 = max(0, cy1 - extra)
        cy2 = min(h, cy2 + extra)

    crop_box = (cx1, cy1, cx2, cy2)
    return crop_box, img.convert("RGB").crop(crop_box), mask_l.crop(crop_box)


def _create_magenta_overlay(img_rgb: Image.Image, mask_l: Image.Image) -> Image.Image:
    arr = np.asarray(img_rgb.convert("RGB")).copy()
    m = np.asarray(mask_l.convert("L")) > 127
    arr[m] = [255, 0, 255]
    return Image.fromarray(arr, mode="RGB")


def analyze_text_region_gemini(
    api_key: str | Sequence[str],
    full_img: Image.Image,
    box: Tuple[int, int, int, int],
    model: str = "gemini-2.5-flash",
    backup_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """OCR + font classification via Gemini (multi-model fallback) or Backup Vision,
    combined with CV pixel analysis (`analyze_box_typography_cv`) for exact color/size/baseline!
    """
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad = max(8, int(min(bw, bh) * 0.14))
    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(full_img.width, x2 + pad)
    cy2 = min(full_img.height, y2 + pad)
    crop = full_img.convert("RGB").crop((cx1, cy1, cx2, cy2))
    crop_png = _pil_to_png_bytes(crop)

    prompt = f"""Analyze the text inside this cropped document/image carefully.
Focus ONLY on the primary text inside the crop ({bw}x{bh} px selection).
Return ONLY a valid JSON object (no markdown, no extra text) with these exact keys:
{{
  "text": "<exact text recognized, preserving Vietnamese diacritics, punctuation, and newlines if multiline>",
  "font_family": "<closest match from: Times New Roman, Arial, Calibri, Cambria, Tahoma, Segoe UI, Georgia, Verdana, Roboto, Noto Serif, Noto Sans, Courier New, Consolas, serif, sans-serif, monospace>",
  "bold": <true or false>,
  "italic": <true or false>,
  "alignment": "<one of: left, center, right>",
  "rotation_deg": <float clockwise rotation in degrees, 0.0 if horizontal>
}}
Note: Official Vietnamese documents/contracts/forms most often use "Times New Roman" or "Arial"/"Calibri"/"Tahoma"."""

    data, meta = _run_vision_json_smart(
        api_keys=api_key,
        gemini_model=model,
        prompt=prompt,
        images_bytes_and_mime=[(crop_png, "image/png")],
        backup_cfg=backup_cfg,
        operation_label="AI Vision OCR",
    )

    recognized_text = unicodedata.normalize("NFC", str(data.get("text", "")))
    raw_family = str(data.get("font_family", "Times New Roman"))
    mapped_font = map_ai_family_to_font(raw_family)
    is_bold = bool(data.get("bold", False))
    is_italic = bool(data.get("italic", False))

    try:
        rot = float(data.get("rotation_deg", 0.0))
    except Exception:
        rot = 0.0
    rot = max(-180.0, min(180.0, rot))
    if abs(rot) < 0.8:
        rot = 0.0

    cv_info = analyze_box_typography_cv(
        img=full_img,
        box=box,
        known_text=recognized_text,
        font_name=mapped_font,
        bold=is_bold,
        italic=is_italic,
    )

    cv_rot = float(cv_info.get("rotation_deg", 0.0))
    eff_rot = cv_rot if abs(cv_rot) >= 1.2 else rot

    align = str(data.get("alignment", cv_info["alignment"])).lower()
    if align not in ("left", "center", "right"):
        align = cv_info["alignment"]

    return {
        "text": recognized_text,
        "font_family": raw_family,
        "font_name": mapped_font,
        "bold": is_bold,
        "italic": is_italic,
        "font_size_px": int(cv_info["font_size_px"]),
        "text_color_hex": str(cv_info["text_color_hex"]),
        "bg_color_hex": str(cv_info["bg_color_hex"]),
        "alignment": align,
        "rotation_deg": eff_rot,
        "ink_box": cv_info["ink_box"],
        "baseline_y": cv_info["baseline_y"],
        "est_noise": cv_info["est_noise"],
        "est_blur": cv_info["est_blur"],
        "source": f"{meta.get('provider', 'gemini')}+cv",
        "_meta": meta,
    }


def plan_command_on_pdf_lines_gemini(
    api_key: str | Sequence[str],
    command: str,
    pdf_lines: List[Dict[str, Any]],
    page_img: Image.Image,
    model: str = "gemini-2.5-flash",
    backup_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """PDFSimpli-style Command Planner for PDF pages with selectable text layer."""
    img_w, img_h = page_img.size
    jpeg_bytes, _ = _pil_to_jpeg_bytes(page_img, max_side=1280, quality=85)

    catalog_rows = []
    for ln in pdf_lines[:260]:
        bx1, by1, bx2, by2 = ln["box"]
        catalog_rows.append(
            {
                "id": ln["id"],
                "text": ln["text"],
                "pos": [
                    round(by1 * 1000 / max(1, img_h)),
                    round(bx1 * 1000 / max(1, img_w)),
                    round(by2 * 1000 / max(1, img_h)),
                    round(bx2 * 1000 / max(1, img_w)),
                ],
            }
        )

    prompt = f"""You are an intelligent Vietnamese/English PDF Document Editor assistant (like PDFSimpli AI).
The user gave this editing command:
\"\"\"{command.strip()}\"\"\"

Below is the exact indexed list of text lines on this PDF page (with `pos = [ymin, xmin, ymax, xmax]` in 0..1000 normalized coordinates). An image of the page is also attached for visual layout context.

PDF TEXT LINES:
{json.dumps(catalog_rows, ensure_ascii=False)}

Analyze the command and return ONLY a valid JSON object with this schema:
{{
  "summary": "<short Vietnamese summary of what will be changed>",
  "needs_visual_ai": <true ONLY if the command asks to edit non-text visual elements like removing a red stamp, signature, photo object, watermark, or cleaning shadows; otherwise false>,
  "visual_prompt": "<English instruction for image editing if needs_visual_ai is true, else empty string>",
  "operations": [
    {{
      "line_id": <integer id from PDF TEXT LINES>,
      "action": "<'replace' or 'erase'>",
      "match_substring": "<exact substring inside line text to replace/erase if only part of the line changes, OR empty string '' if replacing/erasing the entire line>",
      "new_text": "<replacement text preserving Vietnamese diacritics & formatting, or '' if action is erase>",
      "override_color_hex": "<optional '#RRGGBB' ONLY if the user explicitly asked to change text color, otherwise null>",
      "reason": "<brief Vietnamese explanation>"
    }}
  ]
}}

Rules:
- Only include lines that ACTUALLY need changing according to the user's command.
- If replacing a specific word/date/name/number inside a longer line, prefer setting `match_substring` to the exact old substring and `new_text` to ONLY the new substring.
- Never invent line IDs that do not exist in the list."""

    data, meta = _run_vision_json_smart(
        api_keys=api_key,
        gemini_model=model,
        prompt=prompt,
        images_bytes_and_mime=[(jpeg_bytes, "image/jpeg")],
        backup_cfg=backup_cfg,
        operation_label="AI PDF Command Planner",
    )

    return {
        "summary": str(data.get("summary", "Đã lập kế hoạch chỉnh sửa")),
        "needs_visual_ai": bool(data.get("needs_visual_ai", False)),
        "visual_prompt": str(data.get("visual_prompt", "")),
        "operations": data.get("operations") if isinstance(data.get("operations"), list) else [],
        "_meta": meta,
    }


def _calibrate_box2d_ops(
    raw_ops: List[Dict[str, Any]],
    full_img: Image.Image,
    roi_offset: Tuple[int, int] = (0, 0),
    roi_size: Optional[Tuple[int, int]] = None,
    source_tag: str = "image+cv",
    force_upright: bool = False,
    m_inv: Optional[np.ndarray] = None,
    orig_size: Optional[Tuple[int, int]] = None,
    deskew_angle: float = 0.0,
) -> List[Dict[str, Any]]:
    """Convert normalized 0..1000 `box_2d` operations into full-image CV-calibrated specs.
    When `force_upright=True` (Global Auto-Deskewed image at 0°), keeps `rotation_deg=0.0` in
    deskewed space and records `orig_box` + `orig_rotation_deg` for original-image mapping/Canvas handoff.
    """
    img_w, img_h = full_img.size
    ox, oy = roi_offset
    rw, rh = roi_size if roi_size is not None else (img_w, img_h)

    calibrated: List[Dict[str, Any]] = []
    for idx, op in enumerate(raw_ops):
        b2d = op.get("box_2d")
        if not isinstance(b2d, (list, tuple)) or len(b2d) != 4:
            continue
        try:
            ymin, xmin, ymax, xmax = [float(v) for v in b2d]
        except Exception:
            continue
        x1 = max(0, min(img_w - 2, ox + int(round(xmin * rw / 1000.0))))
        y1 = max(0, min(img_h - 2, oy + int(round(ymin * rh / 1000.0))))
        x2 = max(x1 + 4, min(img_w, ox + int(round(xmax * rw / 1000.0))))
        y2 = max(y1 + 4, min(img_h, oy + int(round(ymax * rh / 1000.0))))
        box = (max(0, x1 - 3), max(0, y1 - 3), min(img_w, x2 + 3), min(img_h, y2 + 3))

        old_txt = unicodedata.normalize("NFC", str(op.get("old_text", op.get("text", ""))))
        new_txt = unicodedata.normalize("NFC", str(op.get("new_text", old_txt)))
        action = str(op.get("action", "replace")).lower()
        if action not in ("replace", "erase"):
            action = "replace"
        if action == "erase":
            new_txt = ""

        mapped_font = map_ai_family_to_font(str(op.get("font_family", "Times New Roman")))
        is_bold = bool(op.get("bold", False))
        is_italic = bool(op.get("italic", False))

        cv_info = analyze_box_typography_cv(
            img=full_img,
            box=box,
            known_text=old_txt,
            font_name=mapped_font,
            bold=is_bold,
            italic=is_italic,
            force_upright=force_upright,
        )

        override_hex = op.get("override_color_hex")
        text_hex = (
            str(override_hex).strip()
            if isinstance(override_hex, str) and re.fullmatch(r"#?[0-9A-Fa-f]{6}", override_hex.strip())
            else cv_info["text_color_hex"]
        )
        if not text_hex.startswith("#"):
            text_hex = "#" + text_hex

        align = str(op.get("align", cv_info["alignment"])).lower()
        if align not in ("left", "center", "right"):
            align = cv_info["alignment"]

        if force_upright:
            eff_rot = 0.0
        else:
            try:
                ai_rot = max(-45.0, min(45.0, float(op.get("rotation_deg", 0.0))))
            except Exception:
                ai_rot = 0.0
            cv_rot = float(cv_info.get("rotation_deg", 0.0))
            eff_rot = cv_rot if abs(cv_rot) >= 1.2 else (ai_rot if abs(ai_rot) >= 1.2 else 0.0)

        from core.image_ops import hex_to_rgb as _h2r

        ir, ig, ib = _h2r(text_hex)
        br, bg_c, bb_c = _h2r(cv_info["bg_color_hex"])
        ink_luma = 0.299 * ir + 0.587 * ig + 0.114 * ib
        bg_luma = 0.299 * br + 0.587 * bg_c + 0.114 * bb_c
        use_mult = cv_info["est_noise"] >= 1.5 and (ink_luma < bg_luma - 30.0) and (ink_luma < 155.0)

        orig_box = (
            map_box_affine(box, m_inv, orig_size)
            if (m_inv is not None and orig_size is not None)
            else box
        )

        calibrated.append(
            {
                "id": idx,
                "selected": False,
                "enabled": True,
                "action": action,
                "box": box,
                "orig_box": orig_box,
                "orig_rotation_deg": round(float(deskew_angle), 1) if force_upright else round(eff_rot, 1),
                "ink_box": cv_info["ink_box"],
                "baseline_y": cv_info["baseline_y"],
                "old_text": old_txt,
                "text": new_txt,
                "font_name": mapped_font,
                "font_size_px": int(cv_info["font_size_px"]),
                "bold": is_bold,
                "italic": is_italic,
                "text_color_hex": text_hex,
                "bg_color_hex": cv_info["bg_color_hex"],
                "align": align,
                "rotation_deg": round(eff_rot, 1),
                "bg_mode": "stroke_inpaint",
                "ink_blend": "multiply" if use_mult else "normal",
                "realism_blur": cv_info["est_blur"],
                "realism_grain": cv_info["est_noise"],
                "reason": str(op.get("reason", "")),
                "source": source_tag,
            }
        )

    # Consensus tilt propagation across a tilted card/document (only when NOT already deskewed to 0°)
    if not force_upright:
        tilted_vals = [float(o["rotation_deg"]) for o in calibrated if abs(float(o.get("rotation_deg", 0.0))) >= 1.5]
        if len(tilted_vals) >= 2:
            med_tilt = round(float(np.median(tilted_vals)), 1)
            same_sign = [v for v in tilted_vals if (v * med_tilt > 0) and abs(v - med_tilt) <= 4.5]
            if len(same_sign) >= 2:
                for o in calibrated:
                    if abs(float(o.get("rotation_deg", 0.0))) < 1.2:
                        o["rotation_deg"] = med_tilt
                        o["orig_rotation_deg"] = med_tilt
                        o["baseline_y"] = None

    return calibrated


def plan_command_on_image_gemini(
    api_key: str | Sequence[str],
    command: str,
    full_img: Image.Image,
    model: str = "gemini-2.5-flash",
    roi_box: Optional[Tuple[int, int, int, int]] = None,
    backup_cfg: Optional[Dict[str, Any]] = None,
    auto_deskew: bool = True,
) -> Dict[str, Any]:
    """PDFSimpli-style Command Planner for Images & Scanned PDFs (v3.0):
    - Automatically detects global document tilt (`|theta| >= 1.5°`).
    - When tilted, deskews the full image to 0° BEFORE sending to Vision AI for `box_2d`
      localization & CV calibration, returning `deskew_img`, `deskew_m_fwd`, `deskew_m_inv`
      so downstream 2-Pass rendering + Reverse ROI Composite keeps 100% original sharpness!
    - Prioritizes high-precision localization providers (GitHub GPT-4o -> OpenRouter Qwen-VL-72B -> Gemini Full Flash).
    """
    orig_rgb = full_img.convert("RGB")
    deskew_angle = detect_global_document_angle(orig_rgb) if auto_deskew else 0.0
    use_deskew = abs(deskew_angle) >= 1.5

    if use_deskew:
        work_full_img, m_fwd, m_inv = deskew_image_with_matrix(orig_rgb, deskew_angle)
        work_roi = map_box_affine(roi_box, m_fwd, work_full_img.size) if roi_box is not None else None
    else:
        work_full_img = orig_rgb
        m_fwd = None
        m_inv = None
        work_roi = roi_box

    if work_roi is not None:
        rx1, ry1, rx2, ry2 = work_roi
        target_img = work_full_img.crop((rx1, ry1, rx2, ry2))
        roi_offset = (rx1, ry1)
        roi_size = target_img.size
    else:
        target_img = work_full_img
        roi_offset = (0, 0)
        roi_size = work_full_img.size

    jpeg_bytes, _ = _pil_to_jpeg_bytes(target_img, max_side=1600, quality=92)

    prompt = f"""You are a precision Vietnamese/English Document & Image Editor assistant (like PDFSimpli AI).
The user gave this editing command for the attached image:
\"\"\"{command.strip()}\"\"\"

Locate EVERY text region on the image that must be edited or erased to fulfill this command.
Return ONLY a valid JSON object with this exact schema:
{{
  "summary": "<short Vietnamese summary of what will be changed>",
  "is_complex_graphic": <true if the image is a tilted/perspective photo, poster, decorative card, or has gradient banners/3D shading where native AI image editing preserves visual realism better than flat text overlay; false for flat white/paper documents>,
  "needs_visual_ai": <true ONLY if the command is mainly a non-text visual edit like removing a stamp, signature, photo object, watermark, stain, or whitening background; otherwise false>,
  "visual_prompt": "<detailed English instruction for image editing if needs_visual_ai is true, else empty string>",
  "operations": [
    {{
      "action": "<'replace' or 'erase'>",
      "box_2d": [<ymin>, <xmin>, <ymax>, <xmax>],
      "old_text": "<exact text currently visible inside box_2d>",
      "new_text": "<replacement text preserving Vietnamese diacritics, or '' if erase>",
      "font_family": "<closest match from: Times New Roman, Arial, Calibri, Cambria, Tahoma, Segoe UI, Georgia, Verdana, Roboto, Noto Serif, Noto Sans, Courier New, serif, sans-serif, monospace>",
      "bold": <true or false>,
      "italic": <true or false>,
      "align": "<left, center, or right>",
      "rotation_deg": <float clockwise tilt angle in degrees of this text line, e.g. 0.0 if horizontal, +7.5 if tilted downward left-to-right, -5.0 if tilted upward>,
      "override_color_hex": "<optional '#RRGGBB' ONLY if user explicitly requested a new text color, otherwise null>",
      "reason": "<brief Vietnamese explanation>"
    }}
  ]
}}

CRITICAL bounding box rules:
- `box_2d` MUST be `[ymin, xmin, ymax, xmax]` normalized to integers in `[0, 1000]` (0=top/left, 1000=bottom/right).
- Wrap `box_2d` STRICTLY tightly around ONLY the exact value/words being replaced!
- NEVER include preceding labels (e.g. do NOT include 'Ngày sinh:', 'Trường:', 'Chuyên ngành:', 'GPA tích lũy:', 'HỌC LỰC:' if only the value after the colon changes!), NEVER include nearby barcodes, icons, stars, or neighboring lines!"""

    data, meta = _run_vision_json_smart(
        api_keys=api_key,
        gemini_model=model,
        prompt=prompt,
        images_bytes_and_mime=[(jpeg_bytes, "image/jpeg")],
        backup_cfg=backup_cfg,
        operation_label="AI Image Command Planner",
        task_type="localization",
    )

    raw_ops = data.get("operations") if isinstance(data.get("operations"), list) else []
    calibrated_ops = _calibrate_box2d_ops(
        raw_ops=raw_ops,
        full_img=work_full_img,
        roi_offset=roi_offset,
        roi_size=roi_size,
        source_tag=f"{meta.get('provider', 'gemini')}+cv" + ("+deskew" if use_deskew else ""),
        force_upright=use_deskew,
        m_inv=m_inv,
        orig_size=orig_rgb.size,
        deskew_angle=deskew_angle,
    )

    return {
        "summary": str(data.get("summary", "Đã lập kế hoạch chỉnh sửa")),
        "is_complex_graphic": bool(data.get("is_complex_graphic", False)),
        "needs_visual_ai": bool(data.get("needs_visual_ai", False)),
        "visual_prompt": str(data.get("visual_prompt", "")),
        "operations": calibrated_ops,
        "deskew_angle": deskew_angle if use_deskew else 0.0,
        "deskew_img": work_full_img if use_deskew else None,
        "deskew_m_fwd": m_fwd,
        "deskew_m_inv": m_inv,
        "_meta": meta,
    }


def scan_regions_on_image_ai(
    api_key: str | Sequence[str],
    full_img: Image.Image,
    roi_box: Optional[Tuple[int, int, int, int]] = None,
    model: str = "gemini-2.5-flash",
    backup_cfg: Optional[Dict[str, Any]] = None,
    max_regions: int = 40,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Scan a whole page or user-selected `roi_box` using Vision AI to discover ALL editable
    text lines/fields so the user can check which ones they want to change!
    """
    if roi_box is not None:
        rx1, ry1, rx2, ry2 = roi_box
        target_img = full_img.convert("RGB").crop((rx1, ry1, rx2, ry2))
        roi_offset = (rx1, ry1)
        roi_size = target_img.size
    else:
        target_img = full_img.convert("RGB")
        roi_offset = (0, 0)
        roi_size = full_img.size

    jpeg_bytes, _ = _pil_to_jpeg_bytes(target_img, max_side=1600, quality=92)

    prompt = f"""Scan this document/image and detect up to {max_regions} distinct editable text lines, labels, dates, names, amounts, or table cells in reading order (top-to-bottom, left-to-right).
Return ONLY a valid JSON object:
{{
  "regions": [
    {{
      "box_2d": [<ymin>, <xmin>, <ymax>, <xmax>],
      "old_text": "<exact text inside box_2d preserving Vietnamese diacritics>",
      "font_family": "<Times New Roman, Arial, Calibri, Cambria, Tahoma, Segoe UI, Roboto, Noto Serif, Noto Sans, serif, sans-serif, or monospace>",
      "bold": <true or false>,
      "italic": <true or false>,
      "align": "<left, center, or right>"
    }}
  ]
}}
Rules:
- `box_2d` MUST be `[ymin, xmin, ymax, xmax]` in normalized 0..1000 integers tightly wrapping each text line/cell.
- Do not overlap boxes unnecessarily; split table columns into separate cells when practical."""

    data, meta = _run_vision_json_smart(
        api_keys=api_key,
        gemini_model=model,
        prompt=prompt,
        images_bytes_and_mime=[(jpeg_bytes, "image/jpeg")],
        backup_cfg=backup_cfg,
        operation_label="AI Region Scanner",
        task_type="localization",
    )

    raw_regions = data.get("regions") if isinstance(data.get("regions"), list) else []
    calibrated = _calibrate_box2d_ops(
        raw_ops=raw_regions[:max_regions],
        full_img=full_img,
        roi_offset=roi_offset,
        roi_size=roi_size,
        source_tag=f"{meta.get('provider', 'gemini')}_scan",
    )
    return calibrated, meta


def plan_image_placement_ai(
    api_key: str | Sequence[str],
    base_img: Image.Image,
    overlay_img: Image.Image,
    command: str = "",
    roi_box: Optional[Tuple[int, int, int, int]] = None,
    model: str = "gemini-2.5-flash",
    backup_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Propose exact placement position(s) on `base_img` for a pasted/uploaded `overlay_img`
    (stamp, signature, logo, portrait photo, QR code) based on user's natural command!
    """
    img_w, img_h = base_img.size
    if roi_box is not None:
        rx1, ry1, rx2, ry2 = roi_box
        target_doc = base_img.convert("RGB").crop((rx1, ry1, rx2, ry2))
        roi_offset = (rx1, ry1)
        roi_size = target_doc.size
    else:
        target_doc = base_img.convert("RGB")
        roi_offset = (0, 0)
        roi_size = (img_w, img_h)

    doc_jpeg, _ = _pil_to_jpeg_bytes(target_doc, max_side=1400, quality=88)
    ov_jpeg, _ = _pil_to_jpeg_bytes(overlay_img.convert("RGB"), max_side=640, quality=88)

    user_instr = (
        command.strip()
        if command.strip()
        else "Tự động phân tích ảnh cần ghép (con dấu / chữ ký / logo / ảnh thẻ) và đề xuất 1–3 vị trí phù hợp, tự nhiên nhất trên tài liệu."
    )

    prompt = f"""You are a smart Document Layout & Graphic Compositing Assistant.
Image 1 is the main document/photo.
Image 2 is the overlay image that the user wants to paste/composite onto Image 1 (e.g., red company stamp, handwritten signature, company logo, portrait/ID photo, QR code, or badge).

User instruction:
\"\"\"{user_instr}\"\"\"

Analyze BOTH images carefully and propose 1 to 3 best placement bounding boxes on Image 1 (ordered from best #1 to alternatives).
Return ONLY a valid JSON object:
{{
  "summary": "<short Vietnamese explanation of the proposed placement>",
  "auto_remove_bg": <true if Image 2 is a stamp, handwritten signature, or logo on a plain/white paper background that should have its background removed; false if Image 2 is a rectangular photo/portrait/ID photo>,
  "recommended_blend": "<'multiply' for stamps or ink signatures on light paper so paper grain shows through; 'normal' for opaque logos or photos>",
  "clean_under": <true ONLY if Image 2 is replacing an existing photo, old stamp, or old logo inside the box; false if stamping/signing over blank space or text>,
  "placements": [
    {{
      "label": "<short Vietnamese label, e.g. 'Vị trí #1: Đóng dấu lên chữ ký Giám đốc'>",
      "box_2d": [<ymin>, <xmin>, <ymax>, <xmax>],
      "rotation_deg": <float clockwise degrees, usually 0.0 or slight -3.0..3.0 for realistic stamp>,
      "opacity_pct": <integer 70..100, e.g. 92 for realistic ink stamp, 100 for sharp logo/photo>,
      "reason": "<brief Vietnamese explanation>"
    }}
  ]
}}

Rules:
- `box_2d` MUST be `[ymin, xmin, ymax, xmax]` in normalized 0..1000 integers on Image 1.
- Respect realistic proportions of Image 2 (for Vietnamese round company stamps, width is typically 14%–22% of an A4 page width and overlaps ~1/3 left of the signer's signature!)."""

    data, meta = _run_vision_json_smart(
        api_keys=api_key,
        gemini_model=model,
        prompt=prompt,
        images_bytes_and_mime=[(doc_jpeg, "image/jpeg"), (ov_jpeg, "image/jpeg")],
        backup_cfg=backup_cfg,
        operation_label="AI Image Placement Planner",
        task_type="localization",
    )

    ox, oy = roi_offset
    rw, rh = roi_size
    placements_out: List[Dict[str, Any]] = []
    raw_places = data.get("placements") if isinstance(data.get("placements"), list) else []

    for idx, pl in enumerate(raw_places[:3], start=1):
        b2d = pl.get("box_2d")
        if not isinstance(b2d, (list, tuple)) or len(b2d) != 4:
            continue
        try:
            ymin, xmin, ymax, xmax = [float(v) for v in b2d]
        except Exception:
            continue
        x1 = max(0, min(img_w - 8, ox + int(round(xmin * rw / 1000.0))))
        y1 = max(0, min(img_h - 8, oy + int(round(ymin * rh / 1000.0))))
        x2 = max(x1 + 16, min(img_w, ox + int(round(xmax * rw / 1000.0))))
        y2 = max(y1 + 16, min(img_h, oy + int(round(ymax * rh / 1000.0))))
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        tw = max(24, x2 - x1)
        try:
            rot = max(-180.0, min(180.0, float(pl.get("rotation_deg", 0.0))))
        except Exception:
            rot = 0.0
        try:
            op_pct = max(10, min(100, int(round(float(pl.get("opacity_pct", 95))))))
        except Exception:
            op_pct = 95

        placements_out.append(
            {
                "label": str(pl.get("label") or f"Vị trí đề xuất #{idx}"),
                "box": (x1, y1, x2, y2),
                "center_x": cx,
                "center_y": cy,
                "target_width": tw,
                "rotation_deg": round(rot, 1),
                "opacity_pct": op_pct,
                "reason": str(pl.get("reason", "")),
            }
        )

    if not placements_out:
        # Sensible center-of-ROI fallback
        cx = ox + rw // 2
        cy = oy + rh // 2
        tw = max(48, int(rw * 0.2))
        placements_out.append(
            {
                "label": "Vị trí mặc định (giữa vùng)",
                "box": (max(0, cx - tw // 2), max(0, cy - tw // 2), min(img_w, cx + tw // 2), min(img_h, cy + tw // 2)),
                "center_x": cx,
                "center_y": cy,
                "target_width": tw,
                "rotation_deg": 0.0,
                "opacity_pct": 95,
                "reason": "Đặt tạm ở giữa khung để bạn tự tinh chỉnh.",
            }
        )

    blend = str(data.get("recommended_blend", "multiply")).lower()
    if blend not in ("normal", "multiply"):
        blend = "normal"

    return {
        "summary": str(data.get("summary", "Đã đề xuất vị trí ghép ảnh phù hợp.")),
        "auto_remove_bg": bool(data.get("auto_remove_bg", True)),
        "recommended_blend": blend,
        "clean_under": bool(data.get("clean_under", False)),
        "placements": placements_out,
        "_meta": meta,
    }


def execute_visual_command_gemini(
    api_key: str | Sequence[str],
    original_img: Image.Image,
    instruction: str,
    model: str = "gemini-2.5-flash-image",
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Execute a natural-language visual edit command via Gemini Image Edit (with multi-model fallback)."""
    try:
        from google.genai import types
    except ImportError as exc:
        raise AIClientError(f"Chưa cài thư viện google-genai: {exc}") from exc

    orig_rgb = original_img.convert("RGB")
    max_side = 1536
    scale = min(max_side / max(1, orig_rgb.width), max_side / max(1, orig_rgb.height), 1.0)
    if scale < 1.0:
        send_img = orig_rgb.resize(
            (max(64, int(round(orig_rgb.width * scale))), max(64, int(round(orig_rgb.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    else:
        send_img = orig_rgb

    orig_png = _pil_to_png_bytes(send_img)
    prompt = (
        "You are a master photo, graphic design, and Vietnamese document retouching engine. "
        f"Apply ONLY this exact user instruction to the attached image:\n\"\"\"{instruction.strip()}\"\"\"\n\n"
        "STRICT QUALITY RULES:\n"
        "1. Match the EXACT original font family, font weight (bold/italic), font size, ink color, 3D tilt/perspective angle, and alignment of every edited text.\n"
        "2. Render ALL Vietnamese diacritics (ă, â, đ, ê, ô, ơ, ư, sắc, huyền, hỏi, ngã, nặng) with 100% spelling accuracy.\n"
        "3. Seamlessly preserve background gradients, gold/colored banners, decorative stars/icons, lighting, shadows, and paper grain behind edited text.\n"
        "4. Keep ALL unmentioned text, numbers, logos, framing, aspect ratio, and layout 100% identical.\n"
        "Return ONLY the edited image."
    )

    def _invoke(client: Any, mdl: str) -> Any:
        return client.models.generate_content(
            model=mdl,
            contents=[
                types.Part.from_bytes(data=orig_png, mime_type="image/png"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE", "TEXT"],
            ),
        )

    response, meta = _run_gemini_with_fallback(
        api_keys=api_key,
        call_fn=_invoke,
        primary_model=model,
        fallback_models=GEMINI_IMAGE_FALLBACK_ORDER,
        operation_label="Gemini Visual Command",
        kind="image",
        timeout_ms=65000,
    )

    out_img: Optional[Image.Image] = None
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                out_img = Image.open(io.BytesIO(inline.data)).convert("RGB")
                break
        if out_img is not None:
            break

    if out_img is None:
        msg = getattr(response, "text", "") or "Model không trả về ảnh đầu ra."
        raise AIClientError(f"Gemini không trả về ảnh đã xử lý. Chi tiết: {msg[:250]}")

    if out_img.size != orig_rgb.size:
        out_img = out_img.resize(orig_rgb.size, Image.Resampling.LANCZOS)
    return out_img, meta


def inpaint_with_gemini(
    api_key: str | Sequence[str],
    original_img: Image.Image,
    mask_img: Image.Image,
    custom_prompt: str = "",
    model: str = "gemini-2.5-flash-image",
    feather_px: int = 5,
    return_meta: bool = False,
) -> Image.Image | Tuple[Image.Image, Dict[str, Any]]:
    """Gemini Image Inpainting with automatic multi-model + multi-key fallback & seam alignment."""
    try:
        from google.genai import types
    except ImportError as exc:
        raise AIClientError(f"Chưa cài thư viện google-genai: {exc}") from exc

    crop_box, crop_img, crop_mask = _compute_context_crop(original_img, mask_img)
    guide_img = _create_magenta_overlay(crop_img, crop_mask)

    max_side = 1280
    scale = min(max_side / max(1, crop_img.width), max_side / max(1, crop_img.height), 1.0)
    if scale < 1.0:
        send_size = (max(64, int(round(crop_img.width * scale))), max(64, int(round(crop_img.height * scale))))
        send_orig = crop_img.resize(send_size, Image.Resampling.LANCZOS)
        send_guide = guide_img.resize(send_size, Image.Resampling.NEAREST)
    else:
        send_orig = crop_img
        send_guide = guide_img

    orig_png = _pil_to_png_bytes(send_orig)
    guide_png = _pil_to_png_bytes(send_guide)

    extra_hint = f" Additional user guidance: {custom_prompt.strip()}." if custom_prompt.strip() else ""
    prompt = (
        "You are a professional photo and document restoration engine. "
        "Image 1 is the original image. Image 2 shows the exact region to erase highlighted in solid bright magenta (#FF00FF). "
        "Completely remove every object, text, stamp, watermark, or blemish covered by the magenta mask and reconstruct "
        "a seamless, natural background matching the surrounding paper texture, film grain, lighting, colors, shadows, and lines. "
        "Keep everything outside the magenta mask 100% identical in layout, framing, and proportions. "
        "Do NOT leave any magenta color behind. Return ONLY the restored image."
        f"{extra_hint}"
    )

    def _invoke(client: Any, mdl: str) -> Any:
        return client.models.generate_content(
            model=mdl,
            contents=[
                types.Part.from_bytes(data=orig_png, mime_type="image/png"),
                types.Part.from_bytes(data=guide_png, mime_type="image/png"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE", "TEXT"],
            ),
        )

    response, meta = _run_gemini_with_fallback(
        api_keys=api_key,
        call_fn=_invoke,
        primary_model=model,
        fallback_models=GEMINI_IMAGE_FALLBACK_ORDER,
        operation_label="Gemini Inpainting",
        kind="image",
        timeout_ms=65000,
    )

    out_img: Optional[Image.Image] = None
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                out_img = Image.open(io.BytesIO(inline.data)).convert("RGB")
                break
        if out_img is not None:
            break

    if out_img is None:
        msg = getattr(response, "text", "") or "Model không trả về ảnh đầu ra."
        raise AIClientError(f"Gemini không trả về ảnh đã xử lý. Chi tiết: {msg[:250]}")

    blended_crop = blend_inpainted_region(
        crop_img,
        out_img,
        crop_mask,
        feather_px=feather_px,
        align_seam=True,
    )
    result = original_img.convert("RGB").copy()
    result.paste(blended_crop, (crop_box[0], crop_box[1]))
    if return_meta:
        return result, meta
    return result


def inpaint_with_cloudflare(
    account_id: str,
    api_token: str,
    original_img: Image.Image,
    mask_img: Image.Image,
    custom_prompt: str = "",
    feather_px: int = 5,
) -> Image.Image:
    """Free-tier Cloudflare Workers AI Stable Diffusion Inpainting (10,000 free neurons/day)."""
    acc = (account_id or "").strip()
    tok = (api_token or "").strip()
    if not acc or not tok:
        raise AIClientError("Vui lòng nhập Cloudflare Account ID và API Token ở mục AI Dự phòng trong Sidebar.")

    crop_box, crop_img, crop_mask = _compute_context_crop(original_img, mask_img)
    # SD 1.5 inpainting works best around 512..768px square/multiples of 8
    max_side = 768
    scale = min(max_side / max(1, crop_img.width), max_side / max(1, crop_img.height), 1.0)
    sw = max(64, int(round(crop_img.width * scale / 8.0)) * 8)
    sh = max(64, int(round(crop_img.height * scale / 8.0)) * 8)
    send_img = crop_img.resize((sw, sh), Image.Resampling.LANCZOS)
    send_mask = crop_mask.resize((sw, sh), Image.Resampling.NEAREST)

    prompt_text = (
        custom_prompt.strip()
        if custom_prompt.strip()
        else "clean seamless natural paper background matching surrounding texture, remove object completely"
    )
    url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/@cf/runwayml/stable-diffusion-v1-5-inpainting"
    headers = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}
    body = {
        "prompt": prompt_text,
        "image": list(_pil_to_png_bytes(send_img)),
        "mask": list(_pil_to_png_bytes(send_mask)),
        "num_steps": 20,
    }
    resp = requests.post(url, headers=headers, json=body, timeout=90)
    if resp.status_code != 200:
        raise AIClientError(f"Lỗi Cloudflare Workers AI (HTTP {resp.status_code}): {resp.text[:240]}")

    out_img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    blended_crop = blend_inpainted_region(crop_img, out_img, crop_mask, feather_px=feather_px, align_seam=True)
    result = original_img.convert("RGB").copy()
    result.paste(blended_crop, (crop_box[0], crop_box[1]))
    return result


def _run_replicate_prediction(
    api_key: str,
    model_slug: str,
    payload_input: Dict[str, Any],
    timeout_sec: int = 120,
) -> Any:
    if not api_key or not api_key.strip():
        raise AIClientError("Vui lòng nhập Replicate API Key ở Sidebar trước khi gọi Replicate.")

    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
        "Prefer": "wait=60",
    }

    slug = model_slug.strip()
    if ":" in slug:
        _, version_id = slug.rsplit(":", 1)
        url = "https://api.replicate.com/v1/predictions"
        body = {"version": version_id, "input": payload_input}
    else:
        url = f"https://api.replicate.com/v1/models/{slug}/predictions"
        body = {"input": payload_input}

    resp = requests.post(url, headers=headers, json=body, timeout=70)
    if resp.status_code == 404 and ":" not in slug and "/" in slug:
        meta = requests.get(
            f"https://api.replicate.com/v1/models/{slug}",
            headers={"Authorization": f"Bearer {api_key.strip()}"},
            timeout=20,
        )
        if meta.status_code != 200:
            raise AIClientError(f"Không tìm thấy model Replicate `{slug}` (HTTP {meta.status_code}): {meta.text[:250]}")
        latest_ver = (meta.json().get("latest_version") or {}).get("id")
        if not latest_ver:
            raise AIClientError(f"Model Replicate `{slug}` không có phiên bản khả dụng.")
        resp = requests.post(
            "https://api.replicate.com/v1/predictions",
            headers=headers,
            json={"version": latest_ver, "input": payload_input},
            timeout=70,
        )

    if resp.status_code not in (200, 201):
        raise AIClientError(f"Lỗi Replicate API (HTTP {resp.status_code}): {resp.text[:300]}")

    pred = resp.json()
    pred_id = pred.get("id")
    status = pred.get("status")
    start_ts = time.time()

    while status in ("starting", "processing"):
        if time.time() - start_ts > timeout_sec:
            raise AIClientError("Hết thời gian chờ phản hồi từ Replicate API.")
        time.sleep(1.5)
        poll = requests.get(
            f"https://api.replicate.com/v1/predictions/{pred_id}",
            headers={"Authorization": f"Bearer {api_key.strip()}"},
            timeout=25,
        )
        if poll.status_code != 200:
            raise AIClientError(f"Lỗi kiểm tra trạng thái Replicate (HTTP {poll.status_code}).")
        pred = poll.json()
        status = pred.get("status")

    if status != "succeeded":
        err_msg = pred.get("error") or f"Trạng thái kết thúc: {status}"
        raise AIClientError(f"Replicate xử lý thất bại: {err_msg}")

    return pred.get("output")


def _download_replicate_image(output: Any) -> Image.Image:
    url = output[0] if isinstance(output, list) and output else output
    if not isinstance(url, str) or not url.startswith("http"):
        raise AIClientError(f"Đầu ra Replicate không phải URL ảnh hợp lệ: {output}")
    r = requests.get(url, timeout=45)
    if r.status_code != 200:
        raise AIClientError(f"Không tải được ảnh kết quả từ Replicate (HTTP {r.status_code}).")
    return Image.open(io.BytesIO(r.content))


def inpaint_with_replicate(
    api_key: str,
    original_img: Image.Image,
    mask_img: Image.Image,
    model_slug: str = "allenhooo/lama",
    custom_prompt: str = "",
    feather_px: int = 5,
) -> Image.Image:
    crop_box, crop_img, crop_mask = _compute_context_crop(original_img, mask_img)

    max_side = 1536
    scale = min(max_side / max(1, crop_img.width), max_side / max(1, crop_img.height), 1.0)
    if scale < 1.0:
        sz = (max(64, int(round(crop_img.width * scale))), max(64, int(round(crop_img.height * scale))))
        send_img = crop_img.resize(sz, Image.Resampling.LANCZOS)
        send_mask = crop_mask.resize(sz, Image.Resampling.NEAREST)
    else:
        send_img = crop_img
        send_mask = crop_mask

    img_uri = _pil_to_data_uri(send_img)
    mask_uri = _pil_to_data_uri(send_mask)

    slug_low = model_slug.lower()
    if "lama" in slug_low:
        payload = {"image": img_uri, "mask": mask_uri}
    else:
        prompt_text = (
            custom_prompt.strip()
            if custom_prompt.strip()
            else "clean seamless natural background texture matching surroundings, remove object completely, photorealistic"
        )
        payload = {"image": img_uri, "mask": mask_uri, "prompt": prompt_text}

    output = _run_replicate_prediction(api_key, model_slug, payload)
    out_img = _download_replicate_image(output).convert("RGB")

    blended_crop = blend_inpainted_region(crop_img, out_img, crop_mask, feather_px=feather_px, align_seam=True)
    result = original_img.convert("RGB").copy()
    result.paste(blended_crop, (crop_box[0], crop_box[1]))
    return result


def remove_bg_with_replicate(
    api_key: str,
    img: Image.Image,
    model_slug: str = "lucataco/remove-bg",
) -> Image.Image:
    payload = {"image": _pil_to_data_uri(img.convert("RGB"))}
    output = _run_replicate_prediction(api_key, model_slug, payload)
    return _download_replicate_image(output).convert("RGBA")
