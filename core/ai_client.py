"""AI Client for Gemini API (google-genai, supporting AQ.* & AIza* keys + multi-key fallback)
and Replicate REST API.

Handles:
1. Text region OCR & style/font/size/color analysis (Gemini Vision with automatic key fallback)
2. Smart Object & Text Removal / Inpainting (Gemini Image Edit with fallback & Replicate Inpainting)
3. AI Background Removal (Replicate RMBG)
4. Live API key connectivity verification
"""

from __future__ import annotations

import base64
import io
import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

import numpy as np
import requests
from PIL import Image

from core.config_store import mask_api_key, normalize_key_list
from core.image_ops import blend_inpainted_region, estimate_border_color, rgb_to_hex

T = TypeVar("T")


class AIClientError(RuntimeError):
    """Raised when an AI provider call fails with an actionable user message."""


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _pil_to_data_uri(img: Image.Image) -> str:
    b64 = base64.b64encode(_pil_to_png_bytes(img)).decode("ascii")
    return f"data:image/png;base64,{b64}"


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


def _is_retryable_key_error(exc: Exception) -> bool:
    """Return True if the error warrants automatic fallback to the next backup API key."""
    msg = f"{type(exc).__name__}: {exc}".lower()
    markers = (
        "429",
        "resource_exhausted",
        "quota",
        "rate limit",
        "too many requests",
        "401",
        "403",
        "api_key_invalid",
        "invalid api key",
        "permission_denied",
        "unauthenticated",
        "500",
        "502",
        "503",
        "504",
        "unavailable",
        "deadline",
        "timeout",
        "timed out",
        "connection",
        "network",
        "reset by peer",
    )
    return any(m in msg for m in markers)


def _summarize_short_error(exc: Exception) -> str:
    txt = str(exc).strip().replace("\n", " ")
    if "429" in txt or "RESOURCE_EXHAUSTED" in txt:
        return "429 Hết hạn mức (Quota Exceeded)"
    if "401" in txt or "403" in txt or "API_KEY_INVALID" in txt:
        return "Lỗi xác thực Key (401/403)"
    if "404" in txt or "NOT_FOUND" in txt:
        return f"Model không khả dụng (404): {txt[:120]}"
    return txt[:160]


def _run_gemini_with_fallback(
    api_keys: str | Sequence[str],
    call_fn: Callable[[Any], T],
    operation_label: str = "Gemini API",
) -> Tuple[T, Dict[str, Any]]:
    """Execute a `google-genai` call across a list of API keys (`AQ.*` or `AIza*`),
    automatically failing over to the next key on quota (429), auth, or connection errors.
    """
    keys = normalize_key_list(api_keys)
    if not keys:
        raise AIClientError(
            "Chưa có Gemini API Key. Vui lòng nhập Key (định dạng AQ. hoặc AIza...) ở Sidebar hoặc Streamlit Secrets."
        )

    try:
        from google import genai
    except ImportError as exc:
        raise AIClientError(f"Chưa cài thư viện google-genai: {exc}") from exc

    errors: List[str] = []
    for idx, key in enumerate(keys, start=1):
        try:
            # google-genai sends `x-goog-api-key` cleanly for both `AQ.*` and `AIza*` keys
            client = genai.Client(api_key=key)
            result = call_fn(client)
            meta = {
                "used_key_index": idx,
                "total_keys": len(keys),
                "used_key_masked": mask_api_key(key),
                "fallback_triggered": idx > 1,
                "previous_errors": errors,
            }
            return result, meta
        except Exception as exc:
            short_err = _summarize_short_error(exc)
            errors.append(f"Key {idx} ({mask_api_key(key)}): {short_err}")
            has_next = idx < len(keys)
            if has_next and _is_retryable_key_error(exc):
                continue
            # Even on unexpected transport errors, try remaining backup keys before failing
            if has_next:
                continue

    detail = " | ".join(errors)
    extra_tip = ""
    if all("429" in e for e in errors):
        extra_tip = (
            " Gợi ý: Cả các Key đều đang chạm hạn mức 429 cho model này — "
            "hãy thử model nhẹ hơn (như `gemini-3.5-flash-lite`), bật Billing trên Google AI Studio, "
            "hoặc chuyển sang Replicate / OpenCV cục bộ."
        )
    raise AIClientError(f"Lỗi {operation_label} trên tất cả {len(keys)} Key: {detail}.{extra_tip}")


def test_gemini_keys(
    api_keys: str | Sequence[str],
    model: str = "gemini-3.5-flash",
) -> List[Dict[str, Any]]:
    """Test each configured Gemini key individually and report status per key."""
    keys = normalize_key_list(api_keys)
    if not keys:
        return []

    from google import genai

    results: List[Dict[str, Any]] = []
    for idx, key in enumerate(keys, start=1):
        try:
            client = genai.Client(api_key=key)
            resp = client.models.generate_content(
                model=model,
                contents="Reply with exact word: OK",
            )
            txt = (getattr(resp, "text", None) or "").strip()
            results.append(
                {
                    "index": idx,
                    "masked": mask_api_key(key),
                    "ok": True,
                    "detail": f"Kết nối thành công ({model}) → {txt[:24] or 'OK'}",
                }
            )
        except Exception as exc:
            results.append(
                {
                    "index": idx,
                    "masked": mask_api_key(key),
                    "ok": False,
                    "detail": _summarize_short_error(exc),
                }
            )
    return results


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
    """Paint bright magenta (#FF00FF) over masked pixels to guide Gemini image editing."""
    arr = np.asarray(img_rgb.convert("RGB")).copy()
    m = np.asarray(mask_l.convert("L")) > 127
    arr[m] = [255, 0, 255]
    return Image.fromarray(arr, mode="RGB")


def analyze_text_region_gemini(
    api_key: str | Sequence[str],
    full_img: Image.Image,
    box: Tuple[int, int, int, int],
    model: str = "gemini-3.5-flash",
) -> Dict[str, Any]:
    """Use Gemini Vision API (with automatic multi-key fallback) to read text and style."""
    try:
        from google.genai import types
    except ImportError as exc:
        raise AIClientError(f"Chưa cài thư viện google-genai: {exc}") from exc

    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad = max(8, int(min(bw, bh) * 0.12))
    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(full_img.width, x2 + pad)
    cy2 = min(full_img.height, y2 + pad)
    crop = full_img.convert("RGB").crop((cx1, cy1, cx2, cy2))

    est_bg_hex = rgb_to_hex(estimate_border_color(full_img, box))
    crop_png = _pil_to_png_bytes(crop)

    prompt = f"""Analyze the text inside this cropped image carefully.
The cropped image dimensions are {crop.width}px wide by {crop.height}px tall, and the selected text box inside it is {bw}px wide by {bh}px tall.
Return ONLY a valid JSON object (no markdown, no commentary) with these exact keys:
{{
  "text": "<exact text recognized, preserving Vietnamese diacritics and newlines if multiline>",
  "font_family": "<one of: sans-serif, serif, monospace, Noto Sans, Noto Serif, Roboto, Arial, Times New Roman>",
  "bold": <true or false>,
  "italic": <true or false>,
  "font_size_px": <integer estimated font size in pixels relative to the {crop.height}px tall crop>,
  "text_color_hex": "<#RRGGBB hex color of the text ink>",
  "bg_color_hex": "<#RRGGBB hex color of the immediate background behind the text>",
  "alignment": "<one of: left, center, right>",
  "rotation_deg": <float clockwise rotation in degrees, usually 0.0>
}}"""

    def _invoke(client: Any) -> Any:
        return client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=crop_png, mime_type="image/png"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )

    response, meta = _run_gemini_with_fallback(
        api_key,
        _invoke,
        operation_label=f"Gemini Vision ({model})",
    )

    raw_text = getattr(response, "text", None) or ""
    if not raw_text:
        raise AIClientError("Gemini không trả về dữ liệu văn bản. Hãy thử chọn vùng chữ rõ hơn hoặc đổi model.")

    try:
        data = _extract_json_block(raw_text)
    except Exception as exc:
        raise AIClientError(f"Không thể đọc JSON từ phản hồi Gemini: {exc}\nPhản hồi thô: {raw_text[:300]}") from exc

    default_size = max(10, min(220, int(round(bh * 0.62))))
    try:
        font_size_px = int(round(float(data.get("font_size_px", default_size))))
    except Exception:
        font_size_px = default_size
    font_size_px = max(8, min(300, font_size_px))

    try:
        rot = float(data.get("rotation_deg", 0.0))
    except Exception:
        rot = 0.0
    rot = max(-180.0, min(180.0, rot))

    align = str(data.get("alignment", "left")).lower()
    if align not in ("left", "center", "right"):
        align = "left"

    return {
        "text": str(data.get("text", "")),
        "font_family": str(data.get("font_family", "sans-serif")),
        "bold": bool(data.get("bold", False)),
        "italic": bool(data.get("italic", False)),
        "font_size_px": font_size_px,
        "text_color_hex": str(data.get("text_color_hex", "#1A1A1A")),
        "bg_color_hex": str(data.get("bg_color_hex", est_bg_hex)),
        "alignment": align,
        "rotation_deg": rot,
        "_meta": meta,
    }


def inpaint_with_gemini(
    api_key: str | Sequence[str],
    original_img: Image.Image,
    mask_img: Image.Image,
    custom_prompt: str = "",
    model: str = "gemini-3.1-flash-image",
    feather_px: int = 5,
    return_meta: bool = False,
) -> Image.Image | Tuple[Image.Image, Dict[str, Any]]:
    """Use Gemini native image-editing model (with multi-key fallback) to erase masked content."""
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

    def _invoke(client: Any) -> Any:
        return client.models.generate_content(
            model=model,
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
        api_key,
        _invoke,
        operation_label=f"Gemini Inpainting ({model})",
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
        raise AIClientError(
            f"Gemini ({model}) không trả về ảnh đã xử lý. Hãy chọn model hỗ trợ xuất ảnh "
            f"(như `gemini-3.1-flash-image` hoặc `gemini-3.1-flash-lite-image`). Chi tiết: {msg[:250]}"
        )

    blended_crop = blend_inpainted_region(crop_img, out_img, crop_mask, feather_px=feather_px)
    result = original_img.convert("RGB").copy()
    result.paste(blended_crop, (crop_box[0], crop_box[1]))
    if return_meta:
        return result, meta
    return result


def _run_replicate_prediction(
    api_key: str,
    model_slug: str,
    payload_input: Dict[str, Any],
    timeout_sec: int = 120,
) -> Any:
    """Execute a Replicate prediction via REST API v1 and return its output."""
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
    """Download image returned by Replicate output (URL string or list of URLs)."""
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
    """Run Inpainting on Replicate (LaMa / Flux Fill / SDXL Inpainting) and blend cleanly."""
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
        payload = {
            "image": img_uri,
            "mask": mask_uri,
            "prompt": prompt_text,
        }

    output = _run_replicate_prediction(api_key, model_slug, payload)
    out_img = _download_replicate_image(output).convert("RGB")

    blended_crop = blend_inpainted_region(crop_img, out_img, crop_mask, feather_px=feather_px)
    result = original_img.convert("RGB").copy()
    result.paste(blended_crop, (crop_box[0], crop_box[1]))
    return result


def remove_bg_with_replicate(
    api_key: str,
    img: Image.Image,
    model_slug: str = "lucataco/remove-bg",
) -> Image.Image:
    """Remove background using a Replicate RMBG model and return an RGBA image."""
    payload = {"image": _pil_to_data_uri(img.convert("RGB"))}
    output = _run_replicate_prediction(api_key, model_slug, payload)
    return _download_replicate_image(output).convert("RGBA")
