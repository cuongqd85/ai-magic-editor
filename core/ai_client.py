"""AI Client for Gemini API (google-genai, supporting AQ.* & AIza* keys + multi-key fallback)
and Replicate REST API.

Handles:
1. Precision Text Region OCR & Style Analysis (Gemini Vision + CV exact pixel color/size/baseline)
2. PDFSimpli-style Natural Language Command Planner (for both Text-Layer PDFs & Scanned Images)
3. Direct Visual Command Execution & Smart Inpainting (with sub-pixel seam alignment)
4. AI Background Removal (Replicate RMBG)
5. Live API key connectivity verification & dynamic available-model discovery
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

from core.config_store import mask_api_key, normalize_key_list
from core.fonts import map_ai_family_to_font
from core.image_ops import (
    analyze_box_typography_cv,
    blend_inpainted_region,
    estimate_border_color,
    rgb_to_hex,
)

T = TypeVar("T")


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
            if has_next:
                continue

    detail = " | ".join(errors)
    extra_tip = ""
    if all("429" in e for e in errors):
        extra_tip = (
            " Gợi ý: Các Key đều đang chạm hạn mức 429 cho model này — "
            "hãy thử đổi model nhẹ hơn ở Sidebar, bật Billing trên Google AI Studio, "
            "hoặc dùng tính năng Tìm & Thay thế / OpenCV cục bộ."
        )
    raise AIClientError(f"Lỗi {operation_label} trên tất cả {len(keys)} Key: {detail}.{extra_tip}")


def test_gemini_keys(
    api_keys: str | Sequence[str],
    model: str = "gemini-2.5-flash",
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


def list_available_gemini_models(api_keys: str | Sequence[str]) -> Tuple[List[str], List[str]]:
    """Query Google GenAI API for available vision/text models and image-edit models."""
    def _invoke(client: Any) -> Tuple[List[str], List[str]]:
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
        vision_models = sorted(set(vision_models), reverse=True)
        image_models = sorted(set(image_models), reverse=True)
        return vision_models, image_models

    (v_list, i_list), _ = _run_gemini_with_fallback(api_keys, _invoke, operation_label="List Gemini Models")
    return v_list, i_list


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
    model: str = "gemini-2.5-flash",
) -> Dict[str, Any]:
    """Use Gemini Vision API for OCR + font classification, combined with Computer Vision
    pixel analysis (`analyze_box_typography_cv`) for EXACT ink color, bg color, tight ink box,
    baseline Y, and PIL-calibrated font size!
    """
    try:
        from google.genai import types
    except ImportError as exc:
        raise AIClientError(f"Chưa cài thư viện google-genai: {exc}") from exc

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
Note: Official Vietnamese documents/contracts/forms most often use "Times New Roman" (serif with sharp bracketed serifs) or "Arial"/"Calibri"/"Tahoma" (clean sans-serif). Inspect serif feet carefully!"""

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

    # Measure TRUE ink color, bg color, tight ink_box, baseline_y, and PIL-calibrated font size from pixels!
    cv_info = analyze_box_typography_cv(
        img=full_img,
        box=box,
        known_text=recognized_text,
        font_name=mapped_font,
        bold=is_bold,
        italic=is_italic,
    )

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
        "rotation_deg": rot,
        "ink_box": cv_info["ink_box"],
        "baseline_y": cv_info["baseline_y"],
        "est_noise": cv_info["est_noise"],
        "est_blur": cv_info["est_blur"],
        "source": "gemini+cv",
        "_meta": meta,
    }


def plan_command_on_pdf_lines_gemini(
    api_key: str | Sequence[str],
    command: str,
    pdf_lines: List[Dict[str, Any]],
    page_img: Image.Image,
    model: str = "gemini-2.5-flash",
) -> Dict[str, Any]:
    """PDFSimpli-style Command Planner for PDF pages with selectable text layer.
    Sends indexed exact PDF lines + page thumbnail to Gemini and returns structured
    `replace` / `erase` operations anchored directly to exact PDF line IDs (100% exact font/size/color/baseline!).
    """
    try:
        from google.genai import types
    except ImportError as exc:
        raise AIClientError(f"Chưa cài thư viện google-genai: {exc}") from exc

    img_w, img_h = page_img.size
    jpeg_bytes, _ = _pil_to_jpeg_bytes(page_img, max_side=1280, quality=85)

    # Compact line catalog with normalized spatial positions so AI understands layout ("góc dưới phải", "cột thành tiền")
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
- If the user asks to replace a specific word/date/name/number that appears inside a longer line (e.g. changing '05/12/2026' inside 'Hà Nội, ngày 05/12/2026'), prefer setting `match_substring` to the exact old substring and `new_text` to ONLY the new substring so surrounding words stay 100% untouched!
- If the entire line changes or recalculates cleanly as a whole, set `match_substring` to "" and `new_text` to the full updated line.
- Never invent line IDs that do not exist in the list."""

    def _invoke(client: Any) -> Any:
        return client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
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
        operation_label=f"AI Command Planner ({model})",
    )
    raw_text = getattr(response, "text", None) or ""
    if not raw_text:
        raise AIClientError("AI không trả về kế hoạch chỉnh sửa. Vui lòng thử diễn đạt lại lệnh rõ hơn.")

    try:
        data = _extract_json_block(raw_text)
    except Exception as exc:
        raise AIClientError(f"Không đọc được JSON kế hoạch từ AI: {exc}\n{raw_text[:260]}") from exc

    return {
        "summary": str(data.get("summary", "Đã lập kế hoạch chỉnh sửa")),
        "needs_visual_ai": bool(data.get("needs_visual_ai", False)),
        "visual_prompt": str(data.get("visual_prompt", "")),
        "operations": data.get("operations") if isinstance(data.get("operations"), list) else [],
        "_meta": meta,
    }


def plan_command_on_image_gemini(
    api_key: str | Sequence[str],
    command: str,
    full_img: Image.Image,
    model: str = "gemini-2.5-flash",
) -> Dict[str, Any]:
    """PDFSimpli-style Command Planner for Images & Scanned PDFs (no text layer).
    Uses Gemini Vision native 0..1000 `box_2d` localization + CV exact pixel calibration
    so every planned text edit automatically gets true ink color, bg color, baseline, and exact size!
    """
    try:
        from google.genai import types
    except ImportError as exc:
        raise AIClientError(f"Chưa cài thư viện google-genai: {exc}") from exc

    img_w, img_h = full_img.size
    jpeg_bytes, _ = _pil_to_jpeg_bytes(full_img, max_side=1600, quality=92)

    prompt = f"""You are a precision Vietnamese/English Document & Image Editor assistant (like PDFSimpli AI).
The user gave this editing command for the attached image:
\"\"\"{command.strip()}\"\"\"

Locate EVERY text region on the image that must be edited or erased to fulfill this command.
Return ONLY a valid JSON object with this exact schema:
{{
  "summary": "<short Vietnamese summary of what will be changed>",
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
      "override_color_hex": "<optional '#RRGGBB' ONLY if user explicitly requested a new text color, otherwise null>",
      "reason": "<brief Vietnamese explanation>"
    }}
  ]
}}

CRITICAL bounding box rules:
- `box_2d` MUST be `[ymin, xmin, ymax, xmax]` normalized to integers in `[0, 1000]` (0=top/left, 1000=bottom/right).
- Wrap `box_2d` tightly around ONLY the exact target text/number/phrase being changed (do NOT include unrelated neighboring columns or table gridlines if avoidable).
- Preserve exact Vietnamese diacritics and uppercase/lowercase style."""

    def _invoke(client: Any) -> Any:
        return client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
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
        operation_label=f"AI Image Command Planner ({model})",
    )
    raw_text = getattr(response, "text", None) or ""
    if not raw_text:
        raise AIClientError("AI không trả về kế hoạch chỉnh sửa. Hãy thử diễn đạt lại lệnh cụ thể hơn.")

    try:
        data = _extract_json_block(raw_text)
    except Exception as exc:
        raise AIClientError(f"Không đọc được JSON kế hoạch từ AI: {exc}\n{raw_text[:260]}") from exc

    raw_ops = data.get("operations") if isinstance(data.get("operations"), list) else []
    calibrated_ops: List[Dict[str, Any]] = []

    for op in raw_ops:
        b2d = op.get("box_2d")
        if not isinstance(b2d, (list, tuple)) or len(b2d) != 4:
            continue
        try:
            ymin, xmin, ymax, xmax = [float(v) for v in b2d]
        except Exception:
            continue
        x1 = max(0, min(img_w - 2, int(round(xmin * img_w / 1000.0))))
        y1 = max(0, min(img_h - 2, int(round(ymin * img_h / 1000.0))))
        x2 = max(x1 + 4, min(img_w, int(round(xmax * img_w / 1000.0))))
        y2 = max(y1 + 4, min(img_h, int(round(ymax * img_h / 1000.0))))
        # Add small safety margin (3px) so tight VLM box never clips diacritics
        box = (max(0, x1 - 3), max(0, y1 - 3), min(img_w, x2 + 3), min(img_h, y2 + 3))

        old_txt = unicodedata.normalize("NFC", str(op.get("old_text", "")))
        new_txt = unicodedata.normalize("NFC", str(op.get("new_text", "")))
        action = str(op.get("action", "replace")).lower()
        if action not in ("replace", "erase"):
            action = "replace"
        if action == "erase":
            new_txt = ""

        mapped_font = map_ai_family_to_font(str(op.get("font_family", "Times New Roman")))
        is_bold = bool(op.get("bold", False))
        is_italic = bool(op.get("italic", False))

        # Run exact CV typography measurement inside full-resolution box!
        cv_info = analyze_box_typography_cv(
            img=full_img,
            box=box,
            known_text=old_txt,
            font_name=mapped_font,
            bold=is_bold,
            italic=is_italic,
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

        calibrated_ops.append(
            {
                "enabled": True,
                "action": action,
                "box": box,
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
                "bg_mode": "stroke_inpaint",
                "ink_blend": "multiply" if cv_info["est_noise"] >= 1.5 else "normal",
                "realism_blur": cv_info["est_blur"],
                "realism_grain": cv_info["est_noise"],
                "reason": str(op.get("reason", "")),
                "source": "image+cv",
            }
        )

    return {
        "summary": str(data.get("summary", "Đã lập kế hoạch chỉnh sửa")),
        "needs_visual_ai": bool(data.get("needs_visual_ai", False)),
        "visual_prompt": str(data.get("visual_prompt", "")),
        "operations": calibrated_ops,
        "_meta": meta,
    }


def execute_visual_command_gemini(
    api_key: str | Sequence[str],
    original_img: Image.Image,
    instruction: str,
    model: str = "gemini-2.5-flash-image",
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Execute a natural-language visual edit command directly via Gemini Image Edit model
    (ideal for removing stamps/watermarks, brightening/cleaning scanned paper, removing stains).
    """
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
        "You are a professional document and photo restoration studio. "
        f"Apply ONLY this exact user instruction to the image: {instruction.strip()}. "
        "Keep ALL other text, numbers, table lines, framing, aspect ratio, and layout 100% identical and sharp. "
        "Return ONLY the edited image."
    )

    def _invoke(client: Any) -> Any:
        return client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=orig_png, mime_type="image/png"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE", "TEXT"],
            ),
        )

    response, meta = _run_gemini_with_fallback(
        api_key,
        _invoke,
        operation_label=f"Gemini Visual Command ({model})",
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
        raise AIClientError(f"Gemini ({model}) không trả về ảnh đã xử lý. Chi tiết: {msg[:250]}")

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
    """Use Gemini native image-editing model (with multi-key fallback & sub-pixel seam alignment)
    to erase masked content cleanly.
    """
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
            f"(như `gemini-2.5-flash-image` hoặc `gemini-3.1-flash-image`). Chi tiết: {msg[:250]}"
        )

    # Sub-pixel phase-correlation seam alignment + border color matching!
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

    blended_crop = blend_inpainted_region(crop_img, out_img, crop_mask, feather_px=feather_px, align_seam=True)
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
