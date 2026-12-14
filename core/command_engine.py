"""Command Engine: resolves PDFSimpli-style AI command plans and Find-&-Replace requests
into exact, baseline-aligned, color-matched text replacement specs ready for rendering.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from core.document_io import find_pdf_substring_matches
from core.image_ops import analyze_box_typography_cv, estimate_border_color, rgb_to_hex


def _pad_box(box: Tuple[int, int, int, int], w: int, h: int, px: int = 2) -> Tuple[int, int, int, int]:
    return (
        max(0, box[0] - px),
        max(0, box[1] - px),
        min(w, box[2] + px),
        min(h, box[3] + px),
    )


def _find_substring_box_on_line(
    pdf_bytes: bytes,
    page_index: int,
    line_item: Dict[str, Any],
    substring: str,
    dpi: int,
    cached_lines: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Find the exact match of `substring` constrained inside `line_item['box']`."""
    matches = find_pdf_substring_matches(
        pdf_bytes=pdf_bytes,
        page_index=page_index,
        query=substring,
        dpi=dpi,
        cached_lines=cached_lines,
    )
    lx1, ly1, lx2, ly2 = line_item["box"]
    best = None
    best_dist = 1e9
    for m in matches:
        mx1, my1, mx2, my2 = m["box"]
        mcx = (mx1 + mx2) * 0.5
        mcy = (my1 + my2) * 0.5
        if (lx1 - 12) <= mcx <= (lx2 + 12) and (ly1 - 12) <= mcy <= (ly2 + 12):
            dist = abs(mcy - (ly1 + ly2) * 0.5)
            if dist < best_dist:
                best_dist = dist
                best = m
    return best


def resolve_pdf_command_operations(
    raw_ops: List[Dict[str, Any]],
    pdf_bytes: bytes,
    page_index: int,
    dpi: int,
    pdf_lines: List[Dict[str, Any]],
    page_img: Image.Image,
) -> List[Dict[str, Any]]:
    """Bind AI-planned operations onto exact native PDF lines/substrings with 100% original
    font, size (px), RGB ink color, tight ink_box, and exact typographic baseline!
    """
    by_id: Dict[int, Dict[str, Any]] = {int(ln["id"]): ln for ln in pdf_lines}
    img_w, img_h = page_img.size
    resolved: List[Dict[str, Any]] = []

    for op in raw_ops:
        try:
            lid = int(op.get("line_id"))
        except Exception:
            continue
        line = by_id.get(lid)
        if line is None:
            continue

        action = str(op.get("action", "replace")).lower()
        if action not in ("replace", "erase"):
            action = "replace"

        match_sub = unicodedata.normalize("NFC", str(op.get("match_substring") or "")).strip()
        new_txt = "" if action == "erase" else unicodedata.normalize("NFC", str(op.get("new_text") or ""))

        target_meta = None
        if match_sub and match_sub != line["text"]:
            target_meta = _find_substring_box_on_line(
                pdf_bytes=pdf_bytes,
                page_index=page_index,
                line_item=line,
                substring=match_sub,
                dpi=dpi,
                cached_lines=pdf_lines,
            )

        if target_meta is not None:
            raw_box = target_meta["box"]
            ink_box = target_meta["ink_box"]
            baseline_y = target_meta["baseline_y"]
            font_name = target_meta["font_name"]
            font_size_px = int(target_meta["font_size_px"])
            bold = bool(target_meta["bold"])
            italic = bool(target_meta["italic"])
            text_hex = target_meta["text_color_hex"]
            rot = float(target_meta.get("rotation_deg", 0.0))
            old_text = match_sub
        else:
            raw_box = line["box"]
            ink_box = line["box"]
            baseline_y = line["baseline_y"]
            font_name = line["font_name"]
            font_size_px = int(line["font_size_px"])
            bold = bool(line["bold"])
            italic = bool(line["italic"])
            text_hex = line["text_color_hex"]
            rot = float(line.get("rotation_deg", 0.0))
            old_text = line["text"]
            # If AI provided substring + new_text but substring search missed (e.g. ligature/spacing),
            # perform clean text substitution on the full line
            if match_sub and action == "replace" and match_sub in old_text:
                new_txt = old_text.replace(match_sub, new_txt)

        override_c = op.get("override_color_hex")
        if isinstance(override_c, str) and re.fullmatch(r"#?[0-9A-Fa-f]{6}", override_c.strip()):
            text_hex = override_c.strip()
            if not text_hex.startswith("#"):
                text_hex = "#" + text_hex

        clean_box = _pad_box(raw_box, img_w, img_h, px=2)
        bg_hex = rgb_to_hex(estimate_border_color(page_img, clean_box))

        resolved.append(
            {
                "enabled": True,
                "action": action,
                "box": clean_box,
                "ink_box": ink_box,
                "baseline_y": baseline_y,
                "old_text": old_text,
                "text": new_txt,
                "font_name": font_name,
                "font_size_px": font_size_px,
                "bold": bold,
                "italic": italic,
                "text_color_hex": text_hex,
                "bg_color_hex": bg_hex,
                "align": "left",
                "rotation_deg": rot,
                "offset_x": 0,
                "offset_y": 0,
                "bg_mode": "stroke_inpaint",
                "ink_blend": "normal",
                "realism_blur": 0.0,
                "realism_grain": 0.0,
                "auto_fit": False,
                "reason": str(op.get("reason", "")),
                "source": "pdf_native",
            }
        )
    return resolved


def build_find_replace_ops_pdf(
    pdf_bytes: bytes,
    page_index: int,
    dpi: int,
    query: str,
    replacement: str,
    pdf_lines: List[Dict[str, Any]],
    page_img: Image.Image,
) -> List[Dict[str, Any]]:
    """Build zero-token exact Find & Replace specs for a text-layer PDF page."""
    matches = find_pdf_substring_matches(
        pdf_bytes=pdf_bytes,
        page_index=page_index,
        query=query,
        dpi=dpi,
        cached_lines=pdf_lines,
    )
    img_w, img_h = page_img.size
    ops: List[Dict[str, Any]] = []
    repl_nfc = unicodedata.normalize("NFC", replacement)
    for m in matches:
        clean_box = _pad_box(m["box"], img_w, img_h, px=2)
        bg_hex = rgb_to_hex(estimate_border_color(page_img, clean_box))
        ops.append(
            {
                "enabled": True,
                "action": "erase" if not repl_nfc else "replace",
                "box": clean_box,
                "ink_box": m["ink_box"],
                "baseline_y": m["baseline_y"],
                "old_text": m["matched_text"],
                "text": repl_nfc,
                "font_name": m["font_name"],
                "font_size_px": int(m["font_size_px"]),
                "bold": bool(m["bold"]),
                "italic": bool(m["italic"]),
                "text_color_hex": m["text_color_hex"],
                "bg_color_hex": bg_hex,
                "align": "left",
                "rotation_deg": float(m.get("rotation_deg", 0.0)),
                "offset_x": 0,
                "offset_y": 0,
                "bg_mode": "stroke_inpaint",
                "ink_blend": "normal",
                "realism_blur": 0.0,
                "realism_grain": 0.0,
                "auto_fit": False,
                "reason": f"Tìm & thay '{query}'",
                "source": "pdf_native",
            }
        )
    return ops


def build_direct_pdf_line_op(
    line_item: Dict[str, Any],
    new_text: str,
    page_img: Image.Image,
) -> Dict[str, Any]:
    """Create a single precision edit spec from a clicked/edited PDF text line."""
    img_w, img_h = page_img.size
    clean_box = _pad_box(line_item["box"], img_w, img_h, px=2)
    bg_hex = rgb_to_hex(estimate_border_color(page_img, clean_box))
    txt_nfc = unicodedata.normalize("NFC", new_text)
    return {
        "enabled": True,
        "action": "erase" if not txt_nfc.strip() else "replace",
        "box": clean_box,
        "ink_box": line_item["box"],
        "baseline_y": line_item["baseline_y"],
        "old_text": line_item["text"],
        "text": txt_nfc,
        "font_name": line_item["font_name"],
        "font_size_px": int(line_item["font_size_px"]),
        "bold": bool(line_item["bold"]),
        "italic": bool(line_item["italic"]),
        "text_color_hex": line_item["text_color_hex"],
        "bg_color_hex": bg_hex,
        "align": "left",
        "rotation_deg": float(line_item.get("rotation_deg", 0.0)),
        "offset_x": 0,
        "offset_y": 0,
        "bg_mode": "stroke_inpaint",
        "ink_blend": "normal",
        "realism_blur": 0.0,
        "realism_grain": 0.0,
        "auto_fit": False,
        "reason": f"Sửa trực tiếp dòng #{line_item['id'] + 1}",
        "source": "pdf_native",
    }


def enrich_box_from_image_or_pdf(
    active_img: Image.Image,
    box: Tuple[int, int, int, int],
    default_font: str,
    pdf_bytes: Optional[bytes] = None,
    page_index: int = 0,
    pdf_dpi: int = 200,
    cached_pdf_lines: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Immediately populate a newly drawn selection box with:
    1. Exact PDF native text/font/size/color/baseline if it's a selectable PDF (0 tokens, 100% exact!)
    2. Otherwise CV pixel analysis (true ink color, true bg color, ink_box, baseline_y, calibrated size, scan noise).
    """
    from core.document_io import find_pdf_text_in_box

    if pdf_bytes is not None:
        pdf_meta = find_pdf_text_in_box(
            pdf_bytes=pdf_bytes,
            page_index=page_index,
            box=box,
            dpi=pdf_dpi,
            cached_lines=cached_pdf_lines,
        )
        if pdf_meta is not None:
            est_bg = rgb_to_hex(estimate_border_color(active_img, box))
            return {
                "text": pdf_meta["text"],
                "font_name": pdf_meta["font_name"],
                "font_size_px": int(pdf_meta["font_size_px"]),
                "bold": bool(pdf_meta["bold"]),
                "italic": bool(pdf_meta["italic"]),
                "text_color_hex": pdf_meta["text_color_hex"],
                "bg_color_hex": est_bg,
                "align": pdf_meta["alignment"],
                "rotation_deg": float(pdf_meta.get("rotation_deg", 0.0)),
                "ink_box": pdf_meta["ink_box"],
                "baseline_y": pdf_meta["baseline_y"],
                "est_noise": 0.0,
                "est_blur": 0.0,
                "source": "pdf_native",
                "pdf_font_raw": pdf_meta.get("pdf_font", ""),
            }

    cv_meta = analyze_box_typography_cv(
        img=active_img,
        box=box,
        known_text="",
        font_name=default_font,
    )
    return {
        "text": "",
        "font_name": default_font,
        "font_size_px": int(cv_meta["font_size_px"]),
        "bold": False,
        "italic": False,
        "text_color_hex": cv_meta["text_color_hex"],
        "bg_color_hex": cv_meta["bg_color_hex"],
        "align": cv_meta["alignment"],
        "rotation_deg": float(cv_meta.get("rotation_deg", 0.0)),
        "ink_box": cv_meta["ink_box"],
        "baseline_y": cv_meta["baseline_y"],
        "est_noise": float(cv_meta["est_noise"]),
        "est_blur": float(cv_meta["est_blur"]),
        "source": "cv_pixel",
        "pdf_font_raw": "",
    }
