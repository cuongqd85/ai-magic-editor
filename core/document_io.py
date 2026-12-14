"""Document I/O utilities for images (PNG/JPG/WEBP) and multi-page PDFs via PyMuPDF,
including exact PDF text-layer metadata extraction (font, size, RGB color, baseline, search).
"""

from __future__ import annotations

import io
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]
from PIL import Image, ImageOps

from core.fonts import parse_pdf_font_info


def _int_color_to_hex(color_int: int) -> str:
    """Convert PyMuPDF 24-bit integer sRGB color to '#RRGGBB'."""
    c = int(color_int) & 0xFFFFFF
    r = (c >> 16) & 0xFF
    g = (c >> 8) & 0xFF
    b = c & 0xFF
    return f"#{r:02X}{g:02X}{b:02X}"


def load_image_from_bytes(data: bytes) -> Image.Image:
    """Open an image from bytes, honoring EXIF orientation and converting to RGB."""
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        if img.mode == "RGBA":
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[3])
            return bg
        return img.convert("RGB")
    return img


def get_pdf_page_count(pdf_bytes: bytes) -> int:
    """Return number of pages in a PDF byte buffer."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        return len(doc)


def render_pdf_page(pdf_bytes: bytes, page_index: int, dpi: int = 200) -> Image.Image:
    """Render a 0-based PDF page to an RGB PIL Image at the requested DPI."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        page_index = max(0, min(page_index, len(doc) - 1))
        page = doc[page_index]
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)


def extract_pdf_text_lines(
    pdf_bytes: bytes,
    page_index: int,
    dpi: int = 200,
) -> List[Dict[str, Any]]:
    """Extract all selectable text lines on a PDF page with EXACT pixel coordinates,
    baseline Y, font family, bold/italic, font size (px), and RGB ink color.
    Returns empty list for scanned/image-only PDFs.
    """
    lines_out: List[Dict[str, Any]] = []
    zoom = dpi / 72.0

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        if not len(doc):
            return []
        page_index = max(0, min(page_index, len(doc) - 1))
        page = doc[page_index]
        page_rect = page.rect
        ox_pt, oy_pt = float(page_rect.x0), float(page_rect.y0)
        img_w = max(1, int(round(page_rect.width * zoom)))
        img_h = max(1, int(round(page_rect.height * zoom)))

        raw = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)
        line_id = 0
        for block in raw.get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            for line in block.get("lines", []):
                spans = [s for s in line.get("spans", []) if (s.get("text") or "").strip()]
                if not spans:
                    continue

                full_text = "".join(s.get("text", "") for s in line.get("spans", []))
                full_text = unicodedata.normalize("NFC", full_text).strip()
                if not full_text:
                    continue

                # Determine dominant style weighted by non-whitespace character count
                style_weights: Counter[Tuple[str, bool, bool, int, str]] = Counter()
                span_records: List[Dict[str, Any]] = []
                baselines: List[float] = []

                for sp in spans:
                    sp_txt = unicodedata.normalize("NFC", sp.get("text", ""))
                    weight = max(1, len(sp_txt.strip()))
                    mapped_font, is_bold, is_italic = parse_pdf_font_info(
                        str(sp.get("font", "")), int(sp.get("flags", 0))
                    )
                    sz_px = max(6, int(round(float(sp.get("size", 12.0)) * zoom)))
                    hex_c = _int_color_to_hex(int(sp.get("color", 0)))
                    style_weights[(mapped_font, is_bold, is_italic, sz_px, hex_c)] += weight

                    sb = sp.get("bbox", line.get("bbox", (0, 0, 1, 1)))
                    orig = sp.get("origin", (sb[0], sb[3]))
                    base_y = (float(orig[1]) - oy_pt) * zoom
                    baselines.append(base_y)

                    sx1 = max(0, min(img_w - 1, int(round((float(sb[0]) - ox_pt) * zoom))))
                    sy1 = max(0, min(img_h - 1, int(round((float(sb[1]) - oy_pt) * zoom))))
                    sx2 = max(sx1 + 1, min(img_w, int(round((float(sb[2]) - ox_pt) * zoom))))
                    sy2 = max(sy1 + 1, min(img_h, int(round((float(sb[3]) - oy_pt) * zoom))))

                    span_records.append(
                        {
                            "text": sp_txt,
                            "box": (sx1, sy1, sx2, sy2),
                            "baseline_y": base_y,
                            "pdf_font": str(sp.get("font", "")),
                            "font_name": mapped_font,
                            "bold": is_bold,
                            "italic": is_italic,
                            "font_size_px": sz_px,
                            "text_color_hex": hex_c,
                        }
                    )

                dom_font, dom_bold, dom_italic, dom_sz, dom_hex = style_weights.most_common(1)[0][0]
                lb = line.get("bbox", (0, 0, 1, 1))
                lx1 = max(0, min(img_w - 1, int(round((float(lb[0]) - ox_pt) * zoom))))
                ly1 = max(0, min(img_h - 1, int(round((float(lb[1]) - oy_pt) * zoom))))
                lx2 = max(lx1 + 2, min(img_w, int(round((float(lb[2]) - ox_pt) * zoom))))
                ly2 = max(ly1 + 2, min(img_h, int(round((float(lb[3]) - oy_pt) * zoom))))

                # Direction angle (usually 0 deg for horizontal lines)
                dir_vec = line.get("dir", (1.0, 0.0))
                import math

                rot_deg = round(math.degrees(math.atan2(float(dir_vec[1]), float(dir_vec[0]))), 1)
                if abs(rot_deg) < 0.8:
                    rot_deg = 0.0

                dom_pdf_font = span_records[0]["pdf_font"]
                lines_out.append(
                    {
                        "id": line_id,
                        "text": full_text,
                        "box": (lx1, ly1, lx2, ly2),
                        "baseline_y": float(sum(baselines) / len(baselines)) if baselines else float(ly2),
                        "pdf_font": dom_pdf_font,
                        "font_name": dom_font,
                        "bold": dom_bold,
                        "italic": dom_italic,
                        "font_size_px": dom_sz,
                        "text_color_hex": dom_hex,
                        "rotation_deg": rot_deg,
                        "spans": span_records,
                    }
                )
                line_id += 1

    # Sort top-to-bottom, left-to-right for natural reading order
    lines_out.sort(key=lambda r: (round(r["box"][1] / 8), r["box"][0]))
    for idx, item in enumerate(lines_out):
        item["id"] = idx
    return lines_out


def _box_overlap_ratio(inner: Tuple[int, int, int, int], outer: Tuple[int, int, int, int]) -> float:
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    inner_area = max(1.0, float((inner[2] - inner[0]) * (inner[3] - inner[1])))
    return inter / inner_area


def find_pdf_text_in_box(
    pdf_bytes: bytes,
    page_index: int,
    box: Tuple[int, int, int, int],
    dpi: int = 200,
    cached_lines: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Inspect a user-drawn selection `box` against the PDF's native text layer.
    Returns exact text, font, size, color, bold/italic, tight ink_box, and baseline_y
    if selectable PDF text exists inside `box`; otherwise returns None (scanned PDF).
    """
    lines = cached_lines if cached_lines is not None else extract_pdf_text_lines(pdf_bytes, page_index, dpi=dpi)
    if not lines:
        return None

    matched_lines: List[Dict[str, Any]] = []
    for ln in lines:
        # Match spans that either lie inside `box` OR contain `box` (e.g. searching/selecting a word inside a long span)
        hit_spans = [
            sp
            for sp in ln["spans"]
            if _box_overlap_ratio(sp["box"], box) >= 0.35
            or _box_overlap_ratio(box, sp["box"]) >= 0.35
            or (
                box[0] <= (sp["box"][0] + sp["box"][2]) * 0.5 <= box[2]
                and box[1] <= (sp["box"][1] + sp["box"][3]) * 0.5 <= box[3]
            )
            or (
                sp["box"][0] <= (box[0] + box[2]) * 0.5 <= sp["box"][2]
                and sp["box"][1] <= (box[1] + box[3]) * 0.5 <= sp["box"][3]
            )
        ]
        if hit_spans:
            matched_lines.append(
                {
                    "line": ln,
                    "spans": hit_spans,
                }
            )

    if not matched_lines:
        return None

    text_rows: List[str] = []
    style_weights: Counter[Tuple[str, bool, bool, int, str]] = Counter()
    all_x1: List[int] = []
    all_y1: List[int] = []
    all_x2: List[int] = []
    all_y2: List[int] = []
    line_baselines: List[float] = []
    rotations: List[float] = []
    pdf_fonts: Counter[str] = Counter()

    for m in matched_lines:
        sp_list = m["spans"]
        row_txt = unicodedata.normalize("NFC", "".join(s["text"] for s in sp_list)).strip()
        if not row_txt:
            continue
        text_rows.append(row_txt)
        line_baselines.append(float(sum(s["baseline_y"] for s in sp_list) / len(sp_list)))
        rotations.append(float(m["line"].get("rotation_deg", 0.0)))
        for s in sp_list:
            w = max(1, len(s["text"].strip()))
            style_weights[(s["font_name"], s["bold"], s["italic"], s["font_size_px"], s["text_color_hex"])] += w
            pdf_fonts[s["pdf_font"]] += w
            all_x1.append(s["box"][0])
            all_y1.append(s["box"][1])
            all_x2.append(s["box"][2])
            all_y2.append(s["box"][3])

    if not text_rows or not style_weights:
        return None

    dom_font, dom_bold, dom_italic, dom_sz, dom_hex = style_weights.most_common(1)[0][0]
    ink_box = (min(all_x1), min(all_y1), max(all_x2), max(all_y2))

    # If the user selected a narrow sub-region inside a wide single span (e.g. just one word/date),
    # refine the extracted text & ink_box using PyMuPDF word boxes so we only capture selected words!
    if (ink_box[2] - ink_box[0]) > (box[2] - box[0]) * 1.35:
        try:
            zoom = dpi / 72.0
            with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
                if len(doc):
                    pg = doc[max(0, min(page_index, len(doc) - 1))]
                    ox_pt, oy_pt = float(pg.rect.x0), float(pg.rect.y0)
                    clip_rect = fitz.Rect(
                        ox_pt + box[0] / zoom,
                        oy_pt + box[1] / zoom,
                        ox_pt + box[2] / zoom,
                        oy_pt + box[3] / zoom,
                    )
                    words = pg.get_text("words", clip=clip_rect)
                    if words:
                        # Group words by line index (block_no, line_no)
                        words.sort(key=lambda w: (w[5], w[6], w[7]))
                        grouped: Dict[Tuple[int, int], List[str]] = {}
                        wx1s, wy1s, wx2s, wy2s = [], [], [], []
                        for wd in words:
                            w_txt = unicodedata.normalize("NFC", str(wd[4])).strip()
                            if not w_txt:
                                continue
                            grouped.setdefault((int(wd[5]), int(wd[6])), []).append(w_txt)
                            wx1s.append(int(round((float(wd[0]) - ox_pt) * zoom)))
                            wy1s.append(int(round((float(wd[1]) - oy_pt) * zoom)))
                            wx2s.append(int(round((float(wd[2]) - ox_pt) * zoom)))
                            wy2s.append(int(round((float(wd[3]) - oy_pt) * zoom)))
                        if grouped and wx1s:
                            text_rows = [" ".join(ws) for ws in grouped.values()]
                            ink_box = (
                                max(0, min(wx1s)),
                                max(0, min(wy1s)),
                                max(wx2s),
                                max(wy2s),
                            )
        except Exception:
            pass

    # Estimate alignment of ink_box inside user's drawn box
    left_gap = max(0, ink_box[0] - box[0])
    right_gap = max(0, box[2] - ink_box[2])
    bw = max(1, box[2] - box[0])
    if left_gap > bw * 0.12 and right_gap > bw * 0.12 and abs(left_gap - right_gap) <= max(14, bw * 0.14):
        align = "center"
    elif right_gap < left_gap * 0.45 and left_gap > 16:
        align = "right"
    else:
        align = "left"

    return {
        "text": "\n".join(text_rows),
        "font_name": dom_font,
        "pdf_font": pdf_fonts.most_common(1)[0][0] if pdf_fonts else "",
        "bold": dom_bold,
        "italic": dom_italic,
        "font_size_px": dom_sz,
        "text_color_hex": dom_hex,
        "alignment": align,
        "rotation_deg": rotations[0] if rotations else 0.0,
        "ink_box": ink_box,
        "baseline_y": line_baselines[0] if len(line_baselines) == 1 else None,
        "line_baselines": line_baselines,
        "source": "pdf_native",
    }


def find_pdf_substring_matches(
    pdf_bytes: bytes,
    page_index: int,
    query: str,
    dpi: int = 200,
    cached_lines: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Locate exact pixel boxes + exact PDF style metadata for every occurrence of `query` on a PDF page."""
    q = (query or "").strip()
    if not q:
        return []

    zoom = dpi / 72.0
    lines = cached_lines if cached_lines is not None else extract_pdf_text_lines(pdf_bytes, page_index, dpi=dpi)
    matches: List[Dict[str, Any]] = []

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        if not len(doc):
            return []
        page_index = max(0, min(page_index, len(doc) - 1))
        page = doc[page_index]
        page_rect = page.rect
        ox_pt, oy_pt = float(page_rect.x0), float(page_rect.y0)
        img_w = max(1, int(round(page_rect.width * zoom)))
        img_h = max(1, int(round(page_rect.height * zoom)))

        rects = page.search_for(q)
        for r in rects:
            x1 = max(0, min(img_w - 1, int(round((float(r.x0) - ox_pt) * zoom))))
            y1 = max(0, min(img_h - 1, int(round((float(r.y0) - oy_pt) * zoom))))
            x2 = max(x1 + 2, min(img_w, int(round((float(r.x1) - ox_pt) * zoom))))
            y2 = max(y1 + 2, min(img_h, int(round((float(r.y1) - oy_pt) * zoom))))
            hit_box = (x1, y1, x2, y2)

            meta = find_pdf_text_in_box(pdf_bytes, page_index, hit_box, dpi=dpi, cached_lines=lines)
            if meta is not None:
                matches.append(
                    {
                        "box": hit_box,
                        "ink_box": hit_box,
                        "matched_text": q,
                        "font_name": meta["font_name"],
                        "pdf_font": meta["pdf_font"],
                        "bold": meta["bold"],
                        "italic": meta["italic"],
                        "font_size_px": meta["font_size_px"],
                        "text_color_hex": meta["text_color_hex"],
                        "baseline_y": meta["baseline_y"],
                        "rotation_deg": meta["rotation_deg"],
                        "alignment": "left",
                        "source": "pdf_native",
                    }
                )
    return matches


def export_image_to_png_bytes(img: Image.Image) -> bytes:
    """Encode PIL Image as lossless PNG bytes (fast compress_level=1 for snappy UI)."""
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def export_image_to_single_page_pdf_bytes(img: Image.Image) -> bytes:
    """Wrap a single PIL Image into a crisp 1-page PDF matching its aspect ratio."""
    doc = fitz.open()
    w_pt = img.width * 72.0 / 150.0
    h_pt = img.height * 72.0 / 150.0
    page = doc.new_page(width=w_pt, height=h_pt)
    png_bytes = export_image_to_png_bytes(img)
    page.insert_image(fitz.Rect(0, 0, w_pt, h_pt), stream=png_bytes)
    out = doc.tobytes(deflate=True)
    doc.close()
    return out


def export_edited_pdf_bytes(
    original_pdf_bytes: bytes,
    edited_pages: Dict[int, Image.Image],
) -> bytes:
    """Rebuild original multi-page PDF replacing only edited pages with crisp PNG renders."""
    src_doc = fitz.open(stream=original_pdf_bytes, filetype="pdf")
    out_doc = fitz.open()
    try:
        for idx in range(len(src_doc)):
            if idx in edited_pages:
                orig_rect = src_doc[idx].rect
                new_page = out_doc.new_page(width=orig_rect.width, height=orig_rect.height)
                png_bytes = export_image_to_png_bytes(edited_pages[idx])
                new_page.insert_image(orig_rect, stream=png_bytes)
            else:
                out_doc.insert_pdf(src_doc, from_page=idx, to_page=idx)
        return out_doc.tobytes(deflate=True)
    finally:
        src_doc.close()
        out_doc.close()
