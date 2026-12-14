"""Image processing operations: Zoom/Focus-Crop coordinate mapping, CV exact typography
analysis (true ink color, bg color, tight ink box, baseline, font-size calibration),
stroke-aware background removal, baseline-accurate anti-aliased text rendering with scan
realism, Eyedropper, Redaction/Shapes/Arrows, Before/After comparison, AI inpaint seam
alignment, local illumination-corrected stamp cutout, and compositing.
"""

from __future__ import annotations

import math
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from core.fonts import load_pil_font


def hex_to_rgb(hex_color: str, default: Tuple[int, int, int] = (20, 20, 20)) -> Tuple[int, int, int]:
    """Parse '#RRGGBB' or 'RRGGBB' into an (R, G, B) tuple."""
    if not hex_color:
        return default
    s = hex_color.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return default
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return default


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    """Convert (R, G, B) tuple to '#RRGGBB'."""
    r, g, b = (max(0, min(255, int(c))) for c in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def compute_canvas_size(
    img_w: int,
    img_h: int,
    max_width: int = 1040,
    max_height: int = 760,
    zoom_pct: int = 100,
) -> Tuple[int, int]:
    """Compute st_canvas dimensions honoring aspect ratio and Zoom percentage (50%–300%)."""
    base_scale = min(max_width / max(1, img_w), max_height / max(1, img_h))
    zoom_factor = max(0.5, min(3.0, zoom_pct / 100.0))
    scale = base_scale * zoom_factor
    cw = max(160, int(round(img_w * scale)))
    ch = max(120, int(round(img_h * scale)))
    max_axis = max(cw, ch)
    if max_axis > 3400:
        shrink = 3400.0 / max_axis
        cw = max(160, int(round(cw * shrink)))
        ch = max(120, int(round(ch * shrink)))
    return cw, ch


def _rect_obj_to_full_coords(
    obj: Dict[str, Any],
    canvas_w: int,
    canvas_h: int,
    view_w: int,
    view_h: int,
    viewport_offset: Tuple[int, int] = (0, 0),
    full_size: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[Tuple[int, int, int, int], float]]:
    sx = view_w / max(1, canvas_w)
    sy = view_h / max(1, canvas_h)

    left = float(obj.get("left", 0.0))
    top = float(obj.get("top", 0.0))
    width = float(obj.get("width", 0.0)) * float(obj.get("scaleX", 1.0))
    height = float(obj.get("height", 0.0)) * float(obj.get("scaleY", 1.0))
    if width < 0:
        left += width
        width = abs(width)
    if height < 0:
        top += height
        height = abs(height)
    origin_map = {"left": 0.0, "top": 0.0, "center": 0.5, "right": 1.0, "bottom": 1.0}
    left -= origin_map.get(str(obj.get("originX", "left")).lower(), 0.0) * width
    top -= origin_map.get(str(obj.get("originY", "top")).lower(), 0.0) * height

    ox, oy = viewport_offset
    fw, fh = full_size if full_size is not None else (view_w + ox, view_h + oy)

    x1 = max(0, min(fw - 1, int(round(left * sx)) + ox))
    y1 = max(0, min(fh - 1, int(round(top * sy)) + oy))
    x2 = max(x1 + 2, min(fw, int(round((left + width) * sx)) + ox))
    y2 = max(y1 + 2, min(fh, int(round((top + height) * sy)) + oy))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    angle = float(obj.get("angle", 0.0))
    if angle > 180.0:
        angle -= 360.0
    return (x1, y1, x2, y2), round(angle, 1)


def extract_all_rect_transforms(
    json_data: Optional[dict],
    canvas_w: int,
    canvas_h: int,
    view_w: int,
    view_h: int,
    viewport_offset: Tuple[int, int] = (0, 0),
    full_size: Optional[Tuple[int, int]] = None,
) -> List[Tuple[Tuple[int, int, int, int], float]]:
    """Extract ALL drawn rectangles and their angles in full image coordinates."""
    if not json_data:
        return []
    objects = json_data.get("objects") or []
    out: List[Tuple[Tuple[int, int, int, int], float]] = []
    for obj in objects:
        otype = str(obj.get("type", "")).strip().lower()
        if otype not in ("rect", "labeledrect"):
            continue
        parsed = _rect_obj_to_full_coords(
            obj, canvas_w, canvas_h, view_w, view_h, viewport_offset, full_size
        )
        if parsed is not None:
            out.append(parsed)
    return out


def extract_all_rects(
    json_data: Optional[dict],
    canvas_w: int,
    canvas_h: int,
    view_w: int,
    view_h: int,
    viewport_offset: Tuple[int, int] = (0, 0),
    full_size: Optional[Tuple[int, int]] = None,
) -> List[Tuple[int, int, int, int]]:
    """Extract ALL drawn rectangles in full image coordinates."""
    return [
        box
        for box, _ in extract_all_rect_transforms(
            json_data, canvas_w, canvas_h, view_w, view_h, viewport_offset, full_size
        )
    ]


def extract_latest_rect_transform(
    json_data: Optional[dict],
    canvas_w: int,
    canvas_h: int,
    view_w: int,
    view_h: int,
    viewport_offset: Tuple[int, int] = (0, 0),
    full_size: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[Tuple[int, int, int, int], float]]:
    """Extract the most recently drawn rectangle (x1, y1, x2, y2) and its rotation angle (deg)."""
    all_rects = extract_all_rect_transforms(
        json_data, canvas_w, canvas_h, view_w, view_h, viewport_offset, full_size
    )
    return all_rects[-1] if all_rects else None


def extract_latest_rect(
    json_data: Optional[dict],
    canvas_w: int,
    canvas_h: int,
    view_w: int,
    view_h: int,
    viewport_offset: Tuple[int, int] = (0, 0),
    full_size: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Extract the most recently drawn rectangle from Fabric.js canvas JSON in full image coords."""
    res = extract_latest_rect_transform(
        json_data, canvas_w, canvas_h, view_w, view_h, viewport_offset, full_size
    )
    return res[0] if res is not None else None


def extract_latest_point(
    json_data: Optional[dict],
    canvas_w: int,
    canvas_h: int,
    view_w: int,
    view_h: int,
    viewport_offset: Tuple[int, int] = (0, 0),
    full_size: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[int, int]]:
    """Extract the most recently clicked point (from 'point' / 'circle' mode) in full image coords."""
    if not json_data:
        return None
    objects = json_data.get("objects") or []
    pts = [o for o in objects if str(o.get("type", "")).strip().lower() in ("circle", "point")]
    if not pts:
        return None
    obj = pts[-1]
    sx = view_w / max(1, canvas_w)
    sy = view_h / max(1, canvas_h)

    left = float(obj.get("left", 0.0))
    top = float(obj.get("top", 0.0))
    radius = float(obj.get("radius", 0.0))
    ox_mode = str(obj.get("originX", "left")).lower()
    oy_mode = str(obj.get("originY", "top")).lower()
    cx = left + (radius * float(obj.get("scaleX", 1.0)) if ox_mode == "left" else 0.0)
    cy = top + (radius * float(obj.get("scaleY", 1.0)) if oy_mode == "top" else 0.0)

    ox, oy = viewport_offset
    fw, fh = full_size if full_size is not None else (view_w + ox, view_h + oy)
    px = max(0, min(fw - 1, int(round(cx * sx)) + ox))
    py = max(0, min(fh - 1, int(round(cy * sy)) + oy))
    return (px, py)


def sample_color_at_point(
    img: Image.Image,
    x: int,
    y: int,
    radius: int = 1,
) -> Tuple[Tuple[int, int, int], str]:
    """Sample median RGB color around (x, y) (radius=0 for exact 1px, radius=1 for 3x3 denoised)."""
    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    x = max(0, min(w - 1, int(x)))
    y = max(0, min(h - 1, int(y)))
    if radius <= 0:
        px = arr[y, x]
        rgb = (int(px[0]), int(px[1]), int(px[2]))
    else:
        patch = arr[max(0, y - radius) : min(h, y + radius + 1), max(0, x - radius) : min(w, x + radius + 1)]
        med = np.median(patch.reshape(-1, 3), axis=0)
        rgb = (int(med[0]), int(med[1]), int(med[2]))
    return rgb, rgb_to_hex(rgb)


def extract_shapes_from_canvas(
    json_data: Optional[dict],
    canvas_w: int,
    canvas_h: int,
    view_w: int,
    view_h: int,
    viewport_offset: Tuple[int, int] = (0, 0),
    full_size: Optional[Tuple[int, int]] = None,
) -> List[Dict[str, Any]]:
    """Extract drawn rects and lines from Fabric.js JSON into full-image coordinates."""
    if not json_data:
        return []
    objects = json_data.get("objects") or []
    sx = view_w / max(1, canvas_w)
    sy = view_h / max(1, canvas_h)
    ox, oy = viewport_offset
    fw, fh = full_size if full_size is not None else (view_w + ox, view_h + oy)

    shapes: List[Dict[str, Any]] = []
    for obj in objects:
        otype = str(obj.get("type", "")).strip().lower()
        if otype in ("rect", "labeledrect"):
            parsed = _rect_obj_to_full_coords(
                obj, canvas_w, canvas_h, view_w, view_h, viewport_offset, full_size
            )
            if parsed is not None:
                shapes.append({"type": "rect", "box": parsed[0], "angle": parsed[1]})
        elif otype == "line":
            left = float(obj.get("left", 0.0))
            top = float(obj.get("top", 0.0))
            x1_rel = float(obj.get("x1", 0.0))
            y1_rel = float(obj.get("y1", 0.0))
            x2_rel = float(obj.get("x2", 0.0))
            y2_rel = float(obj.get("y2", 0.0))
            scale_x = float(obj.get("scaleX", 1.0))
            scale_y = float(obj.get("scaleY", 1.0))
            min_x = min(x1_rel, x2_rel)
            min_y = min(y1_rel, y2_rel)
            if str(obj.get("originX", "left")).lower() == "center":
                cx_line = left
                cy_line = top
                ax1 = cx_line + x1_rel * scale_x
                ay1 = cy_line + y1_rel * scale_y
                ax2 = cx_line + x2_rel * scale_x
                ay2 = cy_line + y2_rel * scale_y
            else:
                ax1 = left + (x1_rel - min_x) * scale_x
                ay1 = top + (y1_rel - min_y) * scale_y
                ax2 = left + (x2_rel - min_x) * scale_x
                ay2 = top + (y2_rel - min_y) * scale_y

            p1 = (
                max(0, min(fw - 1, int(round(ax1 * sx)) + ox)),
                max(0, min(fh - 1, int(round(ay1 * sy)) + oy)),
            )
            p2 = (
                max(0, min(fw - 1, int(round(ax2 * sx)) + ox)),
                max(0, min(fh - 1, int(round(ay2 * sy)) + oy)),
            )
            shapes.append({"type": "line", "p1": p1, "p2": p2})
    return shapes


def extract_mask_from_canvas(
    canvas_image_data: Optional[np.ndarray],
    img_w: int,
    img_h: int,
    dilate_px: int = 6,
    viewport_box: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[Image.Image]:
    """Convert st_canvas RGBA array into a full-resolution binary 'L' mask (255 = edit region)."""
    if canvas_image_data is None or canvas_image_data.size == 0:
        return None
    if canvas_image_data.ndim != 3 or canvas_image_data.shape[2] < 4:
        return None
    alpha = canvas_image_data[:, :, 3]
    if int(np.max(alpha)) == 0:
        return None

    binary = (alpha > 10).astype(np.uint8) * 255

    if viewport_box is not None:
        vx1, vy1, vx2, vy2 = viewport_box
        vw = max(1, vx2 - vx1)
        vh = max(1, vy2 - vy1)
        crop_resized = cv2.resize(binary, (vw, vh), interpolation=cv2.INTER_NEAREST)
        full_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        full_mask[vy1:vy2, vx1:vx2] = crop_resized
        resized = full_mask
    else:
        resized = cv2.resize(binary, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

    if dilate_px > 0:
        k = dilate_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        resized = cv2.dilate(resized, kernel, iterations=1)
    return Image.fromarray(resized, mode="L")


def create_rect_mask(
    img_w: int,
    img_h: int,
    box: Tuple[int, int, int, int],
    expand_px: int = 2,
) -> Image.Image:
    """Create a binary 'L' mask covering the given box."""
    x1, y1, x2, y2 = box
    x1 = max(0, x1 - expand_px)
    y1 = max(0, y1 - expand_px)
    x2 = min(img_w, x2 + expand_px)
    y2 = min(img_h, y2 + expand_px)
    mask = Image.new("L", (img_w, img_h), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle([x1, y1, x2, y2], fill=255)
    return mask


def estimate_border_color(img: Image.Image, box: Tuple[int, int, int, int], margin: int = 4) -> Tuple[int, int, int]:
    """Estimate true background RGB color along the perimeter of `box` with outlier rejection
    (ignores dark table lines or neighboring text strokes touching the border).
    """
    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = max(0, min(w - 1, int(x1))), max(0, min(h - 1, int(y1)))
    x2, y2 = max(x1 + 1, min(w, int(x2))), max(y1 + 1, min(h, int(y2)))

    # Sample thin ring just inside + just outside the perimeter to stay inside table cells
    ox1 = max(0, x1 - margin)
    oy1 = max(0, y1 - margin)
    ox2 = min(w, x2 + margin)
    oy2 = min(h, y2 + margin)

    samples = []
    if oy1 < y1:
        samples.append(arr[oy1:y1, ox1:ox2].reshape(-1, 3))
    if y2 < oy2:
        samples.append(arr[y2:oy2, ox1:ox2].reshape(-1, 3))
    if ox1 < x1:
        samples.append(arr[y1:y2, ox1:x1].reshape(-1, 3))
    if x2 < ox2:
        samples.append(arr[y1:y2, x2:ox2].reshape(-1, 3))

    # Also include inner 2px ring of the box (helps when box sits tightly inside colored cell)
    in_pad = min(2, max(1, (y2 - y1) // 8), max(1, (x2 - x1) // 8))
    samples.append(arr[y1 : y1 + in_pad, x1:x2].reshape(-1, 3))
    samples.append(arr[max(y1, y2 - in_pad) : y2, x1:x2].reshape(-1, 3))

    border_pixels = np.concatenate(samples, axis=0) if samples else arr[y1:y2, x1:x2].reshape(-1, 3)
    if border_pixels.size == 0:
        return (255, 255, 255)

    # Outlier rejection by luminance: keep central 60% closest to median to reject gridlines/ink
    med0 = np.median(border_pixels, axis=0)
    dists = np.linalg.norm(border_pixels.astype(np.float32) - med0.astype(np.float32), axis=1)
    cutoff = float(np.percentile(dists, 65)) + 1.0
    inliers = border_pixels[dists <= cutoff]
    if inliers.size == 0:
        inliers = border_pixels
    med = np.median(inliers, axis=0)
    return (int(round(med[0])), int(round(med[1])), int(round(med[2])))


def _strip_border_gridlines(mask_u8: np.ndarray) -> np.ndarray:
    """Remove thin straight table border lines sitting along the edges of a text selection box
    so they never corrupt ink color, tight bounding box, baseline, or stroke inpainting.
    """
    h, w = mask_u8.shape[:2]
    if h < 8 or w < 8:
        return mask_u8
    cleaned = mask_u8.copy()
    edge_band_y = max(2, min(5, h // 6))
    edge_band_x = max(2, min(5, w // 6))

    # Horizontal gridlines spanning >= 82% of box width near top or bottom edges
    row_cov = (cleaned > 0).mean(axis=1)
    for r in range(edge_band_y):
        if row_cov[r] >= 0.82:
            cleaned[r, :] = 0
    for r in range(h - edge_band_y, h):
        if row_cov[r] >= 0.82:
            cleaned[r, :] = 0

    # Vertical gridlines spanning >= 82% of box height near left or right edges
    col_cov = (cleaned > 0).mean(axis=0)
    for c in range(edge_band_x):
        if col_cov[c] >= 0.82:
            cleaned[:, c] = 0
    for c in range(w - edge_band_x, w):
        if col_cov[c] >= 0.82:
            cleaned[:, c] = 0

    return cleaned


def _segment_ink_in_patch(
    patch_rgb: np.ndarray,
    bg_rgb: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Segment text ink pixels from background inside an RGB patch using CIELAB Delta-E + Otsu.
    Works accurately for dark ink, colored ink (blue/red), and light text on dark headers.
    Returns `(ink_mask_u8, delta_e_f32)`.
    """
    h, w = patch_rgb.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=np.uint8), np.zeros((h, w), dtype=np.float32)

    patch_lab = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg_pixel = np.array([[[bg_rgb[0], bg_rgb[1], bg_rgb[2]]]], dtype=np.uint8)
    bg_lab = cv2.cvtColor(bg_pixel, cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]

    delta_e = np.linalg.norm(patch_lab - bg_lab[None, None, :], axis=2)
    max_de = float(np.max(delta_e))
    if max_de < 12.0:
        return np.zeros((h, w), dtype=np.uint8), delta_e

    # Scale Delta-E to 0..255 for Otsu automatic threshold
    scale = 255.0 / max(max_de, 1.0)
    de_u8 = np.clip(delta_e * scale, 0, 255).astype(np.uint8)
    otsu_val, _ = cv2.threshold(de_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    de_thresh = max(14.0, float(otsu_val) / scale)

    ink_mask = ((delta_e >= de_thresh).astype(np.uint8)) * 255
    ink_mask = _strip_border_gridlines(ink_mask)
    return ink_mask, delta_e


def create_text_stroke_mask(
    img: Image.Image,
    box: Tuple[int, int, int, int],
    dilate_px: int = 2,
) -> Image.Image:
    """Build a stroke-aware binary 'L' mask covering ONLY the text ink strokes inside `box`
    (preserving surrounding paper grain and table gridlines!).
    Falls back to a tight inset rectangle if segmentation finds almost no ink.
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    x1, y1, x2, y2 = box
    x1, y1 = max(0, min(w - 1, int(x1))), max(0, min(h - 1, int(y1)))
    x2, y2 = max(x1 + 1, min(w, int(x2))), max(y1 + 1, min(h, int(y2)))

    bg_rgb = estimate_border_color(rgb, (x1, y1, x2, y2))
    patch = np.asarray(rgb.crop((x1, y1, x2, y2)))
    ink_mask, _ = _segment_ink_in_patch(patch, bg_rgb)

    full_mask = np.zeros((h, w), dtype=np.uint8)
    ink_pixels = int(np.count_nonzero(ink_mask))
    patch_area = max(1, (x2 - x1) * (y2 - y1))

    if ink_pixels < 6 or (ink_pixels / patch_area) > 0.85:
        # Fallback to slightly inset rect if box is blank or solid block
        full_mask[y1:y2, x1:x2] = 255
        return Image.fromarray(full_mask, mode="L")

    if dilate_px > 0:
        k = dilate_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        ink_mask = cv2.dilate(ink_mask, kernel, iterations=1)

    # Keep mask strictly inside the selected box so neighboring lines/table borders stay untouched
    full_mask[y1:y2, x1:x2] = ink_mask
    return Image.fromarray(full_mask, mode="L")


def _estimate_line_baseline_from_mask(line_mask_u8: np.ndarray, line_top_y: int) -> float:
    """Estimate typographic baseline Y coordinate of a single text line from its binary ink mask.
    Distinguishes the main x-height/cap bottom edge from descenders (g, y, p, q, ạ, ệ).
    """
    lh = line_mask_u8.shape[0]
    if lh <= 4:
        return float(line_top_y + lh)

    row_counts = (line_mask_u8 > 0).sum(axis=1).astype(np.float32)
    peak = float(np.max(row_counts))
    if peak <= 0:
        return float(line_top_y + lh * 0.8)

    # Search from bottom upward through lower 42% of the line to find where strong body rows start
    search_start = int(lh * 0.55)
    body_thresh = max(2.0, peak * 0.34)
    baseline_rel = lh - 1
    for r in range(lh - 1, search_start - 1, -1):
        if row_counts[r] >= body_thresh:
            baseline_rel = r + 1
            break
    return float(line_top_y + baseline_rel)


def fit_font_size_to_ink_height(
    font_name: str,
    target_ink_h: float,
    sample_text: str = "",
    bold: bool = False,
    italic: bool = False,
    target_ink_w: Optional[float] = None,
) -> int:
    """Calibrate exact PIL font size (px) so rendered ink height matches measured `target_ink_h`."""
    if target_ink_h <= 3.0:
        return 14

    ref_line = (sample_text or "").strip().splitlines()[0].strip() if sample_text and sample_text.strip() else "Hộg"
    ref_line = unicodedata.normalize("NFC", ref_line)

    dummy = Image.new("L", (16, 16), 0)
    draw = ImageDraw.Draw(dummy)

    lo, hi = 6, 300
    best_sz = max(8, min(260, int(round(target_ink_h * 1.15))))
    best_err = 1e9

    while lo <= hi:
        mid = (lo + hi) // 2
        fnt = load_pil_font(font_name, mid, bold=bold, italic=italic)
        bb = draw.textbbox((0, 0), ref_line, font=fnt)
        rendered_h = max(1.0, float(bb[3] - bb[1]))
        err = abs(rendered_h - target_ink_h)
        if err < best_err:
            best_err = err
            best_sz = mid
        if rendered_h < target_ink_h:
            lo = mid + 1
        else:
            hi = mid - 1

    # Cross-check with ink width when we have a multi-character known line (prevents accent overshoot)
    if target_ink_w is not None and target_ink_w > 12.0 and len(ref_line) >= 4:
        fnt = load_pil_font(font_name, best_sz, bold=bold, italic=italic)
        bb = draw.textbbox((0, 0), ref_line, font=fnt)
        rw = max(1.0, float(bb[2] - bb[0]))
        ratio = target_ink_w / rw
        # Gently nudge if height estimate is significantly off from width match (e.g. noisy diacritic)
        if 0.72 <= ratio <= 1.35 and abs(ratio - 1.0) > 0.12:
            blended_sz = int(round(best_sz * (0.65 + 0.35 * ratio)))
            best_sz = max(6, min(300, blended_sz))

    return max(6, min(300, best_sz))


def analyze_box_typography_cv(
    img: Image.Image,
    box: Tuple[int, int, int, int],
    known_text: str = "",
    font_name: str = "Times New Roman (Serif)",
    bold: bool = False,
    italic: bool = False,
) -> Dict[str, Any]:
    """Measure TRUE typography metrics directly from image pixels inside `box`:
    - `bg_color_hex`: outlier-rejected perimeter paper/background color
    - `text_color_hex`: pure core ink color (eliminates anti-aliasing washout)
    - `ink_box`: tight bounding box of the actual text strokes inside `box`
    - `baseline_y`: exact detected baseline Y (single-line) & `line_baselines`
    - `font_size_px`: PIL font size calibrated against actual measured ink height
    - `alignment`: inferred alignment inside `box`
    - `est_noise`, `est_blur`: local scan texture characteristics for realism blending
    """
    rgb_img = img.convert("RGB")
    w, h = rgb_img.size
    x1, y1, x2, y2 = box
    x1, y1 = max(0, min(w - 1, int(x1))), max(0, min(h - 1, int(y1)))
    x2, y2 = max(x1 + 1, min(w, int(x2))), max(y1 + 1, min(h, int(y2)))
    bh = max(1, y2 - y1)
    bw = max(1, x2 - x1)

    bg_rgb = estimate_border_color(rgb_img, (x1, y1, x2, y2))
    bg_hex = rgb_to_hex(bg_rgb)

    patch = np.asarray(rgb_img.crop((x1, y1, x2, y2)))
    ink_mask, delta_e = _segment_ink_in_patch(patch, bg_rgb)

    # Estimate local paper noise std from background pixels
    bg_pixels_mask = ink_mask == 0
    if int(np.count_nonzero(bg_pixels_mask)) >= 20:
        bg_vals = patch[bg_pixels_mask].astype(np.float32)
        paper_noise = float(np.median(np.std(bg_vals, axis=0)))
    else:
        paper_noise = 0.0
    est_noise = round(min(10.0, max(0.0, paper_noise * 0.85)), 2)

    ys, xs = np.nonzero(ink_mask)
    if len(xs) < 6:
        return {
            "has_ink": False,
            "bg_color_hex": bg_hex,
            "text_color_hex": "#1A1A1A",
            "ink_box": (x1, y1, x2, y2),
            "baseline_y": None,
            "line_baselines": [],
            "line_count": 1,
            "font_size_px": max(10, min(220, int(round(bh * 0.62)))),
            "alignment": "left",
            "est_noise": est_noise,
            "est_blur": 0.0,
        }

    # --- 1. Pure Ink Core Color (top 25% strongest Delta-E ink pixels, rejecting anti-aliasing edges) ---
    ink_de = delta_e[ys, xs]
    ink_rgb_all = patch[ys, xs]
    core_thresh = float(np.percentile(ink_de, 75))
    core_pixels = ink_rgb_all[ink_de >= core_thresh]
    if len(core_pixels) < 4:
        core_pixels = ink_rgb_all
    med_ink = np.median(core_pixels, axis=0)
    text_rgb = (int(round(med_ink[0])), int(round(med_ink[1])), int(round(med_ink[2])))
    text_hex = rgb_to_hex(text_rgb)

    # --- 2. Tight Ink Bounding Box in full image coords ---
    ix1_rel, ix2_rel = int(xs.min()), int(xs.max()) + 1
    iy1_rel, iy2_rel = int(ys.min()), int(ys.max()) + 1
    ink_box = (x1 + ix1_rel, y1 + iy1_rel, x1 + ix2_rel, y1 + iy2_rel)

    # --- 3. Line Segmentation via Horizontal Ink Projection ---
    row_has_ink = (ink_mask > 0).any(axis=1)
    line_spans: List[Tuple[int, int]] = []
    in_run = False
    run_start = 0
    for r, active in enumerate(row_has_ink):
        if active and not in_run:
            in_run = True
            run_start = r
        elif not active and in_run:
            in_run = False
            line_spans.append((run_start, r))
    if in_run:
        line_spans.append((run_start, len(row_has_ink)))

    # Merge tiny vertical gaps caused by Vietnamese diacritics floating above letters!
    total_ink_h = max(1, iy2_rel - iy1_rel)
    merge_gap = max(3, int(round(min(total_ink_h * 0.22, 14))))
    merged_spans: List[Tuple[int, int]] = []
    for st_r, en_r in line_spans:
        if merged_spans and (st_r - merged_spans[-1][1]) <= merge_gap:
            prev_s, prev_e = merged_spans[-1]
            # Merge if previous fragment was thin (likely diacritic) OR gap is very small
            if (prev_e - prev_s) <= max(6, int(total_ink_h * 0.28)) or (st_r - prev_e) <= max(2, merge_gap // 2):
                merged_spans[-1] = (prev_s, en_r)
                continue
        merged_spans.append((st_r, en_r))

    # Filter out microscopic 1-2px dust specks
    valid_spans = [(s, e) for s, e in merged_spans if (e - s) >= 4]
    if not valid_spans:
        valid_spans = [(iy1_rel, iy2_rel)]

    # If known_text has a known line count and it's 1 line, collapse spans into one clean line
    known_lines = [ln.strip() for ln in (known_text or "").splitlines() if ln.strip()]
    if len(known_lines) == 1 and len(valid_spans) > 1:
        valid_spans = [(valid_spans[0][0], valid_spans[-1][1])]

    line_baselines: List[float] = []
    line_heights: List[float] = []
    for s_r, e_r in valid_spans:
        sub_mask = ink_mask[s_r:e_r, :]
        line_baselines.append(_estimate_line_baseline_from_mask(sub_mask, y1 + s_r))
        line_heights.append(float(e_r - s_r))

    # --- 4. Font Size Calibration ---
    primary_h = line_heights[0] if line_heights else float(total_ink_h)
    primary_w = float(ix2_rel - ix1_rel) if len(valid_spans) == 1 else None
    sample_line = known_lines[0] if known_lines else ""
    calibrated_size = fit_font_size_to_ink_height(
        font_name=font_name,
        target_ink_h=primary_h,
        sample_text=sample_line,
        bold=bold,
        italic=italic,
        target_ink_w=primary_w,
    )

    # --- 5. Alignment Heuristic inside selection box ---
    left_gap = ix1_rel
    right_gap = max(0, bw - ix2_rel)
    if left_gap > bw * 0.12 and right_gap > bw * 0.12 and abs(left_gap - right_gap) <= max(14, bw * 0.14):
        align = "center"
    elif right_gap < left_gap * 0.45 and left_gap > 16:
        align = "right"
    else:
        align = "left"

    # --- 6. Optical softness estimation (for optional scan realism) ---
    # Measure ratio of transition pixels vs core pixels on delta_e
    mid_band = int(np.count_nonzero((delta_e >= 12.0) & (delta_e < core_thresh * 0.85)))
    soft_ratio = mid_band / max(1, len(xs))
    est_blur = round(min(0.9, max(0.0, (soft_ratio - 0.55) * 0.65)), 2) if paper_noise >= 1.8 else 0.0

    return {
        "has_ink": True,
        "bg_color_hex": bg_hex,
        "text_color_hex": text_hex,
        "ink_box": ink_box,
        "baseline_y": line_baselines[0] if len(line_baselines) == 1 else None,
        "line_baselines": line_baselines,
        "line_count": len(valid_spans),
        "font_size_px": calibrated_size,
        "alignment": align,
        "est_noise": est_noise,
        "est_blur": est_blur,
    }


def local_inpaint(
    img: Image.Image,
    mask: Image.Image,
    method: str = "telea",
    radius: int = 5,
) -> Image.Image:
    """Fast local OpenCV inpainting (Telea or Navier-Stokes) cropped to mask ROI."""
    base_rgb = img.convert("RGB")
    mask_l = mask.convert("L")
    if mask_l.size != base_rgb.size:
        mask_l = mask_l.resize(base_rgb.size, Image.Resampling.NEAREST)

    bbox = mask_l.getbbox()
    if not bbox:
        return base_rgb.copy()

    w, h = base_rgb.size
    rad = max(1, int(radius))
    pad = max(36, rad * 6)
    cx1 = max(0, bbox[0] - pad)
    cy1 = max(0, bbox[1] - pad)
    cx2 = min(w, bbox[2] + pad)
    cy2 = min(h, bbox[3] + pad)

    crop_rgb = np.asarray(base_rgb.crop((cx1, cy1, cx2, cy2)))
    crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
    crop_mask = np.asarray(mask_l.crop((cx1, cy1, cx2, cy2)))
    mask_bin = (crop_mask > 127).astype(np.uint8) * 255
    flags = cv2.INPAINT_NS if method.lower() == "ns" else cv2.INPAINT_TELEA
    out_bgr = cv2.inpaint(crop_bgr, mask_bin, rad, flags)
    out_crop = Image.fromarray(cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB), mode="RGB")

    res = base_rgb.copy()
    res.paste(out_crop, (cx1, cy1))
    return res


def align_and_match_inpaint(
    original: Image.Image,
    inpainted: Image.Image,
    mask: Image.Image,
) -> Image.Image:
    """Compensate small translation shifts (1–12px) and subtle brightness/color drift
    returned by generative AI inpainting models (e.g. Gemini Image Edit) using unmasked border pixels.
    """
    orig_rgb = np.asarray(original.convert("RGB"))
    inp_pil = inpainted.convert("RGB")
    if inp_pil.size != original.size:
        inp_pil = inp_pil.resize(original.size, Image.Resampling.LANCZOS)
    inp_rgb = np.asarray(inp_pil)

    mask_l = mask.convert("L")
    if mask_l.size != original.size:
        mask_l = mask_l.resize(original.size, Image.Resampling.NEAREST)
    m_arr = np.asarray(mask_l) > 127

    h, w = orig_rgb.shape[:2]
    unmasked = ~m_arr
    if int(np.count_nonzero(unmasked)) < max(200, int(0.08 * h * w)):
        return inp_pil

    # 1. Sub-pixel translation alignment via phase correlation on unmasked grayscale
    try:
        g_orig = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g_inp = cv2.cvtColor(inp_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        # Zero-out masked region with mean value so edges inside mask don't dominate shift
        mean_o = float(np.mean(g_orig[unmasked]))
        mean_i = float(np.mean(g_inp[unmasked]))
        g_orig_w = np.where(unmasked, g_orig - mean_o, 0.0)
        g_inp_w = np.where(unmasked, g_inp - mean_i, 0.0)
        (dx, dy), response = cv2.phaseCorrelate(g_inp_w, g_orig_w)
        if response > 0.15 and 0.25 <= math.hypot(dx, dy) <= 14.0:
            mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            inp_rgb = cv2.warpAffine(
                inp_rgb,
                mat,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
    except Exception:
        pass

    # 2. Subtle border-ring luminance & color transfer so the seam is invisible
    try:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        dil = cv2.dilate(m_arr.astype(np.uint8) * 255, k, iterations=1) > 127
        ring = dil & unmasked
        if int(np.count_nonzero(ring)) >= 80:
            orig_ring = orig_rgb[ring].astype(np.float32)
            inp_ring = inp_rgb[ring].astype(np.float32)
            o_mean = orig_ring.mean(axis=0)
            i_mean = inp_ring.mean(axis=0)
            o_std = orig_ring.std(axis=0) + 1e-4
            i_std = inp_ring.std(axis=0) + 1e-4
            # Clamp gain conservatively so we never blow out contrast
            gain = np.clip(o_std / i_std, 0.85, 1.18)
            shift = np.clip(o_mean - i_mean * gain, -24.0, 24.0)
            matched = np.clip(inp_rgb.astype(np.float32) * gain[None, None, :] + shift[None, None, :], 0, 255)
            inp_rgb = matched.astype(np.uint8)
    except Exception:
        pass

    return Image.fromarray(inp_rgb, mode="RGB")


def blend_inpainted_region(
    original: Image.Image,
    inpainted: Image.Image,
    mask: Image.Image,
    feather_px: int = 5,
    align_seam: bool = False,
) -> Image.Image:
    """Composite only the masked region from `inpainted` onto `original` with soft feathered edges."""
    orig_rgb = original.convert("RGB")
    inp_rgb = inpainted.convert("RGB")
    if inp_rgb.size != orig_rgb.size:
        inp_rgb = inp_rgb.resize(orig_rgb.size, Image.Resampling.LANCZOS)

    mask_l = mask.convert("L")
    if mask_l.size != orig_rgb.size:
        mask_l = mask_l.resize(orig_rgb.size, Image.Resampling.NEAREST)

    if align_seam:
        inp_rgb = align_and_match_inpaint(orig_rgb, inp_rgb, mask_l)

    bbox = mask_l.getbbox()
    if not bbox:
        return orig_rgb.copy()

    w, h = orig_rgb.size
    pad = max(8, int(feather_px) * 4)
    cx1 = max(0, bbox[0] - pad)
    cy1 = max(0, bbox[1] - pad)
    cx2 = min(w, bbox[2] + pad)
    cy2 = min(h, bbox[3] + pad)
    roi = (cx1, cy1, cx2, cy2)

    m_roi = mask_l.crop(roi)
    if feather_px > 0:
        m_roi = m_roi.filter(ImageFilter.GaussianBlur(radius=feather_px))
    comp_roi = Image.composite(inp_rgb.crop(roi), orig_rgb.crop(roi), m_roi)

    out = orig_rgb.copy()
    out.paste(comp_roi, (cx1, cy1))
    return out


def _measure_multiline_with_spacing(
    text: str,
    font: Any,
    letter_spacing: float,
    line_spacing: float,
) -> Tuple[float, float, List[Tuple[str, float, float, float, float]]]:
    """Measure multiline text dimensions WITH exact bearing offsets `(line, lw, lh, left_bearing, top_bearing)`
    so rendered ink aligns pixel-accurately without top-bearing downward drift.
    """
    text = unicodedata.normalize("NFC", text)
    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    d = ImageDraw.Draw(dummy)
    lines = text.split("\n")
    # Record: (line_str, ink_w, ink_h, left_bearing, top_bearing)
    line_metrics: List[Tuple[str, float, float, float, float]] = []

    ref_bb = d.textbbox((0, 0), "ÁgỆy", font=font)
    base_lh = max(1.0, float(ref_bb[3] - ref_bb[1]))
    base_top_b = float(ref_bb[1])

    max_w = 1.0
    for line in lines:
        if not line:
            line_metrics.append(("", 0.0, base_lh, 0.0, base_top_b))
            continue
        if abs(letter_spacing) < 0.05:
            bb = d.textbbox((0, 0), line, font=font)
            lw = max(0.0, float(bb[2] - bb[0]))
            lh = max(1.0, float(bb[3] - bb[1]))
            lb = float(bb[0])
            tb = float(bb[1])
        else:
            lw = 0.0
            min_y, max_y = 1e9, -1e9
            first_lb = 0.0
            for idx_c, ch in enumerate(line):
                cbb = d.textbbox((0, 0), ch, font=font)
                if idx_c == 0:
                    first_lb = float(cbb[0])
                min_y = min(min_y, float(cbb[1]))
                max_y = max(max_y, float(cbb[3]))
                adv = float(d.textlength(ch, font=font))
                lw += adv + (letter_spacing if idx_c < len(line) - 1 else 0.0)
            lh = max(1.0, (max_y - min_y) if max_y > min_y else base_lh)
            lb = first_lb
            tb = min_y if min_y < 1e8 else base_top_b

        max_w = max(max_w, lw)
        line_metrics.append((line, lw, lh, lb, tb))

    total_h = sum(m[2] for m in line_metrics) + max(0, len(line_metrics) - 1) * max(0.0, line_spacing)
    return max_w, max(1.0, total_h), line_metrics


def _draw_line_chars(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    line: str,
    font: Any,
    fill_rgba: Tuple[int, int, int, int],
    letter_spacing: float,
    anchor: Optional[str] = None,
) -> None:
    if not line:
        return
    if abs(letter_spacing) < 0.05:
        if anchor:
            draw.text((x, y), line, font=font, fill=fill_rgba, anchor=anchor)
        else:
            draw.text((x, y), line, font=font, fill=fill_rgba)
    else:
        cx = x
        for ch in line:
            if anchor:
                draw.text((cx, y), ch, font=font, fill=fill_rgba, anchor=anchor)
            else:
                draw.text((cx, y), ch, font=font, fill=fill_rgba)
            cx += float(draw.textlength(ch, font=font)) + letter_spacing


def _safe_composite_layer(
    base_rgb: Image.Image,
    layer_rgba: Image.Image,
    paste_x: int,
    paste_y: int,
    blend_mode: str = "normal",
) -> Image.Image:
    """Safely composite `layer_rgba` onto `base_rgb` at `(paste_x, paste_y)` even when
    `paste_x` or `paste_y` is negative or extends beyond image bounds (prevents Pillow negative dest crash).
    Supports `normal` and `multiply` (realistic ink-on-paper) blend modes.
    """
    bw, bh = base_rgb.size
    lw, lh = layer_rgba.size

    bx1 = max(0, paste_x)
    by1 = max(0, paste_y)
    bx2 = min(bw, paste_x + lw)
    by2 = min(bh, paste_y + lh)
    if bx2 <= bx1 or by2 <= by1:
        return base_rgb.copy()

    ox1 = bx1 - paste_x
    oy1 = by1 - paste_y
    ox2 = ox1 + (bx2 - bx1)
    oy2 = oy1 + (by2 - by1)

    base_arr = np.asarray(base_rgb.convert("RGB")).astype(np.float32)
    lay_arr = np.asarray(layer_rgba.convert("RGBA")).astype(np.float32)

    dst_roi = base_arr[by1:by2, bx1:bx2, :]
    src_roi = lay_arr[oy1:oy2, ox1:ox2, :3]
    a = (lay_arr[oy1:oy2, ox1:ox2, 3:4]) / 255.0

    if blend_mode.lower() == "multiply":
        blended = (dst_roi * src_roi) / 255.0
        out_roi = dst_roi * (1.0 - a) + blended * a
    else:
        out_roi = dst_roi * (1.0 - a) + src_roi * a

    base_arr[by1:by2, bx1:bx2, :] = np.clip(out_roi, 0, 255)
    return Image.fromarray(base_arr.astype(np.uint8), mode="RGB")


def _apply_scan_realism_to_layer(
    txt_layer: Image.Image,
    blur_sigma: float = 0.0,
    grain_std: float = 0.0,
    seed: int = 42,
) -> Image.Image:
    """Apply subtle optical softness and paper grain matching onto rendered text RGBA layer."""
    out = txt_layer.convert("RGBA")
    if blur_sigma > 0.05:
        out = out.filter(ImageFilter.GaussianBlur(radius=min(2.0, float(blur_sigma))))
    if grain_std > 0.2:
        arr = np.asarray(out).astype(np.float32)
        alpha = arr[:, :, 3]
        if int(np.max(alpha)) > 0:
            rng = np.random.default_rng(seed)
            noise = rng.normal(0.0, min(18.0, float(grain_std)), size=(arr.shape[0], arr.shape[1], 1))
            mask = (alpha > 12)[:, :, None]
            arr[:, :, :3] = np.where(mask, np.clip(arr[:, :, :3] + noise, 0, 255), arr[:, :, :3])
            out = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    return out


def render_text_on_image(
    img: Image.Image,
    box: Tuple[int, int, int, int],
    text: str,
    font_name: str,
    font_size_px: int,
    text_color_hex: str = "#111111",
    bg_mode: str = "stroke_inpaint",
    bg_color_hex: Optional[str] = None,
    bold: bool = False,
    italic: bool = False,
    align: str = "left",
    opacity_pct: int = 100,
    rotation_deg: float = 0.0,
    offset_x: int = 0,
    offset_y: int = 0,
    line_spacing: int = 4,
    padding_px: int = 2,
    letter_spacing: float = 0.0,
    auto_fit: bool = False,
    highlight_bg: bool = False,
    highlight_color_hex: Optional[str] = None,
    highlight_pad_px: int = 3,
    # Precision alignment & scan realism parameters
    ink_box: Optional[Tuple[int, int, int, int]] = None,
    baseline_y: Optional[float] = None,
    ink_blend: str = "normal",
    realism_blur: float = 0.0,
    realism_grain: float = 0.0,
) -> Image.Image:
    """Clean old text region and draw formatted replacement text with 2x anti-aliased supersampling,
    exact baseline/bearing compensation, stroke-aware background preservation, safe negative-offset
    compositing, and optional scan realism matching.
    """
    base = img.convert("RGB").copy()
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    # 1. Clean background behind old text
    if bg_mode == "stroke_inpaint":
        mask = create_text_stroke_mask(base, box, dilate_px=2)
        cleaned = local_inpaint(base, mask, method="telea", radius=4)
        base = blend_inpainted_region(base, cleaned, mask, feather_px=1)
    elif bg_mode == "inpaint":
        mask = create_rect_mask(base.width, base.height, box, expand_px=1)
        cleaned = local_inpaint(base, mask, method="telea", radius=5)
        base = blend_inpainted_region(base, cleaned, mask, feather_px=2)
    elif bg_mode == "fill":
        fill_rgb = hex_to_rgb(bg_color_hex) if bg_color_hex else estimate_border_color(base, box)
        draw_bg = ImageDraw.Draw(base)
        draw_bg.rectangle([x1, y1, x2, y2], fill=fill_rgb)
    # elif bg_mode == "none": leave base untouched

    text = unicodedata.normalize("NFC", text or "")
    if not text:
        return base

    # Placement reference box: prefer exact snapped `ink_box` inside `box` when available!
    ref_box = ink_box if ink_box is not None else box
    rx1, ry1, rx2, ry2 = ref_box
    rbw = max(1, rx2 - rx1)
    rbh = max(1, ry2 - ry1)

    # 2. Optional Auto-fit to box width & height
    ss = 2
    eff_size = max(6, int(round(font_size_px)))
    if auto_fit:
        avail_w = max(8.0, float(bw - padding_px * 2))
        avail_h = max(8.0, float(bh - padding_px * 2))
        while eff_size > 7:
            test_font = load_pil_font(font_name, eff_size, bold=bold, italic=italic)
            mw, mh, _ = _measure_multiline_with_spacing(text, test_font, letter_spacing, line_spacing)
            if mw <= avail_w and mh <= avail_h:
                break
            eff_size -= 1

    font = load_pil_font(font_name, eff_size * ss, bold=bold, italic=italic)
    rgb = hex_to_rgb(text_color_hex, default=(17, 17, 17))
    alpha_val = max(0, min(255, int(round(opacity_pct * 2.55))))
    fill_rgba = (rgb[0], rgb[1], rgb[2], alpha_val)

    tw, th, line_metrics = _measure_multiline_with_spacing(
        text, font, letter_spacing * ss, line_spacing * ss
    )

    is_single_line = len(line_metrics) == 1
    use_exact_baseline = (
        is_single_line
        and baseline_y is not None
        and abs(rotation_deg) <= 0.05
    )

    pad = max(24, int(eff_size * ss * 0.7))
    hl_pad_ss = max(0, int(round(highlight_pad_px * ss)))

    if use_exact_baseline:
        # Render single line directly anchored at exact typographic baseline ("ls")!
        line_str, lw, lh, lb, tb = line_metrics[0]
        ascent, descent = font.getmetrics()
        # Height above baseline and below baseline with generous room for Vietnamese double-diacritics
        above_base = max(float(ascent) + eff_size * ss * 0.45, float(lh) + 12.0)
        below_base = max(float(descent) + eff_size * ss * 0.35, 16.0)
        canvas_w = int(math.ceil(lw)) + (pad + hl_pad_ss) * 2
        canvas_h = int(math.ceil(above_base + below_base)) + (pad + hl_pad_ss) * 2
        txt_canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        txt_draw = ImageDraw.Draw(txt_canvas)

        origin_x_ss = float(pad + hl_pad_ss)
        baseline_y_ss = float(pad + hl_pad_ss) + above_base

        # Measure actual ink bbox when drawn at anchor="ls" so highlight_bg wraps tightly
        ls_bb = txt_draw.textbbox((origin_x_ss, baseline_y_ss), line_str, font=font, anchor="ls")
        if highlight_bg:
            hl_rgb = (
                hex_to_rgb(highlight_color_hex)
                if highlight_color_hex
                else (hex_to_rgb(bg_color_hex) if bg_color_hex else estimate_border_color(base, box))
            )
            hl_rgba = (hl_rgb[0], hl_rgb[1], hl_rgb[2], alpha_val)
            txt_draw.rectangle(
                [
                    ls_bb[0] - hl_pad_ss,
                    ls_bb[1] - hl_pad_ss,
                    ls_bb[2] + hl_pad_ss,
                    ls_bb[3] + hl_pad_ss,
                ],
                fill=hl_rgba,
            )

        _draw_line_chars(
            txt_draw,
            x=origin_x_ss,
            y=baseline_y_ss,
            line=line_str,
            font=font,
            fill_rgba=fill_rgba,
            letter_spacing=letter_spacing * ss,
            anchor="ls",
        )

        final_w = max(1, int(round(txt_canvas.width / ss)))
        final_h = max(1, int(round(txt_canvas.height / ss)))
        txt_layer = txt_canvas.resize((final_w, final_h), Image.Resampling.LANCZOS)
        txt_layer = _apply_scan_realism_to_layer(txt_layer, realism_blur, realism_grain, seed=(x1 * 31 + y1))

        # Horizontal anchor using exact ink_box or box
        content_w = lw / ss
        ink_left_in_layer = (origin_x_ss + lb) / ss
        if align == "center":
            target_left = rx1 + (rbw - content_w) / 2.0 + offset_x
        elif align == "right":
            target_left = rx2 - content_w + offset_x
        else:
            target_left = (rx1 if ink_box is not None else x1 + padding_px) + offset_x

        paste_x = int(round(target_left - ink_left_in_layer))
        paste_y = int(round((float(baseline_y) + offset_y) - (baseline_y_ss / ss)))
        return _safe_composite_layer(base, txt_layer, paste_x, paste_y, blend_mode=ink_blend)

    # Multi-line OR rotated OR no baseline: draw with exact bearing compensation (zero top-bearing drift!)
    canvas_w = int(math.ceil(tw)) + (pad + hl_pad_ss) * 2
    canvas_h = int(math.ceil(th)) + (pad + hl_pad_ss) * 2
    txt_canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    txt_draw = ImageDraw.Draw(txt_canvas)

    if highlight_bg:
        hl_rgb = (
            hex_to_rgb(highlight_color_hex)
            if highlight_color_hex
            else (hex_to_rgb(bg_color_hex) if bg_color_hex else estimate_border_color(base, box))
        )
        hl_rgba = (hl_rgb[0], hl_rgb[1], hl_rgb[2], alpha_val)
        txt_draw.rectangle(
            [
                pad,
                pad,
                pad + int(math.ceil(tw)) + hl_pad_ss * 2,
                pad + int(math.ceil(th)) + hl_pad_ss * 2,
            ],
            fill=hl_rgba,
        )

    cur_y = float(pad + hl_pad_ss)
    orig_x_base = float(pad + hl_pad_ss)
    for line_str, lw, lh, lb, tb in line_metrics:
        if align == "center":
            lx = orig_x_base + (tw - lw) / 2.0 - lb
        elif align == "right":
            lx = orig_x_base + (tw - lw) - lb
        else:
            lx = orig_x_base - lb
        # Subtract top bearing `tb` so ink starts strictly at `cur_y` (eliminates downward drift!)
        _draw_line_chars(
            txt_draw,
            x=lx,
            y=cur_y - tb,
            line=line_str,
            font=font,
            fill_rgba=fill_rgba,
            letter_spacing=letter_spacing * ss,
            anchor=None,
        )
        cur_y += lh + max(0.0, float(line_spacing * ss))

    if abs(rotation_deg) > 0.05:
        txt_canvas = txt_canvas.rotate(
            -rotation_deg,
            resample=Image.Resampling.BICUBIC,
            expand=True,
        )

    final_w = max(1, int(round(txt_canvas.width / ss)))
    final_h = max(1, int(round(txt_canvas.height / ss)))
    txt_layer = txt_canvas.resize((final_w, final_h), Image.Resampling.LANCZOS)
    txt_layer = _apply_scan_realism_to_layer(txt_layer, realism_blur, realism_grain, seed=(x1 * 31 + y1))

    content_w = tw / ss
    if align == "center":
        anchor_cx = rx1 + rbw / 2.0 + offset_x
    elif align == "right":
        anchor_cx = (rx2 if ink_box is not None else x2 - padding_px) - content_w / 2.0 + offset_x
    else:
        anchor_cx = (rx1 if ink_box is not None else x1 + padding_px) + content_w / 2.0 + offset_x

    anchor_cy = ry1 + rbh / 2.0 + offset_y
    paste_x = int(round(anchor_cx - final_w / 2.0))
    paste_y = int(round(anchor_cy - final_h / 2.0))

    return _safe_composite_layer(base, txt_layer, paste_x, paste_y, blend_mode=ink_blend)


def batch_render_text_items(
    img: Image.Image,
    items: List[Dict[str, Any]],
) -> Image.Image:
    """Apply a list of text replacement specifications onto `img` in a single pass."""
    out = img.convert("RGB").copy()
    for it in items:
        if not it.get("enabled", True):
            continue
        out = render_text_on_image(
            img=out,
            box=it["box"],
            text=it.get("text", ""),
            font_name=it["font_name"],
            font_size_px=int(it.get("font_size_px", 24)),
            text_color_hex=it.get("text_color_hex", "#111111"),
            bg_mode=it.get("bg_mode", "stroke_inpaint"),
            bg_color_hex=it.get("bg_color_hex"),
            bold=bool(it.get("bold", False)),
            italic=bool(it.get("italic", False)),
            align=it.get("align", "left"),
            opacity_pct=int(it.get("opacity_pct", 100)),
            rotation_deg=float(it.get("rotation_deg", 0.0)),
            offset_x=int(it.get("offset_x", 0)),
            offset_y=int(it.get("offset_y", 0)),
            line_spacing=int(it.get("line_spacing", 4)),
            letter_spacing=float(it.get("letter_spacing", 0.0)),
            auto_fit=bool(it.get("auto_fit", False)),
            highlight_bg=bool(it.get("highlight_bg", False)),
            highlight_color_hex=it.get("highlight_color_hex"),
            highlight_pad_px=int(it.get("highlight_pad_px", 3)),
            ink_box=it.get("ink_box"),
            baseline_y=it.get("baseline_y"),
            ink_blend=it.get("ink_blend", "normal"),
            realism_blur=float(it.get("realism_blur", 0.0)),
            realism_grain=float(it.get("realism_grain", 0.0)),
        )
    return out


def render_shapes_on_image(
    img: Image.Image,
    shapes: List[Dict[str, Any]],
    mode: str = "fill_rect",
    color_hex: str = "#FFFFFF",
    auto_match_bg: bool = False,
    stroke_width: int = 3,
    opacity_pct: int = 100,
) -> Image.Image:
    """Render redaction boxes, outlined rectangles, straight lines, or arrows onto `img`."""
    base = img.convert("RGBA").copy()
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    alpha_val = max(0, min(255, int(round(opacity_pct * 2.55))))
    sw = max(1, int(stroke_width))

    for sh in shapes:
        if sh.get("type") == "rect":
            box = sh["box"]
            rgb = estimate_border_color(img, box) if (mode == "fill_rect" and auto_match_bg) else hex_to_rgb(color_hex)
            rgba = (rgb[0], rgb[1], rgb[2], alpha_val)
            if mode == "fill_rect":
                draw.rectangle([box[0], box[1], box[2], box[3]], fill=rgba)
            else:
                draw.rectangle([box[0], box[1], box[2], box[3]], outline=rgba, width=sw)
        elif sh.get("type") == "line":
            p1 = sh["p1"]
            p2 = sh["p2"]
            rgb = hex_to_rgb(color_hex)
            rgba = (rgb[0], rgb[1], rgb[2], alpha_val)
            draw.line([p1, p2], fill=rgba, width=sw)
            if mode == "arrow":
                dx = p2[0] - p1[0]
                dy = p2[1] - p1[1]
                length = math.hypot(dx, dy)
                if length > 2.0:
                    ux, uy = dx / length, dy / length
                    head_len = max(12.0, sw * 4.2)
                    head_w = max(7.0, sw * 2.4)
                    bx = p2[0] - ux * head_len
                    by = p2[1] - uy * head_len
                    left_pt = (bx - uy * head_w, by + ux * head_w)
                    right_pt = (bx + uy * head_w, by - ux * head_w)
                    draw.polygon([p2, left_pt, right_pt], fill=rgba)

    base.alpha_composite(overlay)
    return base.convert("RGB")


def make_split_comparison_image(
    before_img: Image.Image,
    after_img: Image.Image,
    split_pct: int = 50,
    max_width: int = 1200,
) -> Image.Image:
    """Create a Before/After split-screen comparison image with vertical divider bar."""
    b = before_img.convert("RGB")
    a = after_img.convert("RGB")
    if a.size != b.size:
        a = a.resize(b.size, Image.Resampling.LANCZOS)

    if b.width > max_width:
        scale = max_width / b.width
        new_sz = (max_width, max(1, int(round(b.height * scale))))
        b = b.resize(new_sz, Image.Resampling.LANCZOS)
        a = a.resize(new_sz, Image.Resampling.LANCZOS)

    w, h = b.size
    split_x = max(0, min(w, int(round(w * split_pct / 100.0))))

    out = a.copy()
    if split_x > 0:
        out.paste(b.crop((0, 0, split_x, h)), (0, 0))

    draw = ImageDraw.Draw(out)
    draw.rectangle([max(0, split_x - 2), 0, min(w, split_x + 2), h], fill=(124, 92, 255))
    draw.line([(split_x, 0), (split_x, h)], fill=(255, 255, 255), width=2)

    cy = h // 2
    r = 16
    draw.ellipse([split_x - r, cy - r, split_x + r, cy + r], fill=(124, 92, 255), outline=(255, 255, 255), width=2)

    lbl_font = load_pil_font("Noto Sans (Sans-serif)", 15, bold=True)
    if split_x > 110:
        draw.rectangle([12, 12, 138, 38], fill=(15, 23, 42))
        draw.text((20, 16), "TRƯỚC (GỐC)", font=lbl_font, fill=(248, 250, 252))
    if w - split_x > 125:
        draw.rectangle([w - 146, 12, w - 12, 38], fill=(88, 28, 135))
        draw.text((w - 138, 16), "SAU (ĐÃ SỬA)", font=lbl_font, fill=(248, 250, 252))

    return out


def remove_background_smart(
    img: Image.Image,
    mode: str = "auto_light",
    sensitivity: int = 35,
    feather: int = 1,
) -> Image.Image:
    """Remove background cleanly from stamps, signatures, logos, or photos.
    `auto_light` uses local illumination estimation so uneven lighting/shadows on paper disappear!
    """
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba).astype(np.float32)
    h, w = arr.shape[:2]

    if mode == "auto_light":
        rgb_u8 = arr[:, :, :3].astype(np.uint8)
        # Estimate smooth local paper illumination via morphological close + large Gaussian blur
        # so dark shadows on phone-photographed paper stamps/signatures don't leave grey halos
        k_sz = max(15, min(61, (min(h, w) // 10) | 1))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        local_bg = cv2.morphologyEx(rgb_u8, cv2.MORPH_CLOSE, kernel)
        local_bg = cv2.GaussianBlur(local_bg, (0, 0), sigmaX=max(8.0, k_sz * 0.45)).astype(np.float32)

        # Also check global bright paper reference from corners to guard against thick solid logos
        cs = max(2, min(16, h // 10, w // 10))
        corners = np.concatenate(
            [
                arr[:cs, :cs, :3].reshape(-1, 3),
                arr[:cs, -cs:, :3].reshape(-1, 3),
                arr[-cs:, :cs, :3].reshape(-1, 3),
                arr[-cs:, -cs:, :3].reshape(-1, 3),
            ],
            axis=0,
        )
        global_bg = np.percentile(corners, 75, axis=0)[None, None, :]
        # Blend local illumination map with global bright background (keeps solid fills intact while fixing shadows)
        bg_map = np.maximum(local_bg, global_bg * 0.85)

        diff = np.linalg.norm(arr[:, :, :3] - bg_map, axis=2)
        low_t = max(8.0, sensitivity * 0.85)
        high_t = max(low_t + 18.0, sensitivity * 2.0 + 14.0)
        alpha = np.clip((diff - low_t) / (high_t - low_t), 0.0, 1.0)
        orig_alpha = arr[:, :, 3] / 255.0
        alpha = alpha * orig_alpha

        # Color decontamination against local background to eliminate white/gray fringe
        safe_a = np.maximum(alpha, 0.25)[:, :, None]
        decontam = bg_map + (arr[:, :, :3] - bg_map) / safe_a
        out_rgb = np.where(alpha[:, :, None] > 0.02, np.clip(decontam, 0, 255), arr[:, :, :3])

        out = np.zeros((h, w, 4), dtype=np.uint8)
        out[:, :, :3] = out_rgb.astype(np.uint8)
        out[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        res = Image.fromarray(out, mode="RGBA")
        if feather > 0:
            r_a = res.split()[3].filter(ImageFilter.GaussianBlur(radius=feather * 0.5))
            res.putalpha(r_a)
        return res

    if mode == "auto_color":
        rgb_u8 = arr[:, :, :3].astype(np.uint8)
        lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        border = np.concatenate([lab[0, :, :], lab[-1, :, :], lab[:, 0, :], lab[:, -1, :]], axis=0)
        bg_lab = np.median(border, axis=0)
        dist = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)

        thresh = max(6.0, sensitivity * 0.85)
        bg_candidate = (dist < thresh).astype(np.uint8)
        flood = bg_candidate.copy()
        ff_mask = np.zeros((h + 2, w + 2), np.uint8)
        for seed in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
            if flood[seed[1], seed[0]] == 1:
                cv2.floodFill(flood, ff_mask, seed, 2)

        is_bg = (flood == 2).astype(np.float32)
        soft_bg = cv2.GaussianBlur(is_bg, (0, 0), sigmaX=max(0.6, feather + 0.5))
        alpha = np.clip((1.0 - soft_bg) * (arr[:, :, 3] / 255.0), 0.0, 1.0)

        out = np.zeros((h, w, 4), dtype=np.uint8)
        out[:, :, :3] = rgb_u8
        out[:, :, 3] = (alpha * 255.0).astype(np.uint8)
        return Image.fromarray(out, mode="RGBA")

    rgb_u8 = arr[:, :, :3].astype(np.uint8)
    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    gc_mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    margin_x = max(2, int(w * 0.04))
    margin_y = max(2, int(h * 0.04))
    rect = (margin_x, margin_y, max(4, w - 2 * margin_x), max(4, h - 2 * margin_y))
    try:
        cv2.grabCut(bgr, gc_mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except Exception:
        fg_mask = np.full((h, w), 255, dtype=np.uint8)

    if feather > 0:
        fg_mask = cv2.GaussianBlur(fg_mask, (0, 0), sigmaX=max(0.8, feather))
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, :3] = rgb_u8
    out[:, :, 3] = np.minimum(fg_mask, arr[:, :, 3].astype(np.uint8))
    return Image.fromarray(out, mode="RGBA")


def trim_transparent_borders(img: Image.Image, pad: int = 2) -> Image.Image:
    """Tightly crop transparent whitespace around an RGBA overlay for cleaner scaling."""
    rgba = img.convert("RGBA")
    alpha = rgba.split()[3]
    bbox = alpha.getbbox()
    if not bbox:
        return rgba
    x1 = max(0, bbox[0] - pad)
    y1 = max(0, bbox[1] - pad)
    x2 = min(rgba.width, bbox[2] + pad)
    y2 = min(rgba.height, bbox[3] + pad)
    return rgba.crop((x1, y1, x2, y2))


def composite_overlay(
    base_img: Image.Image,
    overlay_rgba: Image.Image,
    center_x: int,
    center_y: int,
    target_width: int,
    rotation_deg: float = 0.0,
    opacity_pct: int = 100,
    blend_mode: str = "normal",
    clean_box: Optional[Tuple[int, int, int, int]] = None,
) -> Image.Image:
    """Composite an RGBA overlay onto `base_img` with scale, rotation, opacity, and blend mode."""
    base = base_img.convert("RGB").copy()

    if clean_box is not None:
        mask = create_rect_mask(base.width, base.height, clean_box, expand_px=3)
        cleaned = local_inpaint(base, mask, method="telea", radius=5)
        base = blend_inpainted_region(base, cleaned, mask, feather_px=3)

    ov = overlay_rgba.convert("RGBA")
    target_w = max(8, int(round(target_width)))
    aspect = ov.height / max(1, ov.width)
    target_h = max(8, int(round(target_w * aspect)))
    ov = ov.resize((target_w, target_h), Image.Resampling.LANCZOS)

    if abs(rotation_deg) > 0.05:
        ov = ov.rotate(-rotation_deg, resample=Image.Resampling.BICUBIC, expand=True)

    opacity_factor = max(0.0, min(1.0, opacity_pct / 100.0))
    if opacity_factor < 0.999:
        ov_arr = np.asarray(ov).astype(np.float32)
        ov_arr[:, :, 3] = np.clip(ov_arr[:, :, 3] * opacity_factor, 0, 255)
        ov = Image.fromarray(ov_arr.astype(np.uint8), mode="RGBA")

    paste_x = int(round(center_x - ov.width / 2.0))
    paste_y = int(round(center_y - ov.height / 2.0))
    return _safe_composite_layer(base, ov, paste_x, paste_y, blend_mode=blend_mode)


def scan_text_regions_cv(
    img: Image.Image,
    roi_box: Optional[Tuple[int, int, int, int]] = None,
    default_font: str = "Times New Roman (Serif)",
    max_regions: int = 50,
) -> List[Dict[str, Any]]:
    """Fast zero-token Computer Vision text-region scanner for PNG/JPG or scanned PDFs.
    Detects selectable text lines/phrases inside `roi_box` (or full page) while filtering out
    table borders, and enriches each region with CV-measured ink color, bg color, baseline & size.
    """
    rgb = img.convert("RGB")
    full_w, full_h = rgb.size
    if roi_box is not None:
        rx1 = max(0, min(full_w - 4, int(roi_box[0])))
        ry1 = max(0, min(full_h - 4, int(roi_box[1])))
        rx2 = max(rx1 + 4, min(full_w, int(roi_box[2])))
        ry2 = max(ry1 + 4, min(full_h, int(roi_box[3])))
    else:
        rx1, ry1, rx2, ry2 = 0, 0, full_w, full_h

    crop = rgb.crop((rx1, ry1, rx2, ry2))
    cw, ch = crop.size
    arr = np.asarray(crop)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # Adaptive threshold picks up dark text on light paper robustly even with shadows
    blk = max(15, (min(cw, ch) // 24) | 1)
    blk = min(51, blk)
    bin_inv = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blk, 12
    )

    # Suppress long horizontal and vertical table borders so text inside cells stays separate!
    h_len = max(35, int(cw * 0.14))
    v_len = max(35, int(ch * 0.14))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    h_lines = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, v_kernel)
    lines_mask = cv2.dilate(cv2.bitwise_or(h_lines, v_lines), np.ones((3, 3), np.uint8), iterations=1)
    text_only = cv2.bitwise_and(bin_inv, cv2.bitwise_not(lines_mask))

    # Merge characters horizontally into phrase/line regions
    kx = max(10, min(36, int(round(cw * 0.018))))
    ky = max(2, min(7, int(round(ch * 0.004))))
    merge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
    merged = cv2.dilate(text_only, merge_kernel, iterations=1)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    raw_boxes: List[Tuple[int, int, int, int]] = []
    min_h = max(9, int(ch * 0.006))
    max_h = max(120, int(ch * 0.22))
    min_w = max(18, int(cw * 0.015))

    for idx in range(1, num_labels):
        x, y, w_b, h_b, area = stats[idx]
        if w_b < min_w or h_b < min_h or h_b > max_h:
            continue
        if w_b > cw * 0.96 and h_b > ch * 0.5:
            continue
        pad_x = 3
        pad_y = 3
        bx1 = max(0, rx1 + int(x) - pad_x)
        by1 = max(0, ry1 + int(y) - pad_y)
        bx2 = min(full_w, rx1 + int(x + w_b) + pad_x)
        by2 = min(full_h, ry1 + int(y + h_b) + pad_y)
        raw_boxes.append((bx1, by1, bx2, by2))

    # Sort in reading order (top-to-bottom, left-to-right)
    raw_boxes.sort(key=lambda b: (round(b[1] / 14), b[0]))
    raw_boxes = raw_boxes[:max_regions]

    results: List[Dict[str, Any]] = []
    for i, box in enumerate(raw_boxes):
        cv_meta = analyze_box_typography_cv(
            img=rgb,
            box=box,
            known_text="",
            font_name=default_font,
        )
        if not cv_meta.get("has_ink"):
            continue
        est_noise = float(cv_meta.get("est_noise", 0.0))
        results.append(
            {
                "id": i,
                "selected": False,
                "action": "replace",
                "box": box,
                "ink_box": cv_meta["ink_box"],
                "baseline_y": cv_meta["baseline_y"],
                "old_text": f"(Vùng #{i + 1})",
                "text": "",
                "font_name": default_font,
                "font_size_px": int(cv_meta["font_size_px"]),
                "bold": False,
                "italic": False,
                "text_color_hex": cv_meta["text_color_hex"],
                "bg_color_hex": cv_meta["bg_color_hex"],
                "align": cv_meta["alignment"],
                "bg_mode": "stroke_inpaint",
                "ink_blend": "multiply" if est_noise >= 1.5 else "normal",
                "realism_blur": float(cv_meta["est_blur"]),
                "realism_grain": est_noise,
                "source": "cv_scan",
            }
        )
    return results

