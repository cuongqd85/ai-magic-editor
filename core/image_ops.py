"""Image processing operations: Zoom/Focus-Crop coordinate mapping, Multi-box advanced text
rendering (auto-fit, letter spacing, highlight bg), Eyedropper, Redaction/Shapes/Arrows,
Before/After split comparison, local inpainting, smart background removal, and compositing."""

from __future__ import annotations

import math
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
    # Allow upscaling small focus crops cleanly while capping huge zooms safely for browser canvas
    zoom_factor = max(0.5, min(3.0, zoom_pct / 100.0))
    scale = base_scale * zoom_factor
    cw = max(160, int(round(img_w * scale)))
    ch = max(120, int(round(img_h * scale)))
    # Cap canvas pixel size at 3400px per axis so Fabric.js stays silky smooth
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
    # Handle inverted drags gracefully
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
    # Fabric circle with originX='left' has center at left + radius; with originX='center' it's already center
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
    """Convert st_canvas RGBA array into a full-resolution binary 'L' mask (255 = edit region).

    When `viewport_box = (vx1, vy1, vx2, vy2)` is supplied (Focus Crop mode), the drawn strokes
    are mapped cleanly into that exact rectangle on the full `(img_w, img_h)` mask.
    """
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
    """Estimate background RGB color by sampling pixels along the perimeter of `box`."""
    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    x1, y1, x2, y2 = box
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

    if not samples:
        patch = arr[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)].reshape(-1, 3)
        if patch.size == 0:
            return (255, 255, 255)
        med = np.median(patch, axis=0)
    else:
        border_pixels = np.concatenate(samples, axis=0)
        med = np.median(border_pixels, axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def local_inpaint(
    img: Image.Image,
    mask: Image.Image,
    method: str = "telea",
    radius: int = 5,
) -> Image.Image:
    """Fast local OpenCV inpainting (Telea or Navier-Stokes) cropped to mask ROI for 100x+ speedup on 3300x2550 pages."""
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


def blend_inpainted_region(
    original: Image.Image,
    inpainted: Image.Image,
    mask: Image.Image,
    feather_px: int = 5,
) -> Image.Image:
    """Composite only the masked region from `inpainted` onto `original` with soft feathered edges (ROI-accelerated)."""
    orig_rgb = original.convert("RGB")
    inp_rgb = inpainted.convert("RGB")
    if inp_rgb.size != orig_rgb.size:
        inp_rgb = inp_rgb.resize(orig_rgb.size, Image.Resampling.LANCZOS)

    mask_l = mask.convert("L")
    if mask_l.size != orig_rgb.size:
        mask_l = mask_l.resize(orig_rgb.size, Image.Resampling.NEAREST)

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
) -> Tuple[float, float, List[Tuple[str, float, float]]]:
    """Measure multiline text dimensions supporting custom letter spacing."""
    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    d = ImageDraw.Draw(dummy)
    lines = text.split("\n")
    line_metrics: List[Tuple[str, float, float]] = []

    # Nominal line height from reference glyphs with Vietnamese ascenders/descenders
    ref_bb = d.textbbox((0, 0), "ÁgỆy", font=font)
    base_lh = max(1.0, float(ref_bb[3] - ref_bb[1]))

    max_w = 1.0
    for line in lines:
        if not line:
            line_metrics.append(("", 0.0, base_lh))
            continue
        if abs(letter_spacing) < 0.05:
            bb = d.textbbox((0, 0), line, font=font)
            lw = max(0.0, float(bb[2] - bb[0]))
            lh = max(base_lh, float(bb[3] - bb[1]))
        else:
            lw = 0.0
            lh = base_lh
            for idx_c, ch in enumerate(line):
                adv = float(d.textlength(ch, font=font))
                lw += adv + (letter_spacing if idx_c < len(line) - 1 else 0.0)
        max_w = max(max_w, lw)
        line_metrics.append((line, lw, lh))

    total_h = sum(m[2] for m in line_metrics) + max(0, len(line_metrics) - 1) * max(0.0, line_spacing)
    return max_w, max(1.0, total_h), line_metrics


def _draw_multiline_with_spacing(
    draw: ImageDraw.ImageDraw,
    origin_x: float,
    origin_y: float,
    box_w: float,
    line_metrics: List[Tuple[str, float, float]],
    font: Any,
    fill_rgba: Tuple[int, int, int, int],
    align: str,
    letter_spacing: float,
    line_spacing: float,
) -> None:
    """Draw multiline text honoring alignment and custom letter spacing."""
    y = origin_y
    for line, lw, lh in line_metrics:
        if align == "center":
            x = origin_x + (box_w - lw) / 2.0
        elif align == "right":
            x = origin_x + (box_w - lw)
        else:
            x = origin_x

        if line:
            if abs(letter_spacing) < 0.05:
                draw.text((x, y), line, font=font, fill=fill_rgba)
            else:
                cx = x
                for ch in line:
                    draw.text((cx, y), ch, font=font, fill=fill_rgba)
                    cx += float(draw.textlength(ch, font=font)) + letter_spacing
        y += lh + max(0.0, line_spacing)


def render_text_on_image(
    img: Image.Image,
    box: Tuple[int, int, int, int],
    text: str,
    font_name: str,
    font_size_px: int,
    text_color_hex: str = "#111111",
    bg_mode: str = "inpaint",
    bg_color_hex: Optional[str] = None,
    bold: bool = False,
    italic: bool = False,
    align: str = "left",
    opacity_pct: int = 100,
    rotation_deg: float = 0.0,
    offset_x: int = 0,
    offset_y: int = 0,
    line_spacing: int = 4,
    padding_px: int = 3,
    letter_spacing: float = 0.0,
    auto_fit: bool = False,
    highlight_bg: bool = False,
    highlight_color_hex: Optional[str] = None,
    highlight_pad_px: int = 3,
) -> Image.Image:
    """Clean old text region and draw formatted replacement text with 2x anti-aliased supersampling.

    Pro features:
    - `auto_fit`: shrinks font size automatically so text stays strictly inside the drawn box.
    - `letter_spacing`: character-by-character tracking adjustment in pixels.
    - `highlight_bg`: paints a tight background strip behind only the text (preserves table gridlines!).
    """
    base = img.convert("RGB").copy()
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    # 1. Clean background behind old text
    if bg_mode == "inpaint":
        # Inset slightly when box is tight to avoid touching table borders
        mask = create_rect_mask(base.width, base.height, box, expand_px=2)
        cleaned = local_inpaint(base, mask, method="telea", radius=5)
        base = blend_inpainted_region(base, cleaned, mask, feather_px=2)
    elif bg_mode == "fill":
        fill_rgb = hex_to_rgb(bg_color_hex) if bg_color_hex else estimate_border_color(base, box)
        draw_bg = ImageDraw.Draw(base)
        draw_bg.rectangle([x1, y1, x2, y2], fill=fill_rgb)
    # elif bg_mode == "none": leave base untouched (ideal with highlight_bg on bordered tables!)

    if not text:
        return base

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
    pad = max(24, int(eff_size * ss * 0.6))
    hl_pad_ss = max(0, int(round(highlight_pad_px * ss)))

    canvas_w = int(math.ceil(tw)) + (pad + hl_pad_ss) * 2
    canvas_h = int(math.ceil(th)) + (pad + hl_pad_ss) * 2
    txt_canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    txt_draw = ImageDraw.Draw(txt_canvas)

    # Optional tight background highlight box behind text (preserves surrounding table gridlines)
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

    _draw_multiline_with_spacing(
        txt_draw,
        origin_x=float(pad + hl_pad_ss),
        origin_y=float(pad + hl_pad_ss),
        box_w=tw,
        line_metrics=line_metrics,
        font=font,
        fill_rgba=fill_rgba,
        align=align,
        letter_spacing=letter_spacing * ss,
        line_spacing=line_spacing * ss,
    )

    if abs(rotation_deg) > 0.05:
        txt_canvas = txt_canvas.rotate(
            -rotation_deg,
            resample=Image.Resampling.BICUBIC,
            expand=True,
        )

    final_w = max(1, int(round(txt_canvas.width / ss)))
    final_h = max(1, int(round(txt_canvas.height / ss)))
    txt_layer = txt_canvas.resize((final_w, final_h), Image.Resampling.LANCZOS)

    content_w = tw / ss
    if align == "center":
        anchor_cx = x1 + bw / 2.0 + offset_x
    elif align == "right":
        anchor_cx = x2 - padding_px - content_w / 2.0 + offset_x
    else:
        anchor_cx = x1 + padding_px + content_w / 2.0 + offset_x

    anchor_cy = y1 + bh / 2.0 + offset_y
    paste_x = int(round(anchor_cx - final_w / 2.0))
    paste_y = int(round(anchor_cy - final_h / 2.0))

    base_rgba = base.convert("RGBA")
    base_rgba.alpha_composite(txt_layer, dest=(paste_x, paste_y))
    return base_rgba.convert("RGB")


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
            bg_mode=it.get("bg_mode", "inpaint"),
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
    """Render redaction boxes, outlined rectangles, straight lines, or arrows onto `img`.

    Modes:
    - 'fill_rect': Solid filled rectangle (whiteout / background-matched cover / highlight).
    - 'outline_rect': Unfilled rectangle border (for boxing cells or diagrams).
    - 'line': Crisp straight line (great for restoring table borders).
    - 'arrow': Straight line with clean triangular arrowhead at p2.
    """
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
    # Crisp glowing divider line
    draw.rectangle([max(0, split_x - 2), 0, min(w, split_x + 2), h], fill=(124, 92, 255))
    draw.line([(split_x, 0), (split_x, h)], fill=(255, 255, 255), width=2)

    # Center circular handle
    cy = h // 2
    r = 16
    draw.ellipse([split_x - r, cy - r, split_x + r, cy + r], fill=(124, 92, 255), outline=(255, 255, 255), width=2)

    # Corner badges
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
    """Remove background cleanly from stamps, signatures, logos, or photos."""
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba).astype(np.float32)
    h, w = arr.shape[:2]

    if mode == "auto_light":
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
        bg_rgb = np.percentile(corners, 75, axis=0)
        diff = np.linalg.norm(arr[:, :, :3] - bg_rgb[None, None, :], axis=2)
        low_t = max(8.0, sensitivity * 0.9)
        high_t = max(low_t + 18.0, sensitivity * 2.1 + 15.0)
        alpha = np.clip((diff - low_t) / (high_t - low_t), 0.0, 1.0)
        orig_alpha = arr[:, :, 3] / 255.0
        alpha = alpha * orig_alpha

        safe_a = np.maximum(alpha, 0.25)[:, :, None]
        decontam = bg_rgb[None, None, :] + (arr[:, :, :3] - bg_rgb[None, None, :]) / safe_a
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
    ov_arr = np.asarray(ov).astype(np.float32)
    ov_alpha = (ov_arr[:, :, 3] / 255.0) * opacity_factor

    paste_x = int(round(center_x - ov.width / 2.0))
    paste_y = int(round(center_y - ov.height / 2.0))

    bx1 = max(0, paste_x)
    by1 = max(0, paste_y)
    bx2 = min(base.width, paste_x + ov.width)
    by2 = min(base.height, paste_y + ov.height)
    if bx2 <= bx1 or by2 <= by1:
        return base

    ox1 = bx1 - paste_x
    oy1 = by1 - paste_y
    ox2 = ox1 + (bx2 - bx1)
    oy2 = oy1 + (by2 - by1)

    base_arr = np.asarray(base).astype(np.float32)
    dst_roi = base_arr[by1:by2, bx1:bx2, :]
    src_roi = ov_arr[oy1:oy2, ox1:ox2, :3]
    a = ov_alpha[oy1:oy2, ox1:ox2, None]

    if blend_mode.lower() == "multiply":
        blended_rgb = (dst_roi * src_roi) / 255.0
        out_roi = dst_roi * (1.0 - a) + blended_rgb * a
    else:
        out_roi = dst_roi * (1.0 - a) + src_roi * a

    base_arr[by1:by2, bx1:bx2, :] = np.clip(out_roi, 0, 255)
    return Image.fromarray(base_arr.astype(np.uint8), mode="RGB")
