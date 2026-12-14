"""Image processing operations: Zoom/Focus-Crop coordinate mapping, CV exact typography
analysis (true ink color, bg color, tight ink box, baseline, font-size calibration),
stroke-aware background removal, baseline-accurate anti-aliased text rendering with scan
realism, Eyedropper, Redaction/Shapes/Arrows, Before/After comparison, AI inpaint seam
alignment, local illumination-corrected stamp cutout, and compositing.
"""

from __future__ import annotations

import math
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    bg_rgb: Optional[Tuple[int, int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int]]:
    """Segment text ink pixels from background inside an RGB patch using interior 2-cluster
    CIELAB K-means + border-dominance disambiguation.
    Accurately handles:
    - Dark or colored ink (blue/red/green) on white/cream paper
    - White or light text on colored/gradient banners (e.g. white text on gold/blue banner!)
    - Shadows and subtle background gradients
    Returns `(ink_mask_u8, delta_e_f32, detected_bg_rgb)`.
    """
    h, w = patch_rgb.shape[:2]
    fallback_bg = bg_rgb if bg_rgb is not None else (255, 255, 255)
    if h < 2 or w < 2:
        return np.zeros((h, w), dtype=np.uint8), np.zeros((h, w), dtype=np.float32), fallback_bg

    patch_lab = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    flat_lab = patch_lab.reshape(-1, 3)
    n_px = flat_lab.shape[0]

    # Subsample deterministically for fast K-means (< 1ms even on large boxes)
    if n_px > 4000:
        step = max(1, n_px // 4000)
        sample_lab = flat_lab[::step]
    else:
        sample_lab = flat_lab

    # Run 2-cluster K-means in CIELAB directly inside the box to separate true background vs ink
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 0.5)
    try:
        _, _, centers = cv2.kmeans(
            sample_lab,
            2,
            None,
            criteria,
            3,
            cv2.KMEANS_PP_CENTERS,
        )
    except Exception:
        centers = None

    if centers is not None and float(np.linalg.norm(centers[0] - centers[1])) >= 12.0:
        d0 = np.linalg.norm(patch_lab - centers[0][None, None, :], axis=2)
        d1 = np.linalg.norm(patch_lab - centers[1][None, None, :], axis=2)
        is_c1 = d1 < d0  # bool mask (h, w)

        # Background cluster ALWAYS occupies the majority of interior pixels (typically 65%-95%)
        # AND dominates an inset border ring (inset by 3px so outer table gridlines never fool it!)
        inset = 3 if min(h, w) >= 18 else 0
        pad_b = min(3, max(1, (min(h, w) - 2 * inset) // 6))
        border_mask = np.zeros((h, w), dtype=bool)
        y_a, y_b = inset, max(inset + 1, h - inset)
        x_a, x_b = inset, max(inset + 1, w - inset)
        border_mask[y_a : min(y_b, y_a + pad_b), x_a:x_b] = True
        border_mask[max(y_a, y_b - pad_b) : y_b, x_a:x_b] = True
        border_mask[y_a:y_b, x_a : min(x_b, x_a + pad_b)] = True
        border_mask[y_a:y_b, max(x_a, x_b - pad_b) : x_b] = True

        b_share_1 = float(is_c1[border_mask].mean()) if border_mask.any() else float(is_c1.mean())
        a_share_1 = float(is_c1.mean())
        score_1 = 0.65 * a_share_1 + 0.35 * b_share_1
        score_0 = 1.0 - score_1

        if score_1 >= score_0:
            bg_center_lab = centers[1]
            bg_bool = is_c1
        else:
            bg_center_lab = centers[0]
            bg_bool = ~is_c1

        # Compute true background RGB from background cluster pixels inside the box
        bg_px_rgb = patch_rgb[bg_bool]
        if len(bg_px_rgb) >= 4:
            med_bg = np.median(bg_px_rgb, axis=0)
            det_bg_rgb = (int(round(med_bg[0])), int(round(med_bg[1])), int(round(med_bg[2])))
        else:
            det_bg_rgb = fallback_bg

        delta_e = np.linalg.norm(patch_lab - bg_center_lab[None, None, :], axis=2)
        cluster_sep = float(np.linalg.norm(centers[0] - centers[1]))
        # Adaptive threshold between background center and ink center (resists gradient banners!)
        de_thresh = max(13.0, min(cluster_sep * 0.48, 34.0))
        ink_mask = ((delta_e >= de_thresh) & (~bg_bool)).astype(np.uint8) * 255
        ink_mask = _strip_border_gridlines(ink_mask)
        return ink_mask, delta_e, det_bg_rgb

    # Fallback when box is nearly uniform or K-means separation is tiny
    bg_pixel = np.array([[[fallback_bg[0], fallback_bg[1], fallback_bg[2]]]], dtype=np.uint8)
    bg_lab = cv2.cvtColor(bg_pixel, cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    delta_e = np.linalg.norm(patch_lab - bg_lab[None, None, :], axis=2)
    max_de = float(np.max(delta_e))
    if max_de < 12.0:
        return np.zeros((h, w), dtype=np.uint8), delta_e, fallback_bg

    scale = 255.0 / max(max_de, 1.0)
    de_u8 = np.clip(delta_e * scale, 0, 255).astype(np.uint8)
    otsu_val, _ = cv2.threshold(de_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    de_thresh = max(14.0, float(otsu_val) / scale)
    ink_mask = ((delta_e >= de_thresh).astype(np.uint8)) * 255
    ink_mask = _strip_border_gridlines(ink_mask)
    return ink_mask, delta_e, fallback_bg


def _filter_edge_cut_components(
    ink_mask_u8: np.ndarray,
    patch_rgb: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Filter out cut/truncated neighboring label characters touching the left/right edges
    (e.g. trailing ':' or clipped letters from 'Ngày sinh:', 'Trường:', 'HỌC LỰC:')
    and stray top/bottom edge slivers from adjacent lines, while preserving all target text.
    """
    h, w = ink_mask_u8.shape[:2]
    total_px = int(np.count_nonzero(ink_mask_u8))
    if h < 8 or w < 14 or total_px < 16:
        return ink_mask_u8

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink_mask_u8, connectivity=8)
    if num_labels <= 2:
        return ink_mask_u8

    interior_ids: List[int] = []
    for cid in range(1, num_labels):
        cx, cy, cw, ch, area = [int(v) for v in stats[cid]]
        if area < 3:
            continue
        touches_lr = (cx <= 1) or (cx + cw >= w - 1)
        touches_tb = (cy == 0) or (cy + ch >= h)
        if not touches_lr and not touches_tb:
            interior_ids.append(cid)

    # Relaxed interior pool (not touching left/right edges) if vertical padding is tight
    if not interior_ids:
        for cid in range(1, num_labels):
            cx, cy, cw, ch, area = [int(v) for v in stats[cid]]
            if area < 3:
                continue
            if (cx > 1) and (cx + cw < w - 1):
                interior_ids.append(cid)

    if not interior_ids:
        return ink_mask_u8

    int_ws = [int(stats[cid, cv2.CC_STAT_WIDTH]) for cid in interior_ids]
    int_hs = [int(stats[cid, cv2.CC_STAT_HEIGHT]) for cid in interior_ids]
    int_areas = [int(stats[cid, cv2.CC_STAT_AREA]) for cid in interior_ids]
    med_w = float(np.median(int_ws))
    med_h = float(np.median(int_hs))
    med_area = float(np.median(int_areas))

    # Interior ink bounding x-span and dominant interior CIELAB color (from middle 70% horizontally)
    int_mask = np.isin(labels, interior_ids)
    int_ys, int_xs = np.nonzero(int_mask)
    if len(int_xs) < 6:
        return ink_mask_u8
    int_x_min, int_x_max = int(int_xs.min()), int(int_xs.max())
    int_y_min, int_y_max = int(int_ys.min()), int(int_ys.max())

    core_lab: Optional[np.ndarray] = None
    patch_lab: Optional[np.ndarray] = None
    if patch_rgb is not None and patch_rgb.shape[:2] == (h, w):
        patch_lab = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        mid_lo = int(round(w * 0.16))
        mid_hi = int(round(w * 0.84))
        core_sel = int_mask.copy()
        if mid_hi - mid_lo >= 12:
            mid_sel = np.zeros_like(int_mask)
            mid_sel[:, mid_lo:mid_hi] = int_mask[:, mid_lo:mid_hi]
            if int(np.count_nonzero(mid_sel)) >= 12:
                core_sel = mid_sel
        core_lab = np.median(patch_lab[core_sel], axis=0)

    drop_ids: List[int] = []
    edge_zone_w = max(6, int(round(w * 0.16)))

    for cid in range(1, num_labels):
        cx, cy, cw, ch, area = [int(v) for v in stats[cid]]
        touches_left = cx <= 1
        touches_right = (cx + cw) >= (w - 1)
        near_left = (cx + cw) <= edge_zone_w
        near_right = cx >= (w - edge_zone_w)
        touches_top = cy == 0
        touches_bot = (cy + ch) >= h

        # 1. Left/Right edge-touching cut fragments (e.g. clipped letter or colon from adjacent label)
        if touches_left or touches_right:
            # Horizontal gap to nearest interior component
            if touches_left:
                gap = max(0, int_x_min - (cx + cw))
            else:
                gap = max(0, cx - int_x_max)

            is_cut_narrow = cw <= max(4, int(round(med_w * 0.62)))
            is_cut_small = area <= max(12, int(round(med_area * 0.55)))
            has_word_gap = gap >= max(3, int(round(med_h * 0.20)))
            touches_exact_border = (cx == 0) or (cx + cw >= w)

            color_mismatch = False
            if core_lab is not None and patch_lab is not None and area >= 4:
                c_lab = np.median(patch_lab[labels == cid], axis=0)
                if float(np.linalg.norm(c_lab - core_lab)) >= 25.0:
                    color_mismatch = True

            if color_mismatch or (touches_exact_border and (is_cut_narrow or is_cut_small or has_word_gap)) or (is_cut_narrow and has_word_gap):
                drop_ids.append(cid)
                continue

        # 2. Near-edge colon/label fragment with sharply different ink color (e.g. black ':' beside blue/green/red value)
        if (near_left or near_right) and core_lab is not None and patch_lab is not None and area >= 3:
            c_lab = np.median(patch_lab[labels == cid], axis=0)
            de_color = float(np.linalg.norm(c_lab - core_lab))
            if de_color >= 28.0:
                drop_ids.append(cid)
                continue

        # 3. Tiny clipped vertical slivers from neighboring lines touching top/bottom box border
        if (touches_top or touches_bot) and not (touches_top and touches_bot):
            if ch <= max(4, int(round(med_h * 0.38))):
                v_gap = (int_y_min - (cy + ch)) if touches_top else (cy - int_y_max)
                if v_gap >= 2:
                    drop_ids.append(cid)
                    continue

    if not drop_ids:
        return ink_mask_u8

    cleaned = ink_mask_u8.copy()
    cleaned[np.isin(labels, drop_ids)] = 0
    rem_px = int(np.count_nonzero(cleaned))
    # Safety guard: never wipe out the target text itself
    if rem_px < max(10, int(round(total_px * 0.32))):
        return ink_mask_u8
    return cleaned


def create_text_stroke_mask(
    img: Image.Image,
    box: Tuple[int, int, int, int],
    dilate_px: int = 3,
) -> Image.Image:
    """Build a stroke-aware binary 'L' mask covering ONLY the target text ink strokes inside `box`
    (protects table borders AND filters cut edge characters from neighboring labels!).
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    x1, y1, x2, y2 = box
    x1, y1 = max(0, min(w - 1, int(x1))), max(0, min(h - 1, int(y1)))
    x2, y2 = max(x1 + 1, min(w, int(x2))), max(y1 + 1, min(h, int(y2)))

    bg_rgb = estimate_border_color(rgb, (x1, y1, x2, y2))
    patch = np.asarray(rgb.crop((x1, y1, x2, y2)))
    ink_mask, _, _ = _segment_ink_in_patch(patch, bg_rgb)
    ink_mask = _filter_edge_cut_components(ink_mask, patch_rgb=patch)

    full_mask = np.zeros((h, w), dtype=np.uint8)
    ink_pixels = int(np.count_nonzero(ink_mask))
    patch_area = max(1, (x2 - x1) * (y2 - y1))

    if ink_pixels < 6 or (ink_pixels / patch_area) > 0.85:
        full_mask[y1:y2, x1:x2] = 255
        return Image.fromarray(full_mask, mode="L")

    if dilate_px > 0:
        k = dilate_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        ink_mask = cv2.dilate(ink_mask, kernel, iterations=1)

    full_mask[y1:y2, x1:x2] = ink_mask
    return Image.fromarray(full_mask, mode="L")


def clean_text_background_smart(
    img: Image.Image,
    box: Tuple[int, int, int, int],
    dilate_px: int = 3,
) -> Image.Image:
    """Smart stroke-aware background cleaner for v3.0:
    - Filters out cut edge characters from adjacent labels before erasing.
    - When the background inside `box` has low per-column linear residual variance
      (solid paper, subtle shadow gradient, OR colored/gold gradient banners!), reconstructs
      the erased strokes via vertical per-column linear interpolation from clean top/bottom
      background strips + gentle smoothing — completely eliminating Telea smearing!
    - Falls back automatically to OpenCV Telea inpainting on busy/textured photo backgrounds.
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    x1, y1, x2, y2 = box
    x1, y1 = max(0, min(w - 1, int(x1))), max(0, min(h - 1, int(y1)))
    x2, y2 = max(x1 + 1, min(w, int(x2))), max(y1 + 1, min(h, int(y2)))
    bw, bh = x2 - x1, y2 - y1

    border_bg = estimate_border_color(rgb, (x1, y1, x2, y2))
    box_patch = np.asarray(rgb.crop((x1, y1, x2, y2)))
    ink_mask, _, det_bg_rgb = _segment_ink_in_patch(box_patch, border_bg)
    ink_mask = _filter_edge_cut_components(ink_mask, patch_rgb=box_patch)

    ink_px = int(np.count_nonzero(ink_mask))
    patch_area = max(1, bw * bh)
    if ink_px < 4:
        return rgb.copy()
    if (ink_px / patch_area) > 0.85:
        full_mask = create_rect_mask(w, h, (x1, y1, x2, y2), expand_px=1)
        cleaned = local_inpaint(rgb, full_mask, method="telea", radius=5)
        return blend_inpainted_region(rgb, cleaned, full_mask, feather_px=1)

    if dilate_px > 0:
        k = dilate_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        dil_box_mask = cv2.dilate(ink_mask, kernel, iterations=1)
    else:
        dil_box_mask = ink_mask.copy()

    # Build vertically padded ROI so strokes near top/bottom of `box` still find clean gradient strips
    pad_y = max(6, min(18, int(round(bh * 0.35))))
    pad_x = 4
    px1 = max(0, x1 - pad_x)
    py1 = max(0, y1 - pad_y)
    px2 = min(w, x2 + pad_x)
    py2 = min(h, y2 + pad_y)
    roi_w, roi_h = px2 - px1, py2 - py1

    ox = x1 - px1
    oy = y1 - py1
    roi_rgb = np.asarray(rgb.crop((px1, py1, px2, py2))).astype(np.float32)
    roi_lab = cv2.cvtColor(roi_rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)

    stroke_roi = np.zeros((roi_h, roi_w), dtype=np.uint8)
    stroke_roi[oy : oy + bh, ox : ox + bw] = dil_box_mask

    # Valid clean background inside `box` (strictly unmasked pixels inside box)
    in_box_bg = np.zeros((roi_h, roi_w), dtype=bool)
    in_box_bg[oy : oy + bh, ox : ox + bw] = (dil_box_mask == 0)

    # Also allow outer vertical strip pixels ONLY if their CIELAB color matches the nearest interior bg
    # (prevents bleeding across a banner border or sampling ink from an adjacent text line!)
    valid_bg = in_box_bg.copy()
    if int(np.count_nonzero(in_box_bg)) >= 12:
        top_slice = in_box_bg[oy : oy + max(2, bh // 3), ox : ox + bw]
        bot_slice = in_box_bg[oy + max(0, bh - max(2, bh // 3)) : oy + bh, ox : ox + bw]
        all_bg_lab = roi_lab[in_box_bg]
        top_ref_lab = (
            np.median(roi_lab[oy : oy + max(2, bh // 3), ox : ox + bw][top_slice], axis=0)
            if int(np.count_nonzero(top_slice)) >= 4
            else np.median(all_bg_lab, axis=0)
        )
        bot_ref_lab = (
            np.median(roi_lab[oy + max(0, bh - max(2, bh // 3)) : oy + bh, ox : ox + bw][bot_slice], axis=0)
            if int(np.count_nonzero(bot_slice)) >= 4
            else np.median(all_bg_lab, axis=0)
        )
        if oy > 0:
            d_top = np.linalg.norm(roi_lab[:oy, :] - top_ref_lab[None, None, :], axis=2)
            valid_bg[:oy, :] = d_top <= 20.0
        if oy + bh < roi_h:
            d_bot = np.linalg.norm(roi_lab[oy + bh :, :] - bot_ref_lab[None, None, :], axis=2)
            valid_bg[oy + bh :, :] = d_bot <= 20.0
        if ox > 0:
            d_l = np.linalg.norm(roi_lab[oy : oy + bh, :ox] - np.median(all_bg_lab, axis=0)[None, None, :], axis=2)
            valid_bg[oy : oy + bh, :ox] = d_l <= 20.0
        if ox + bw < roi_w:
            d_r = np.linalg.norm(roi_lab[oy : oy + bh, ox + bw :] - np.median(all_bg_lab, axis=0)[None, None, :], axis=2)
            valid_bg[oy : oy + bh, ox + bw :] = d_r <= 20.0

    # Measure column-wise linear-fit residual RMSE of clean background pixels
    col_rmses: List[float] = []
    col_indices = np.linspace(ox, ox + bw - 1, num=min(32, bw), dtype=int)
    for c in col_indices:
        bg_rows = np.nonzero(valid_bg[:, c])[0]
        if len(bg_rows) < 6:
            continue
        ys_f = bg_rows.astype(np.float32)
        vals = roi_rgb[bg_rows, c, :]  # (N, 3)
        y_mean = float(ys_f.mean())
        y_var = float(np.mean((ys_f - y_mean) ** 2))
        if y_var < 1e-4:
            pred = np.broadcast_to(vals.mean(axis=0, keepdims=True), vals.shape)
        else:
            slope = np.mean((ys_f - y_mean)[:, None] * (vals - vals.mean(axis=0, keepdims=True)), axis=0) / y_var
            intercept = vals.mean(axis=0) - slope * y_mean
            pred = ys_f[:, None] * slope[None, :] + intercept[None, :]
        rmse = float(np.sqrt(np.mean((vals - pred) ** 2)))
        col_rmses.append(rmse)

    med_col_rmse = float(np.median(col_rmses)) if col_rmses else 99.0

    if med_col_rmse <= 14.0 and col_rmses:
        # Smooth column-wise vertical linear interpolation (ideal for solid paper & gradient banners!)
        filled = roi_rgb.copy()
        masked_cols = np.nonzero((stroke_roi > 0).any(axis=0))[0]
        fallback_rgb = np.array(det_bg_rgb, dtype=np.float32)

        def _sample_strip(col_idx: int, rows_arr: np.ndarray) -> Tuple[np.ndarray, float]:
            """Sample median RGB from a 3-column horizontal neighborhood around `col_idx` at `rows_arr`."""
            c0 = max(0, col_idx - 1)
            c1 = min(roi_w, col_idx + 2)
            sub_v = valid_bg[rows_arr, c0:c1]
            sub_rgb = roi_rgb[rows_arr, c0:c1, :]
            pts = sub_rgb[sub_v]
            if len(pts) >= 2:
                return np.median(pts, axis=0), float(np.mean(rows_arr))
            return np.median(roi_rgb[rows_arr, col_idx, :], axis=0), float(np.mean(rows_arr))

        for c in masked_cols:
            col_m = stroke_roi[:, c] > 0
            bg_rows_all = np.nonzero(valid_bg[:, c])[0]

            # Fit optional per-column linear fallback if a stroke touches top or bottom edge
            col_slope = np.zeros(3, dtype=np.float32)
            col_intercept = fallback_rgb.copy()
            has_col_fit = False
            if len(bg_rows_all) >= 4:
                ys_f = bg_rows_all.astype(np.float32)
                vals = roi_rgb[bg_rows_all, c, :]
                ym = float(ys_f.mean())
                yv = float(np.mean((ys_f - ym) ** 2))
                if yv >= 1.0:
                    col_slope = np.mean((ys_f - ym)[:, None] * (vals - vals.mean(axis=0, keepdims=True)), axis=0) / yv
                    col_intercept = vals.mean(axis=0) - col_slope * ym
                    has_col_fit = True
                else:
                    col_intercept = np.median(vals, axis=0)
                    has_col_fit = True

            # Find contiguous masked vertical runs in this column
            r = 0
            while r < roi_h:
                if not col_m[r]:
                    r += 1
                    continue
                r0 = r
                while r < roi_h and col_m[r]:
                    r += 1
                r1 = r - 1

                above = bg_rows_all[(bg_rows_all < r0) & (bg_rows_all >= r0 - 14)]
                if len(above) == 0:
                    above = bg_rows_all[bg_rows_all < r0]
                below = bg_rows_all[(bg_rows_all > r1) & (bg_rows_all <= r1 + 14)]
                if len(below) == 0:
                    below = bg_rows_all[bg_rows_all > r1]

                if len(above) > 0 and len(below) > 0:
                    top_rows = above[-min(5, len(above)) :]
                    bot_rows = below[: min(5, len(below))]
                    top_rgb, top_y = _sample_strip(c, top_rows)
                    bot_rgb, bot_y = _sample_strip(c, bot_rows)
                    span = max(1.0, bot_y - top_y)
                    rr = np.arange(r0, r1 + 1, dtype=np.float32)
                    t = np.clip((rr - top_y) / span, 0.0, 1.0)[:, None]
                    filled[r0 : r1 + 1, c, :] = (1.0 - t) * top_rgb[None, :] + t * bot_rgb[None, :]
                elif has_col_fit:
                    rr = np.arange(r0, r1 + 1, dtype=np.float32)[:, None]
                    filled[r0 : r1 + 1, c, :] = np.clip(rr * col_slope[None, :] + col_intercept[None, :], 0.0, 255.0)
                elif len(above) > 0:
                    top_rgb, _ = _sample_strip(c, above[-min(5, len(above)) :])
                    filled[r0 : r1 + 1, c, :] = top_rgb[None, :]
                elif len(below) > 0:
                    bot_rgb, _ = _sample_strip(c, below[: min(5, len(below))])
                    filled[r0 : r1 + 1, c, :] = bot_rgb[None, :]
                else:
                    # Fallback to nearest neighbor column with valid bg
                    filled[r0 : r1 + 1, c, :] = fallback_rgb[None, :]

        # Mild smoothing over the interpolated stroke pixels + 1px feathered composite
        smoothed = cv2.GaussianBlur(filled, (3, 3), sigmaX=0.9, sigmaY=0.6)
        soft_mask = cv2.GaussianBlur(stroke_roi.astype(np.float32) / 255.0, (3, 3), sigmaX=0.75)
        # Keep strict 1.0 inside core stroke so zero ghost ink remains
        alpha = np.maximum(soft_mask, (stroke_roi > 0).astype(np.float32) * 0.96)[:, :, None]
        # Inside core stroke use gently smoothed fill; at 1px border feather smoothly into original bg
        comp_roi = roi_rgb * (1.0 - alpha) + smoothed * alpha
        comp_u8 = np.clip(np.round(comp_roi), 0, 255).astype(np.uint8)

        out = rgb.copy()
        out.paste(Image.fromarray(comp_u8, mode="RGB"), (px1, py1))
        return out

    # Textured / complex photographic background fallback: OpenCV Telea on filtered stroke mask
    full_mask_arr = np.zeros((h, w), dtype=np.uint8)
    full_mask_arr[y1:y2, x1:x2] = dil_box_mask
    full_mask = Image.fromarray(full_mask_arr, mode="L")
    cleaned = local_inpaint(rgb, full_mask, method="telea", radius=5)
    return blend_inpainted_region(rgb, cleaned, full_mask, feather_px=1)


def detect_global_document_angle(
    img: Image.Image,
    max_deg: float = 20.0,
    min_deg: float = 1.5,
) -> float:
    """Detect global clockwise tilt/skew angle `theta` (degrees) of a card/document/photo.
    - Works robustly on dark text on light paper, white text on colored/gradient banners,
      and tilted card borders simultaneously.
    - Returns `0.0` when straight or `|theta| < min_deg` (default 1.5°).
    - Positive angle = tilted clockwise (downward left -> right); rotate CCW by `+theta` to deskew!
    """
    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    if min(h, w) < 64:
        return 0.0

    max_side = 720
    scale = min(max_side / max(1, w), max_side / max(1, h), 1.0)
    if scale < 1.0:
        sw = max(64, int(round(w * scale)))
        sh = max(64, int(round(h * scale)))
        small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small = rgb

    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    # Extract BOTH dark text on light paper (black-hat) and white text on colored banners (top-hat)
    k_sz = max(9, min(17, (min(gray.shape[:2]) // 32) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    strokes = np.maximum(bh, th)

    p92 = float(np.percentile(strokes, 92))
    thr = max(16.0, min(72.0, p92 * 0.42))
    stroke_mask = (strokes >= thr).astype(np.uint8) * 255

    # Combine with clean Canny edges to also capture card/banner borders
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 45, 130)
    feat = cv2.bitwise_or(stroke_mask, edges)

    if int(np.count_nonzero(feat)) < 120:
        return 0.0

    def _proj_energies(deg_cw: float) -> Tuple[float, float]:
        rot = _rotate_mask_ccw(feat, deg_cw) if abs(deg_cw) > 0.02 else feat
        proj = (rot > 0).sum(axis=1).astype(np.float32)
        e_sq = float(np.sum(proj * proj))
        d = np.diff(proj)
        e_grad = float(np.sum(d * d))
        return e_sq, e_grad

    e0_sq, e0_grad = _proj_energies(0.0)
    if e0_sq <= 1.0 or e0_grad <= 1.0:
        return 0.0

    def _score(deg_cw: float) -> float:
        e_sq, e_grad = _proj_energies(deg_cw)
        return 0.45 * (e_sq / e0_sq) + 0.55 * (e_grad / e0_grad)

    best_ang = 0.0
    best_sc = 1.0

    # Coarse sweep (-max_deg .. +max_deg step 1.0°)
    ang = -float(max_deg)
    while ang <= max_deg + 1e-6:
        if abs(ang) > 0.05:
            sc = _score(ang)
            if sc > best_sc:
                best_sc = sc
                best_ang = ang
        ang += 1.0

    # Medium sweep (+/- 1.0° step 0.25°)
    if abs(best_ang) >= 0.5:
        for delta in (-0.75, -0.5, -0.25, 0.25, 0.5, 0.75):
            cand = best_ang + delta
            sc = _score(cand)
            if sc > best_sc:
                best_sc = sc
                best_ang = cand

        # Fine sweep (+/- 0.2° step 0.1°)
        for delta in (-0.2, -0.1, 0.1, 0.2):
            cand = best_ang + delta
            sc = _score(cand)
            if sc > best_sc:
                best_sc = sc
                best_ang = cand

    if abs(best_ang) < float(min_deg) or best_sc < 1.12:
        return 0.0
    return round(float(best_ang), 1)


def deskew_image_with_matrix(
    img: Image.Image,
    angle_cw_deg: float,
) -> Tuple[Image.Image, np.ndarray, np.ndarray]:
    """Rotate `img` counter-clockwise by `+angle_cw_deg` to level a clockwise-tilted document to 0°.
    Returns `(deskewed_pil, m_fwd, m_inv)` where `m_fwd` maps orig -> deskewed and `m_inv` maps deskewed -> orig.
    """
    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    cx, cy = w / 2.0, h / 2.0

    m_fwd = cv2.getRotationMatrix2D((cx, cy), float(angle_cw_deg), 1.0).astype(np.float64)
    cos_v = abs(m_fwd[0, 0])
    sin_v = abs(m_fwd[0, 1])
    nw = max(w, int(math.ceil(h * sin_v + w * cos_v)))
    nh = max(h, int(math.ceil(h * cos_v + w * sin_v)))
    m_fwd[0, 2] += nw / 2.0 - cx
    m_fwd[1, 2] += nh / 2.0 - cy

    warped = cv2.warpAffine(
        arr,
        m_fwd,
        (nw, nh),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    m_inv = cv2.invertAffineTransform(m_fwd).astype(np.float64)
    return Image.fromarray(warped, mode="RGB"), m_fwd, m_inv


def map_box_affine(
    box: Tuple[int, int, int, int],
    mat: np.ndarray,
    bounds_wh: Tuple[int, int],
) -> Tuple[int, int, int, int]:
    """Project an axis-aligned box `(x1, y1, x2, y2)` through a 2x3 affine matrix `mat`."""
    x1, y1, x2, y2 = box
    corners = np.array(
        [[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]],
        dtype=np.float64,
    )
    pts = corners @ mat.T
    bw, bh = int(bounds_wh[0]), int(bounds_wh[1])
    nx1 = max(0, min(bw - 2, int(math.floor(float(pts[:, 0].min())))))
    ny1 = max(0, min(bh - 2, int(math.floor(float(pts[:, 1].min())))))
    nx2 = max(nx1 + 2, min(bw, int(math.ceil(float(pts[:, 0].max())))))
    ny2 = max(ny1 + 2, min(bh, int(math.ceil(float(pts[:, 1].max())))))
    return (nx1, ny1, nx2, ny2)


def reverse_composite_deskewed_edits(
    orig_img: Image.Image,
    deskewed_before: Image.Image,
    deskewed_after: Image.Image,
    m_inv: np.ndarray,
    edit_boxes_deskewed: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    feather_px: int = 1,
) -> Image.Image:
    """Rotate ONLY the edited regions from `deskewed_after` back to `orig_img` via `m_inv`
    and composite strictly inside the changed-pixel ROI mask, keeping 100% original pixel sharpness
    everywhere outside the edited regions!
    """
    orig_arr = np.asarray(orig_img.convert("RGB"))
    oh, ow = orig_arr.shape[:2]

    bef_arr = np.asarray(deskewed_before.convert("RGB"))
    aft_arr = np.asarray(deskewed_after.convert("RGB"))
    if bef_arr.shape != aft_arr.shape:
        aft_arr = np.asarray(deskewed_after.convert("RGB").resize(deskewed_before.size, Image.Resampling.LANCZOS))

    diff = np.max(np.abs(aft_arr.astype(np.int16) - bef_arr.astype(np.int16)), axis=2)
    changed_u8 = (diff > 2).astype(np.uint8) * 255
    if int(np.count_nonzero(changed_u8)) == 0:
        return orig_img.convert("RGB").copy()

    # Slight 2px dilation covers anti-aliased transition at edit edges without touching neighbors
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_deskew = cv2.dilate(changed_u8, k5, iterations=1)

    warped_after = cv2.warpAffine(
        aft_arr,
        m_inv,
        (ow, oh),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    warped_mask = cv2.warpAffine(
        mask_deskew,
        m_inv,
        (ow, oh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    if feather_px > 0:
        warped_mask_f = cv2.GaussianBlur(warped_mask.astype(np.float32) / 255.0, (0, 0), sigmaX=max(0.5, feather_px * 0.65))
        # Preserve strict 0 outside dilated neighborhood so untouched pixels stay 100% bit-exact!
        support = cv2.dilate((warped_mask > 4).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
        alpha = np.where(support, np.clip(warped_mask_f, 0.0, 1.0), 0.0)
    else:
        alpha = np.clip(warped_mask.astype(np.float32) / 255.0, 0.0, 1.0)

    active = alpha > 1e-4
    out = orig_arr.copy()
    a3 = alpha[active, None]
    blended = orig_arr[active].astype(np.float32) * (1.0 - a3) + warped_after[active].astype(np.float32) * a3
    out[active] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def _rotate_mask_ccw(mask_u8: np.ndarray, angle_ccw: float) -> np.ndarray:
    """Rotate a binary mask counter-clockwise by `angle_ccw` degrees (expanded to avoid clipping)."""
    h, w = mask_u8.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    mat = cv2.getRotationMatrix2D((cx, cy), angle_ccw, 1.0)
    cos_v = abs(mat[0, 0])
    sin_v = abs(mat[0, 1])
    nw = max(w, int(math.ceil(h * sin_v + w * cos_v)))
    nh = max(h, int(math.ceil(h * cos_v + w * sin_v)))
    mat[0, 2] += nw / 2.0 - cx
    mat[1, 2] += nh / 2.0 - cy
    return cv2.warpAffine(mask_u8, mat, (nw, nh), flags=cv2.INTER_NEAREST, borderValue=0)


def estimate_text_angle_cv(ink_mask_u8: np.ndarray, max_deg: float = 22.0) -> float:
    """Detect clockwise tilt/skew angle (degrees) of text strokes inside `ink_mask_u8`
    via horizontal projection-profile variance maximization (robust even on 1-line tilted text!).
    Returns 0.0 for straight horizontal text; positive angle = tilted clockwise (downward left->right).
    """
    ys, xs = np.nonzero(ink_mask_u8)
    if len(xs) < 40:
        return 0.0
    ink_w = int(xs.max() - xs.min() + 1)
    ink_h = int(ys.max() - ys.min() + 1)
    # Need a reasonably wide line to distinguish tilt from tall letters
    if ink_w < max(36, int(ink_h * 1.45)):
        return 0.0

    # Crop tightly around ink for fast deskew search
    sub = ink_mask_u8[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    # Downscale if huge so search takes < 3ms
    sh, sw = sub.shape[:2]
    if sw > 360:
        sc = 360.0 / sw
        sub = cv2.resize(sub, (360, max(8, int(round(sh * sc)))), interpolation=cv2.INTER_NEAREST)

    def _score(deg_cw: float) -> float:
        # Rotating counter-clockwise by +deg_cw deskews a clockwise-tilted +deg_cw line to 0°!
        rot = _rotate_mask_ccw(sub, deg_cw) if abs(deg_cw) > 0.05 else sub
        proj = (rot > 0).sum(axis=1).astype(np.float32)
        return float(np.sum(proj * proj))

    score0 = _score(0.0)
    best_ang = 0.0
    best_sc = score0

    # Coarse sweep (-max_deg .. +max_deg step 1.0°)
    ang = -max_deg
    while ang <= max_deg + 1e-6:
        sc = _score(ang)
        if sc > best_sc:
            best_sc = sc
            best_ang = ang
        ang += 1.0

    # Fine sweep (+/- 1.0° step 0.25°)
    if abs(best_ang) >= 0.5:
        for delta in (-0.75, -0.5, -0.25, 0.25, 0.5, 0.75):
            cand = best_ang + delta
            sc = _score(cand)
            if sc > best_sc:
                best_sc = sc
                best_ang = cand

    # Require meaningful improvement over 0° so straight documents never get spurious tilt
    if abs(best_ang) < 1.2 or best_sc < score0 * 1.06:
        return 0.0
    return round(float(best_ang), 1)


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

    search_start = int(lh * 0.55)
    body_thresh = max(2.0, peak * 0.34)
    baseline_rel = lh - 1
    for r in range(lh - 1, search_start - 1, -1):
        if row_counts[r] >= body_thresh:
            baseline_rel = r + 1
            break
    return float(line_top_y + baseline_rel)


def _binary_search_size_by_metric(
    font_name: str,
    ref_line: str,
    target_val: float,
    measure_width: bool,
    bold: bool = False,
    italic: bool = False,
) -> int:
    dummy = Image.new("L", (16, 16), 0)
    draw = ImageDraw.Draw(dummy)
    lo, hi = 6, 300
    best_sz = 16
    best_err = 1e9
    while lo <= hi:
        mid = (lo + hi) // 2
        fnt = load_pil_font(font_name, mid, bold=bold, italic=italic)
        bb = draw.textbbox((0, 0), ref_line, font=fnt)
        val = max(1.0, float((bb[2] - bb[0]) if measure_width else (bb[3] - bb[1])))
        err = abs(val - target_val)
        if err < best_err:
            best_err = err
            best_sz = mid
        if val < target_val:
            lo = mid + 1
        else:
            hi = mid - 1
    return max(6, min(300, best_sz))


def fit_font_size_to_ink_height(
    font_name: str,
    target_ink_h: float,
    sample_text: str = "",
    bold: bool = False,
    italic: bool = False,
    target_ink_w: Optional[float] = None,
) -> int:
    """Calibrate exact PIL font size (px) using DUAL height + width verification so
    a noisy box, nearby barcode, or tilt can NEVER cause oversized text explosion!
    """
    if target_ink_h <= 3.0:
        return 14

    ref_line = (sample_text or "").strip().splitlines()[0].strip() if sample_text and sample_text.strip() else "Hộg"
    ref_line = unicodedata.normalize("NFC", ref_line)

    size_h = _binary_search_size_by_metric(
        font_name, ref_line, target_ink_h, measure_width=False, bold=bold, italic=italic
    )

    # Dual width verification whenever we know a multi-character original line!
    if target_ink_w is not None and target_ink_w > 12.0 and len(ref_line) >= 3:
        size_w = _binary_search_size_by_metric(
            font_name, ref_line, target_ink_w, measure_width=True, bold=bold, italic=italic
        )
        # Hard anti-explosion clamp: if height estimate exceeds width estimate significantly
        # (e.g. stray graphic/barcode or residual tilt inflated ink height), trust width!
        if size_h > size_w * 1.16:
            return max(6, min(300, int(round(size_w * 1.02))))
        if 0.80 <= (size_w / max(1.0, float(size_h))) <= 1.25:
            return max(6, min(300, int(round(0.55 * size_h + 0.45 * size_w))))

    return max(6, min(300, size_h))


def _segment_horizontal_bands(mask_u8: np.ndarray) -> List[Tuple[int, int]]:
    """Find contiguous non-empty horizontal bands in a binary mask, merging only diacritic fragments."""
    h = mask_u8.shape[0]
    row_has_ink = (mask_u8 > 0).any(axis=1)
    raw_spans: List[Tuple[int, int]] = []
    in_run = False
    run_start = 0
    for r, active in enumerate(row_has_ink):
        if active and not in_run:
            in_run = True
            run_start = r
        elif not active and in_run:
            in_run = False
            raw_spans.append((run_start, r))
    if in_run:
        raw_spans.append((run_start, h))

    if not raw_spans:
        return []

    max_span_h = max(e - s for s, e in raw_spans)
    merge_gap = max(2, min(10, int(round(max_span_h * 0.25))))
    merged: List[Tuple[int, int]] = []
    for st_r, en_r in raw_spans:
        if merged:
            prev_s, prev_e = merged[-1]
            gap = st_r - prev_e
            prev_h = prev_e - prev_s
            cur_h = en_r - st_r
            # Merge ONLY if gap is tiny OR one of the two pieces is a thin diacritic cap/dot!
            is_diacritic_pair = (min(prev_h, cur_h) <= max(6, int(max_span_h * 0.36))) and (gap <= merge_gap)
            if gap <= max(2, merge_gap // 2) or is_diacritic_pair:
                merged[-1] = (prev_s, en_r)
                continue
        merged.append((st_r, en_r))

    valid = [(s, e) for s, e in merged if (e - s) >= 4]
    return valid or [(raw_spans[0][0], raw_spans[-1][1])]


def _pick_best_single_text_band(mask_u8: np.ndarray, bands: List[Tuple[int, int]]) -> Tuple[int, int]:
    """When known text is 1 line but multiple distinct bands exist (e.g. a barcode bottom or
    neighboring line leaked into the top/bottom of `box`), pick the TRUE target text band
    instead of blindly merging them into a 2.5x giant height!
    """
    if len(bands) == 1:
        return bands[0]
    h, w = mask_u8.shape[:2]
    cy_mid = h * 0.5
    best_band = bands[0]
    best_score = -1e9
    for s_r, e_r in bands:
        band_m = mask_u8[s_r:e_r, :]
        _, xs = np.nonzero(band_m)
        if len(xs) == 0:
            continue
        span_w = float(xs.max() - xs.min() + 1)
        span_h = float(e_r - s_r)
        fill_density = float(len(xs)) / max(1.0, span_w * span_h)
        # Penalize bands touching extreme top/bottom edge (often leaked barcode/neighbor line!)
        edge_penalty = 0.72 if (s_r <= 1 or e_r >= h - 1) else 1.0
        # Penalize hyper-dense solid bars/barcodes (normal text fill density is ~0.18..0.55)
        density_factor = 0.65 if fill_density > 0.68 else 1.0
        dist_center = abs(((s_r + e_r) * 0.5) - cy_mid) / max(1.0, h)
        center_bonus = 1.0 - 0.55 * dist_center
        score = span_w * edge_penalty * density_factor * center_bonus
        if score > best_score:
            best_score = score
            best_band = (s_r, e_r)
    return best_band


def analyze_box_typography_cv(
    img: Image.Image,
    box: Tuple[int, int, int, int],
    known_text: str = "",
    font_name: str = "Times New Roman (Serif)",
    bold: bool = False,
    italic: bool = False,
    force_upright: bool = False,
) -> Dict[str, Any]:
    """Measure TRUE typography metrics directly from image pixels inside `box`:
    - Interior 2-cluster CIELAB K-means bg/ink separation (handles white-on-gold banners & colored ink!)
    - Cut-edge connected-component filtering (protects against clipped labels like 'Ngày sinh:', 'HỌC LỰC:')
    - Core-region 45%–82% Delta-E + majority-cluster ink color measurement (immune to black label noise!)
    - Automatic deskew angle detection (`rotation_deg`) unless `force_upright=True` (already deskewed to 0°)
    - Anti-barcode / anti-neighbor band selection + strict height+width dual font-size calibration!
    """
    rgb_img = img.convert("RGB")
    w, h = rgb_img.size
    x1, y1, x2, y2 = box
    x1, y1 = max(0, min(w - 1, int(x1))), max(0, min(h - 1, int(y1)))
    x2, y2 = max(x1 + 1, min(w, int(x2))), max(y1 + 1, min(h, int(y2)))
    bh = max(1, y2 - y1)
    bw = max(1, x2 - x1)

    border_bg = estimate_border_color(rgb_img, (x1, y1, x2, y2))
    patch = np.asarray(rgb_img.crop((x1, y1, x2, y2)))
    ink_mask, delta_e, det_bg_rgb = _segment_ink_in_patch(patch, border_bg)
    ink_mask = _filter_edge_cut_components(ink_mask, patch_rgb=patch)
    bg_hex = rgb_to_hex(det_bg_rgb)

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
            "font_size_px": max(10, min(220, int(round(bh * 0.58)))),
            "alignment": "left",
            "rotation_deg": 0.0,
            "est_noise": est_noise,
            "est_blur": 0.0,
        }

    # --- 1. Detect Tilt / Skew Angle FIRST so tilted cards measure true letter height! ---
    known_lines = [ln.strip() for ln in (known_text or "").splitlines() if ln.strip()]
    det_angle = 0.0 if force_upright else (estimate_text_angle_cv(ink_mask) if len(known_lines) <= 1 else 0.0)

    # --- 2. Deskew mask for accurate band/height/width measurement ---
    if abs(det_angle) >= 1.2:
        meas_mask = _rotate_mask_ccw(ink_mask, det_angle)
    else:
        meas_mask = ink_mask

    valid_spans = _segment_horizontal_bands(meas_mask)
    if not valid_spans:
        valid_spans = [(0, meas_mask.shape[0])]

    if len(known_lines) == 1 and len(valid_spans) > 1:
        # Pick the strongest true text band (do NOT merge stray barcode or neighboring line!)
        chosen_band = _pick_best_single_text_band(meas_mask, valid_spans)
        valid_spans = [chosen_band]
        # If 0° (unrotated), restrict original ink_mask to chosen_band so ink color & ink_box exclude barcode!
        if abs(det_angle) < 1.2:
            filtered_mask = np.zeros_like(ink_mask)
            filtered_mask[chosen_band[0] : chosen_band[1], :] = ink_mask[chosen_band[0] : chosen_band[1], :]
            if int(np.count_nonzero(filtered_mask)) >= 6:
                ink_mask = filtered_mask
                ys, xs = np.nonzero(ink_mask)

    # --- 3. Anti-Black-Noise Core Ink Color (central horizontal core + dominant cluster + 45%–82% Delta-E) ---
    ix_min_c, ix_max_c = int(xs.min()), int(xs.max())
    span_w_c = ix_max_c - ix_min_c + 1
    if span_w_c >= 26:
        margin_lr = int(round(span_w_c * 0.135))
        core_sel = (xs >= ix_min_c + margin_lr) & (xs <= ix_max_c - margin_lr)
        if int(np.count_nonzero(core_sel)) >= 16:
            c_ys, c_xs = ys[core_sel], xs[core_sel]
        else:
            c_ys, c_xs = ys, xs
    else:
        c_ys, c_xs = ys, xs

    ink_de_core = delta_e[c_ys, c_xs]
    ink_rgb_core = patch[c_ys, c_xs]
    p40 = float(np.percentile(ink_de_core, 40))
    solid_sel = ink_de_core >= p40
    solid_rgb = ink_rgb_core[solid_sel] if int(np.count_nonzero(solid_sel)) >= 8 else ink_rgb_core
    solid_de = ink_de_core[solid_sel] if int(np.count_nonzero(solid_sel)) >= 8 else ink_de_core
    solid_xs = c_xs[solid_sel] if int(np.count_nonzero(solid_sel)) >= 8 else c_xs

    # If 2 distinct ink colors still coexist (e.g. residual black label vs blue/green/red value), keep dominant cluster!
    if len(solid_rgb) >= 24:
        solid_lab = cv2.cvtColor(solid_rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
        if len(solid_lab) > 2000:
            step_c = max(1, len(solid_lab) // 2000)
            km_in = solid_lab[::step_c]
        else:
            km_in = solid_lab
        try:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 0.5)
            _, _, km_centers = cv2.kmeans(km_in, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
            if float(np.linalg.norm(km_centers[0] - km_centers[1])) >= 22.0:
                d0 = np.linalg.norm(solid_lab - km_centers[0][None, :], axis=1)
                d1 = np.linalg.norm(solid_lab - km_centers[1][None, :], axis=1)
                is_c1 = d1 < d0
                cnt1 = int(np.count_nonzero(is_c1))
                cnt0 = len(is_c1) - cnt1
                if abs(cnt1 - cnt0) > max(4, int(0.08 * len(is_c1))):
                    dom_mask = is_c1 if cnt1 > cnt0 else (~is_c1)
                else:
                    # Near tie -> prefer cluster closer to horizontal center of box
                    mid_x = (ix_min_c + ix_max_c) * 0.5
                    dist1 = float(np.mean(np.abs(solid_xs[is_c1] - mid_x))) if cnt1 else 1e9
                    dist0 = float(np.mean(np.abs(solid_xs[~is_c1] - mid_x))) if cnt0 else 1e9
                    dom_mask = is_c1 if dist1 <= dist0 else (~is_c1)
                if int(np.count_nonzero(dom_mask)) >= 6:
                    solid_rgb = solid_rgb[dom_mask]
                    solid_de = solid_de[dom_mask]
        except Exception:
            pass

    # Take median of 45%–82% Delta-E band (rejects AA fringe AND dark/black extreme outliers!)
    p45 = float(np.percentile(solid_de, 45))
    p82 = float(np.percentile(solid_de, 82))
    band_sel = (solid_de >= p45) & (solid_de <= p82)
    core_pixels = solid_rgb[band_sel] if int(np.count_nonzero(band_sel)) >= 4 else solid_rgb
    med_ink = np.median(core_pixels, axis=0)
    text_rgb = (int(round(med_ink[0])), int(round(med_ink[1])), int(round(med_ink[2])))
    text_hex = rgb_to_hex(text_rgb)
    core_thresh = p82

    # --- 4. Tight Ink Bounding Box in full image coords ---
    ix1_rel, ix2_rel = int(xs.min()), int(xs.max()) + 1
    iy1_rel, iy2_rel = int(ys.min()), int(ys.max()) + 1
    ink_box = (x1 + ix1_rel, y1 + iy1_rel, x1 + ix2_rel, y1 + iy2_rel)

    # --- 5. Measure True Deskewed Height, Width & Baseline ---
    line_baselines: List[float] = []
    line_heights: List[float] = []
    line_widths: List[float] = []
    for s_r, e_r in valid_spans:
        sub_mask = meas_mask[s_r:e_r, :]
        _, sxs = np.nonzero(sub_mask)
        lw_m = float(sxs.max() - sxs.min() + 1) if len(sxs) > 0 else float(ix2_rel - ix1_rel)
        line_widths.append(lw_m)
        line_heights.append(float(e_r - s_r))
        if abs(det_angle) < 1.2:
            line_baselines.append(_estimate_line_baseline_from_mask(sub_mask, y1 + s_r))

    primary_h = line_heights[0] if line_heights else float(max(1, iy2_rel - iy1_rel))
    primary_w = line_widths[0] if (len(valid_spans) == 1 and line_widths) else None
    sample_line = known_lines[0] if known_lines else ""

    calibrated_size = fit_font_size_to_ink_height(
        font_name=font_name,
        target_ink_h=primary_h,
        sample_text=sample_line,
        bold=bold,
        italic=italic,
        target_ink_w=primary_w,
    )

    # --- 6. Alignment Heuristic inside selection box ---
    left_gap = ix1_rel
    right_gap = max(0, bw - ix2_rel)
    if left_gap > bw * 0.12 and right_gap > bw * 0.12 and abs(left_gap - right_gap) <= max(14, bw * 0.14):
        align = "center"
    elif right_gap < left_gap * 0.45 and left_gap > 16:
        align = "right"
    else:
        align = "left"

    # --- 7. Optical softness estimation (for optional scan realism) ---
    mid_band = int(np.count_nonzero((delta_e >= 12.0) & (delta_e < core_thresh * 0.85)))
    soft_ratio = mid_band / max(1, len(xs))
    est_blur = round(min(0.9, max(0.0, (soft_ratio - 0.55) * 0.65)), 2) if paper_noise >= 1.8 else 0.0

    return {
        "has_ink": True,
        "bg_color_hex": bg_hex,
        "text_color_hex": text_hex,
        "ink_box": ink_box,
        "baseline_y": line_baselines[0] if (len(line_baselines) == 1 and abs(det_angle) < 1.2) else None,
        "line_baselines": line_baselines,
        "line_count": len(valid_spans),
        "font_size_px": calibrated_size,
        "alignment": align,
        "rotation_deg": det_angle,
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


def _clean_box_background(
    base: Image.Image,
    box: Tuple[int, int, int, int],
    bg_mode: str = "stroke_inpaint",
    bg_color_hex: Optional[str] = None,
) -> Image.Image:
    """Erase old text inside `box` using the requested background mode (v3.0 gradient-smart stroke clean)."""
    x1, y1, x2, y2 = box
    if bg_mode == "stroke_inpaint":
        return clean_text_background_smart(base, box, dilate_px=3)
    if bg_mode == "inpaint":
        mask = create_rect_mask(base.width, base.height, box, expand_px=1)
        cleaned = local_inpaint(base, mask, method="telea", radius=5)
        return blend_inpainted_region(base, cleaned, mask, feather_px=2)
    if bg_mode == "fill":
        out = base.convert("RGB").copy()
        fill_rgb = hex_to_rgb(bg_color_hex) if bg_color_hex else estimate_border_color(out, box)
        draw_bg = ImageDraw.Draw(out)
        draw_bg.rectangle([x1, y1, x2, y2], fill=fill_rgb)
        return out
    return base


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
    exact baseline/bearing compensation, gradient-smart stroke background preservation, safe
    negative-offset compositing, and optional scan realism matching.
    """
    base = img.convert("RGB").copy()
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    # 1. Clean background behind old text
    base = _clean_box_background(base, box, bg_mode=bg_mode, bg_color_hex=bg_color_hex)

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

    # Never apply Multiply blend to light text (e.g. white text on gold/dark banner would vanish!)
    eff_ink_blend = ink_blend
    if eff_ink_blend.lower() == "multiply":
        ink_luma = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
        bg_ref_rgb = hex_to_rgb(bg_color_hex) if bg_color_hex else estimate_border_color(base, box)
        bg_luma = 0.299 * bg_ref_rgb[0] + 0.587 * bg_ref_rgb[1] + 0.114 * bg_ref_rgb[2]
        if ink_luma >= bg_luma - 25.0 or ink_luma > 165.0:
            eff_ink_blend = "normal"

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
        return _safe_composite_layer(base, txt_layer, paste_x, paste_y, blend_mode=eff_ink_blend)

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
    content_h = th / ss
    if abs(rotation_deg) > 0.5:
        rad = math.radians(rotation_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        cx0 = rx1 + rbw / 2.0
        cy0 = ry1 + rbh / 2.0
        orig_len = max(1.0, (rbw - content_h * abs(sin_a)) / max(0.25, abs(cos_a)))
        if align == "center":
            anchor_cx = cx0 + offset_x
            anchor_cy = cy0 + offset_y
        elif align == "right":
            delta = (orig_len - content_w) / 2.0
            anchor_cx = cx0 + cos_a * delta + offset_x
            anchor_cy = cy0 + sin_a * delta + offset_y
        else:
            delta = (content_w - orig_len) / 2.0
            anchor_cx = cx0 + cos_a * delta + offset_x
            anchor_cy = cy0 + sin_a * delta + offset_y
    else:
        if align == "center":
            anchor_cx = rx1 + rbw / 2.0 + offset_x
        elif align == "right":
            anchor_cx = (rx2 if ink_box is not None else x2 - padding_px) - content_w / 2.0 + offset_x
        else:
            anchor_cx = (rx1 if ink_box is not None else x1 + padding_px) + content_w / 2.0 + offset_x
        anchor_cy = ry1 + rbh / 2.0 + offset_y

    paste_x = int(round(anchor_cx - final_w / 2.0))
    paste_y = int(round(anchor_cy - final_h / 2.0))

    return _safe_composite_layer(base, txt_layer, paste_x, paste_y, blend_mode=eff_ink_blend)


def batch_render_text_items(
    img: Image.Image,
    items: List[Dict[str, Any]],
) -> Image.Image:
    """Apply a list of text replacement specifications onto `img` using 2-Pass Rendering (v3.0):
    - Pass 1: Erase old text strokes across ALL enabled boxes first so every line gets a clean surface.
    - Pass 2: Draw ALL replacement texts onto the cleaned surface (`bg_mode='none'`), strictly
      preventing any later box from erasing descenders/ascenders of an earlier rendered line!
    """
    active_items = [it for it in items if it.get("enabled", True)]
    if not active_items:
        return img.convert("RGB").copy()

    out = img.convert("RGB").copy()

    # Pass 1: Erase / clean all enabled boxes before drawing ANY new text
    bg_refs: List[Optional[str]] = []
    for it in active_items:
        box = it["box"]
        bg_hex = it.get("bg_color_hex")
        if not bg_hex:
            bg_hex = rgb_to_hex(estimate_border_color(out, box))
        bg_refs.append(bg_hex)
        out = _clean_box_background(
            base=out,
            box=box,
            bg_mode=it.get("bg_mode", "stroke_inpaint"),
            bg_color_hex=bg_hex,
        )

    # Pass 2: Draw all new text layers cleanly onto the already-erased background
    for it, bg_hex in zip(active_items, bg_refs):
        txt = unicodedata.normalize("NFC", str(it.get("text", "") or ""))
        if not txt:
            continue
        out = render_text_on_image(
            img=out,
            box=it["box"],
            text=txt,
            font_name=it["font_name"],
            font_size_px=int(it.get("font_size_px", 24)),
            text_color_hex=it.get("text_color_hex", "#111111"),
            bg_mode="none",
            bg_color_hex=bg_hex,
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


def render_text_items_with_deskew(
    orig_img: Image.Image,
    items: List[Dict[str, Any]],
    deskew_img: Optional[Image.Image] = None,
    m_inv: Optional[np.ndarray] = None,
) -> Image.Image:
    """Render `items` either directly on `orig_img` (0° case) or at 0° on `deskew_img`
    followed by Reverse ROI Composite back onto `orig_img` (preserving 100% original sharpness).
    """
    if deskew_img is None or m_inv is None:
        return batch_render_text_items(orig_img, items)
    deskew_after = batch_render_text_items(deskew_img, items)
    edit_boxes = [it["box"] for it in items if it.get("enabled", True)]
    return reverse_composite_deskewed_edits(
        orig_img=orig_img,
        deskewed_before=deskew_img,
        deskewed_after=deskew_after,
        m_inv=m_inv,
        edit_boxes_deskewed=edit_boxes,
        feather_px=1,
    )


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

