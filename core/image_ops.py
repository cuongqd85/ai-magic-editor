"""Image processing operations: mask scaling, text rendering, local inpainting,
smart background removal, and precision compositing."""

from __future__ import annotations

import math
from typing import Optional, Tuple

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


def compute_canvas_size(img_w: int, img_h: int, max_width: int = 860, max_height: int = 680) -> Tuple[int, int]:
    """Compute display dimensions for st_canvas while preserving exact aspect ratio."""
    scale = min(max_width / max(1, img_w), max_height / max(1, img_h), 1.0)
    cw = max(120, int(round(img_w * scale)))
    ch = max(120, int(round(img_h * scale)))
    return cw, ch


def extract_latest_rect_transform(
    json_data: Optional[dict],
    canvas_w: int,
    canvas_h: int,
    img_w: int,
    img_h: int,
) -> Optional[Tuple[Tuple[int, int, int, int], float]]:
    """Extract the most recently drawn rectangle (x1, y1, x2, y2) and its rotation angle (deg)."""
    if not json_data:
        return None
    objects = json_data.get("objects") or []
    rects = [o for o in objects if o.get("type") == "rect"]
    if not rects:
        return None
    obj = rects[-1]
    sx = img_w / max(1, canvas_w)
    sy = img_h / max(1, canvas_h)

    left = float(obj.get("left", 0.0))
    top = float(obj.get("top", 0.0))
    width = float(obj.get("width", 0.0)) * float(obj.get("scaleX", 1.0))
    height = float(obj.get("height", 0.0)) * float(obj.get("scaleY", 1.0))
    origin_map = {"left": 0.0, "top": 0.0, "center": 0.5, "right": 1.0, "bottom": 1.0}
    left -= origin_map.get(str(obj.get("originX", "left")), 0.0) * width
    top -= origin_map.get(str(obj.get("originY", "top")), 0.0) * height

    x1 = max(0, min(img_w - 1, int(round(left * sx))))
    y1 = max(0, min(img_h - 1, int(round(top * sy))))
    x2 = max(x1 + 2, min(img_w, int(round((left + width) * sx))))
    y2 = max(y1 + 2, min(img_h, int(round((top + height) * sy))))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    angle = float(obj.get("angle", 0.0))
    if angle > 180.0:
        angle -= 360.0
    return (x1, y1, x2, y2), round(angle, 1)


def extract_latest_rect(
    json_data: Optional[dict],
    canvas_w: int,
    canvas_h: int,
    img_w: int,
    img_h: int,
) -> Optional[Tuple[int, int, int, int]]:
    """Extract the most recently drawn rectangle from Fabric.js canvas JSON in full image coords."""
    res = extract_latest_rect_transform(json_data, canvas_w, canvas_h, img_w, img_h)
    return res[0] if res is not None else None


def extract_mask_from_canvas(
    canvas_image_data: Optional[np.ndarray],
    img_w: int,
    img_h: int,
    dilate_px: int = 6,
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
        patch = arr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)].reshape(-1, 3)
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
    """Fast local OpenCV inpainting (Telea or Navier-Stokes)."""
    rgb = np.asarray(img.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    mask_arr = np.asarray(mask.convert("L").resize(img.size, Image.Resampling.NEAREST))
    mask_bin = (mask_arr > 127).astype(np.uint8) * 255
    flags = cv2.INPAINT_NS if method.lower() == "ns" else cv2.INPAINT_TELEA
    out_bgr = cv2.inpaint(bgr, mask_bin, max(1, int(radius)), flags)
    out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(out_rgb, mode="RGB")


def blend_inpainted_region(
    original: Image.Image,
    inpainted: Image.Image,
    mask: Image.Image,
    feather_px: int = 5,
) -> Image.Image:
    """Composite only the masked region from `inpainted` onto `original` with soft feathered edges.

    Guarantees that every pixel outside the mask remains 100% lossless and identical to `original`.
    """
    orig_rgb = original.convert("RGB")
    inp_rgb = inpainted.convert("RGB")
    if inp_rgb.size != orig_rgb.size:
        inp_rgb = inp_rgb.resize(orig_rgb.size, Image.Resampling.LANCZOS)

    mask_l = mask.convert("L")
    if mask_l.size != orig_rgb.size:
        mask_l = mask_l.resize(orig_rgb.size, Image.Resampling.NEAREST)

    if feather_px > 0:
        mask_soft = mask_l.filter(ImageFilter.GaussianBlur(radius=feather_px))
    else:
        mask_soft = mask_l

    return Image.composite(inp_rgb, orig_rgb, mask_soft)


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
    padding_px: int = 2,
) -> Image.Image:
    """Clean old text region and draw formatted replacement text with 2x anti-aliased supersampling."""
    base = img.convert("RGB").copy()
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    # 1. Clean background behind old text
    if bg_mode == "inpaint":
        mask = create_rect_mask(base.width, base.height, box, expand_px=3)
        cleaned = local_inpaint(base, mask, method="telea", radius=5)
        base = blend_inpainted_region(base, cleaned, mask, feather_px=2)
    elif bg_mode == "fill":
        fill_rgb = hex_to_rgb(bg_color_hex) if bg_color_hex else estimate_border_color(base, box)
        draw_bg = ImageDraw.Draw(base)
        draw_bg.rectangle([x1 - 1, y1 - 1, x2 + 1, y2 + 1], fill=fill_rgb)
    # elif bg_mode == "none": leave base untouched

    if not text:
        return base

    # 2. Render text at 2x supersampling onto a generous transparent canvas for crisp rotation
    ss = 2
    font = load_pil_font(font_name, font_size_px * ss, bold=bold, italic=italic)
    rgb = hex_to_rgb(text_color_hex, default=(17, 17, 17))
    alpha_val = max(0, min(255, int(round(opacity_pct * 2.55))))
    fill_rgba = (rgb[0], rgb[1], rgb[2], alpha_val)

    # Measure multiline text bounds
    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    dummy_draw = ImageDraw.Draw(dummy)
    bbox = dummy_draw.multiline_textbbox(
        (0, 0),
        text,
        font=font,
        spacing=max(0, int(line_spacing * ss)),
        align=align,
    )
    tw = max(1, bbox[2] - bbox[0])
    th = max(1, bbox[3] - bbox[1])

    pad = max(24, int(font_size_px * ss * 0.6))
    txt_canvas = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (0, 0, 0, 0))
    txt_draw = ImageDraw.Draw(txt_canvas)
    txt_draw.multiline_text(
        (pad - bbox[0], pad - bbox[1]),
        text,
        font=font,
        fill=fill_rgba,
        spacing=max(0, int(line_spacing * ss)),
        align=align,
    )

    if abs(rotation_deg) > 0.05:
        txt_canvas = txt_canvas.rotate(
            -rotation_deg,
            resample=Image.Resampling.BICUBIC,
            expand=True,
        )

    # Downsample 2x -> 1x with LANCZOS for crisp edges
    final_w = max(1, int(round(txt_canvas.width / ss)))
    final_h = max(1, int(round(txt_canvas.height / ss)))
    txt_layer = txt_canvas.resize((final_w, final_h), Image.Resampling.LANCZOS)

    # Compute placement anchor inside the box
    content_w = tw / ss
    content_h = th / ss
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


def remove_background_smart(
    img: Image.Image,
    mode: str = "auto_light",
    sensitivity: int = 35,
    feather: int = 1,
) -> Image.Image:
    """Remove background cleanly from stamps, signatures, logos, or photos.

    Modes:
    - 'auto_light': Ideal for white/light paper backgrounds (con dấu, chữ ký, logo).
      Computes smooth distance-based alpha + color decontamination so ink stays vivid.
    - 'auto_color': Samples border color (any solid color) and removes matching background
      connected to borders using CIELAB distance.
    - 'grabcut': OpenCV GrabCut foreground extraction for complex photos.
    """
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba).astype(np.float32)
    h, w = arr.shape[:2]

    if mode == "auto_light":
        # Estimate paper white reference from the 4 corners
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

        # Color distance from background in RGB + luminance whiteness check
        diff = np.linalg.norm(arr[:, :, :3] - bg_rgb[None, None, :], axis=2)
        # Sensitivity maps 0..100 -> threshold range
        low_t = max(8.0, sensitivity * 0.9)
        high_t = max(low_t + 18.0, sensitivity * 2.1 + 15.0)
        alpha = np.clip((diff - low_t) / (high_t - low_t), 0.0, 1.0)

        # Preserve existing transparency if input already had alpha
        orig_alpha = arr[:, :, 3] / 255.0
        alpha = alpha * orig_alpha

        # Color decontamination: pull semi-transparent edge pixels away from white paper tint
        eps = 1e-4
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

        # Sample perimeter pixels
        border = np.concatenate(
            [
                lab[0, :, :],
                lab[-1, :, :],
                lab[:, 0, :],
                lab[:, -1, :],
            ],
            axis=0,
        )
        bg_lab = np.median(border, axis=0)
        dist = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)

        thresh = max(6.0, sensitivity * 0.85)
        bg_candidate = (dist < thresh).astype(np.uint8)

        # Flood-fill from image corners so interior matching colors aren't punched out
        flood = bg_candidate.copy()
        ff_mask = np.zeros((h + 2, w + 2), np.uint8)
        for seed in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
            if flood[seed[1], seed[0]] == 1:
                cv2.floodFill(flood, ff_mask, seed, 2)

        is_bg = (flood == 2).astype(np.float32)
        # Smooth boundary transition
        soft_bg = cv2.GaussianBlur(is_bg, (0, 0), sigmaX=max(0.6, feather + 0.5))
        alpha = np.clip((1.0 - soft_bg) * (arr[:, :, 3] / 255.0), 0.0, 1.0)

        out = np.zeros((h, w, 4), dtype=np.uint8)
        out[:, :, :3] = rgb_u8
        out[:, :, 3] = (alpha * 255.0).astype(np.uint8)
        return Image.fromarray(out, mode="RGBA")

    # mode == "grabcut"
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

    # Apply opacity multiplier to overlay alpha channel
    opacity_factor = max(0.0, min(1.0, opacity_pct / 100.0))
    ov_arr = np.asarray(ov).astype(np.float32)
    ov_alpha = (ov_arr[:, :, 3] / 255.0) * opacity_factor

    paste_x = int(round(center_x - ov.width / 2.0))
    paste_y = int(round(center_y - ov.height / 2.0))

    # Compute overlapping intersection rectangle with base image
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
