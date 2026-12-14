"""Quantitative & Regression Verification Suite for AI MAGIC EDITOR v3.0.

Covers:
1. Synthetic tilted card (+7.5°) hard case:
   - Global Auto-Deskew angle detection (`+7.5°` ± 0.6°; `0.0°` on straight docs)
   - Black labels adjacent to values ('HỌ VÀ TÊN:', 'Ngày sinh:', 'Trường:', 'Chuyên ngành:', 'HỌC LỰC:', 'Xếp loại:')
   - Dark blue, red, green, and white-on-gold-gradient ink color accuracy (anti-black-noise!)
   - Cut-edge connected-component protection (even when box grazes adjacent black label)
   - Smart vertical column-linear gradient background removal (smooth gold banner, no Telea smear)
   - 2-Pass batch rendering on 6 tightly-spaced lines (no cross-line clipping/erasing)
   - Reverse ROI Composite preserving 100% bit-exact sharpness everywhere outside edited ROI
2. AI Orchestration & Error Handling:
   - `auto` localization routing priority: GitHub GPT-4o -> OpenRouter Qwen-VL-72B -> Gemini Full Flash -> flash-lite
   - `auto` general routing priority: Gemini auto-latest first
   - Clear Vietnamese 429 Free Tier (quota=0) error message for Gemini Image Edit
3. Full Regression Checks:
   - Native selectable PDF text extraction, substring Find & Replace, edited PDF export
   - Table gridline preservation during stroke cleaning
   - Barcode / neighboring band rejection in `analyze_box_typography_cv`
   - Streamlit `AppTest` smoke test for `app.py` (including Canvas handoff helper state)
"""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock, patch

import cv2
import fitz
import numpy as np
from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core import ai_client
from core.command_engine import build_find_replace_ops_pdf, resolve_pdf_command_operations
from core.document_io import (
    export_edited_pdf_bytes,
    extract_pdf_text_lines,
    render_pdf_page,
)
from core.fonts import load_pil_font
from core.image_ops import (
    analyze_box_typography_cv,
    batch_render_text_items,
    clean_text_background_smart,
    deskew_image_with_matrix,
    detect_global_document_angle,
    hex_to_rgb,
    map_box_affine,
    render_text_items_with_deskew,
)


def _rgb_dist(hex_a: str, rgb_b: Tuple[int, int, int]) -> float:
    ra, ga, ba = hex_to_rgb(hex_a)
    return float(np.linalg.norm(np.array([ra, ga, ba], dtype=np.float32) - np.array(rgb_b, dtype=np.float32)))


def _build_synthetic_hard_card(tilt_deg: float = 7.5) -> Dict[str, Any]:
    """Synthesize a high-resolution award/student card containing:
    - Vertical gold gradient banner with white text
    - 6 tightly-spaced lines with black labels right beside colored values:
      dark blue, red, green, dark blue, green, red
    - Optional global clockwise rotation by `+tilt_deg` onto a neutral canvas.
    Returns upright card, tilted card, ground-truth label boxes, value boxes, colors, and banner gradient.
    """
    cw, ch = 960, 580
    card = Image.new("RGB", (cw, ch), (250, 250, 248))
    arr = np.asarray(card).copy()

    # Outer decorative card border
    cv2.rectangle(arr, (16, 16), (cw - 16, ch - 16), (180, 150, 80), 4)

    # Gold/yellow vertical+horizontal smooth gradient banner: y=36..126, x=36..924
    by1, by2, bx1, bx2 = 36, 126, 36, cw - 36
    yy = np.linspace(0.0, 1.0, by2 - by1, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, bx2 - bx1, dtype=np.float32)[None, :]
    # Top-left bright gold (246, 202, 74) -> bottom-right deep amber (198, 134, 24)
    r_g = 246.0 * (1.0 - 0.7 * yy - 0.3 * xx) + 198.0 * (0.7 * yy + 0.3 * xx)
    g_g = 202.0 * (1.0 - 0.7 * yy - 0.3 * xx) + 134.0 * (0.7 * yy + 0.3 * xx)
    b_g = 74.0 * (1.0 - 0.7 * yy - 0.3 * xx) + 24.0 * (0.7 * yy + 0.3 * xx)
    gold_banner_gt = np.stack([r_g, g_g, b_g], axis=2).clip(0, 255).astype(np.uint8)
    arr[by1:by2, bx1:bx2] = gold_banner_gt

    card = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(card)

    banner_font = load_pil_font("Noto Sans (Sans-serif)", 34, bold=True)
    lbl_font = load_pil_font("Noto Sans (Sans-serif)", 24, bold=True)
    val_font = load_pil_font("Noto Sans (Sans-serif)", 24, bold=True)

    # White text on gold gradient banner
    banner_text = "GIẤY CHỨNG NHẬN THÀNH TÍCH 2025"
    bb_ban = draw.textbbox((0, 0), banner_text, font=banner_font)
    ban_w = bb_ban[2] - bb_ban[0]
    ban_h = bb_ban[3] - bb_ban[1]
    ban_x = (cw - ban_w) // 2
    ban_y = by1 + (by2 - by1 - ban_h) // 2 - bb_ban[1]
    draw.text((ban_x, ban_y), banner_text, font=banner_font, fill=(255, 255, 255))
    ban_ink_bb = draw.textbbox((ban_x, ban_y), banner_text, font=banner_font)
    banner_box = (ban_ink_bb[0] - 8, ban_ink_bb[1] - 6, ban_ink_bb[2] + 8, ban_ink_bb[3] + 6)

    # 6 tightly-spaced lines (vertical pitch = 40px with 24px bold font -> only ~8–12px gap!)
    BLUE = (14, 62, 168)
    RED = (204, 30, 30)
    GREEN = (18, 138, 62)
    BLACK = (18, 18, 18)

    rows_spec = [
        ("HỌ VÀ TÊN:", "NGUYỄN VĂN AN", BLUE, "TRẦN MINH QUÂN"),
        ("Ngày sinh:", "12/05/2003", RED, "24/08/2004"),
        ("Trường:", "ĐẠI HỌC BÁCH KHOA HÀ NỘI", GREEN, "ĐẠI HỌC QUỐC GIA HÀ NỘI"),
        ("Chuyên ngành:", "Kỹ thuật Phần mềm", BLUE, "Khoa học Máy tính"),
        ("HỌC LỰC:", "XUẤT SẮC", GREEN, "GIỎI TOÀN DIỆN"),
        ("Xếp loại:", "HẠNG NHẤT TOÀN KHÓA", RED, "HẠNG NHÌ TOÀN KHÓA"),
    ]

    start_y = 172
    row_pitch = 42
    label_x = 76
    label_boxes: Dict[str, Tuple[int, int, int, int]] = {}
    value_specs: List[Dict[str, Any]] = []

    for idx, (lbl, old_val, rgb_color, new_val) in enumerate(rows_spec):
        ry = start_y + idx * row_pitch
        draw.text((label_x, ry), lbl, font=lbl_font, fill=BLACK)
        lbb = draw.textbbox((label_x, ry), lbl, font=lbl_font)
        label_boxes[lbl] = (int(lbb[0]), int(lbb[1]), int(lbb[2]), int(lbb[3]))

        # Put value very close (only 10px gap after colon!)
        val_x = int(lbb[2]) + 10
        draw.text((val_x, ry), old_val, font=val_font, fill=rgb_color)
        vbb = draw.textbbox((val_x, ry), old_val, font=val_font)
        # Tight value box (with slight 3px pad)
        vbox = (int(vbb[0]) - 3, int(vbb[1]) - 3, int(vbb[2]) + 3, int(vbb[3]) + 3)
        value_specs.append(
            {
                "label": lbl,
                "label_box": label_boxes[lbl],
                "old_text": old_val,
                "new_text": new_val,
                "gt_rgb": rgb_color,
                "box": vbox,
            }
        )

    # Embed upright card onto a larger neutral background and rotate clockwise by `+tilt_deg`
    pad = 160
    full_w, full_h = cw + pad * 2, ch + pad * 2
    upright_canvas = Image.new("RGB", (full_w, full_h), (225, 228, 232))
    upright_canvas.paste(card, (pad, pad))

    # Shift ground-truth boxes by (pad, pad)
    shifted_labels = {k: (b[0] + pad, b[1] + pad, b[2] + pad, b[3] + pad) for k, b in label_boxes.items()}
    shifted_banner_box = (banner_box[0] + pad, banner_box[1] + pad, banner_box[2] + pad, banner_box[3] + pad)
    shifted_values = []
    for vs in value_specs:
        b = vs["box"]
        lb = vs["label_box"]
        shifted_values.append(
            {
                **vs,
                "box": (b[0] + pad, b[1] + pad, b[2] + pad, b[3] + pad),
                "label_box": (lb[0] + pad, lb[1] + pad, lb[2] + pad, lb[3] + pad),
            }
        )

    if abs(tilt_deg) < 0.05:
        tilted_img = upright_canvas.copy()
        m_tilt = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    else:
        arr_u = np.asarray(upright_canvas)
        cx, cy = full_w / 2.0, full_h / 2.0
        # Negative OpenCV angle rotates CLOCKWISE by +tilt_deg!
        m_tilt = cv2.getRotationMatrix2D((cx, cy), -float(tilt_deg), 1.0).astype(np.float64)
        rot_arr = cv2.warpAffine(
            arr_u,
            m_tilt,
            (full_w, full_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(225, 228, 232),
        )
        tilted_img = Image.fromarray(rot_arr, mode="RGB")

    return {
        "upright_canvas": upright_canvas,
        "tilted_img": tilted_img,
        "tilt_deg": tilt_deg,
        "m_tilt": m_tilt,
        "banner_box": shifted_banner_box,
        "banner_old_text": banner_text,
        "banner_new_text": "GIẤY CHỨNG NHẬN THÀNH TÍCH 2026",
        "gold_banner_gt": gold_banner_gt,
        "gold_banner_rect": (bx1 + pad, by1 + pad, bx2 + pad, by2 + pad),
        "label_boxes": shifted_labels,
        "value_specs": shifted_values,
    }


class TestV3Precision(unittest.TestCase):
    """Quantitative v3.0 precision, color, gradient, 2-pass, deskew, AI routing & regression tests."""

    def test_01_global_angle_detection_tilted_and_straight(self) -> None:
        # 1) Tilted +7.5° card -> must detect within ±0.6°
        data_tilted = _build_synthetic_hard_card(tilt_deg=7.5)
        det = detect_global_document_angle(data_tilted["tilted_img"])
        self.assertGreaterEqual(abs(det), 1.5, f"Failed to detect +7.5° tilt (got {det})")
        self.assertAlmostEqual(det, 7.5, delta=0.6, msg=f"Detected angle {det}° too far from +7.5°")

        # 2) Counter-clockwise tilted -6.0° card -> must detect around -6.0°
        data_neg = _build_synthetic_hard_card(tilt_deg=-6.0)
        det_neg = detect_global_document_angle(data_neg["tilted_img"])
        self.assertAlmostEqual(det_neg, -6.0, delta=0.6, msg=f"Detected angle {det_neg}° too far from -6.0°")

        # 3) Straight 0° card -> must return 0.0° (no false tilt!)
        data_straight = _build_synthetic_hard_card(tilt_deg=0.0)
        det_zero = detect_global_document_angle(data_straight["tilted_img"])
        self.assertEqual(det_zero, 0.0, f"Straight 0° document got spurious angle {det_zero}°")

    def test_02_ink_color_anti_black_noise_and_cut_edge_protection(self) -> None:
        data = _build_synthetic_hard_card(tilt_deg=0.0)
        img = data["upright_canvas"]

        # Intentionally expand each value box 14px LEFT so it grazes the black label colon/tail!
        for vs in data["value_specs"]:
            vx1, vy1, vx2, vy2 = vs["box"]
            grazing_box = (max(0, vx1 - 14), vy1, vx2, vy2)
            cv_meta = analyze_box_typography_cv(
                img=img,
                box=grazing_box,
                known_text=vs["old_text"],
                font_name="Noto Sans (Sans-serif)",
                bold=True,
                force_upright=True,
            )
            dist = _rgb_dist(cv_meta["text_color_hex"], vs["gt_rgb"])
            self.assertLess(
                dist,
                28.0,
                f"Label '{vs['label']}' value color drifted! Measured {cv_meta['text_color_hex']} vs GT {vs['gt_rgb']} (dist={dist:.1f})",
            )
            # Explicitly verify colored text was NOT pulled to black!
            mr, mg, mb = hex_to_rgb(cv_meta["text_color_hex"])
            self.assertGreater(
                max(mr, mg, mb) - min(mr, mg, mb),
                50,
                f"Colored ink for '{vs['label']}' became grayish/black: {cv_meta['text_color_hex']}",
            )

        # Also check white text on gold gradient banner
        ban_meta = analyze_box_typography_cv(
            img=img,
            box=data["banner_box"],
            known_text=data["banner_old_text"],
            font_name="Noto Sans (Sans-serif)",
            bold=True,
            force_upright=True,
        )
        white_dist = _rgb_dist(ban_meta["text_color_hex"], (255, 255, 255))
        self.assertLess(
            white_dist,
            24.0,
            f"White text on gold banner drifted: {ban_meta['text_color_hex']} (dist={white_dist:.1f})",
        )

    def test_03_gold_gradient_banner_smooth_erase(self) -> None:
        data = _build_synthetic_hard_card(tilt_deg=0.0)
        img = data["upright_canvas"]
        bx1, by1, bx2, by2 = data["banner_box"]
        gbx1, gby1, _, _ = data["gold_banner_rect"]

        cleaned = clean_text_background_smart(img, data["banner_box"], dilate_px=3)
        cleaned_patch = np.asarray(cleaned.crop((bx1, by1, bx2, by2))).astype(np.float32)

        # Ground-truth pure gold gradient at exact same coordinates (before white text was drawn)
        gt_patch = data["gold_banner_gt"][
            by1 - gby1 : by2 - gby1,
            bx1 - gbx1 : bx2 - gbx1,
        ].astype(np.float32)

        mae = float(np.mean(np.abs(cleaned_patch - gt_patch)))
        p95_err = float(np.percentile(np.abs(cleaned_patch - gt_patch), 95))
        self.assertLess(mae, 3.5, f"Gold gradient banner erase MAE too high ({mae:.2f}) — smearing detected!")
        self.assertLess(p95_err, 12.0, f"Gold gradient banner erase 95th-pct error too high ({p95_err:.2f})!")

    def test_04_end_to_end_tilted_7_5_deskew_2pass_and_reverse_roi_composite(self) -> None:
        """Full end-to-end simulation of the +7.5° hard card:
        Global Auto-Deskew -> AI box_2d at 0° (with slight grazing on left!) -> CV color/size ->
        2-Pass Batch Render -> Reverse ROI Composite back onto original tilted card.
        """
        data = _build_synthetic_hard_card(tilt_deg=7.5)
        tilted = data["tilted_img"]
        orig_arr = np.asarray(tilted)

        # Step 1: Detect global angle and deskew to 0°
        theta = detect_global_document_angle(tilted)
        self.assertAlmostEqual(theta, 7.5, delta=0.6)
        deskew_img, m_fwd, m_inv = deskew_image_with_matrix(tilted, theta)

        # Compose upright -> tilted -> deskewed transform so we know exact value & label positions in deskewed space
        m_t3 = np.vstack([data["m_tilt"], [0.0, 0.0, 1.0]])
        m_f3 = np.vstack([m_fwd, [0.0, 0.0, 1.0]])
        m_u_to_d = (m_f3 @ m_t3)[:2, :]

        # Build calibrated ops in deskewed 0° space (banner + all 6 tightly-spaced colored rows)
        ops: List[Dict[str, Any]] = []

        # Banner op
        ban_d_box = map_box_affine(data["banner_box"], m_u_to_d, deskew_img.size)
        ban_cv = analyze_box_typography_cv(
            deskew_img,
            ban_d_box,
            known_text=data["banner_old_text"],
            font_name="Noto Sans (Sans-serif)",
            bold=True,
            force_upright=True,
        )
        self.assertLess(_rgb_dist(ban_cv["text_color_hex"], (255, 255, 255)), 26.0)
        ops.append(
            {
                "enabled": True,
                "box": ban_d_box,
                "ink_box": ban_cv["ink_box"],
                "baseline_y": ban_cv["baseline_y"],
                "text": data["banner_new_text"],
                "font_name": "Noto Sans (Sans-serif)",
                "font_size_px": ban_cv["font_size_px"],
                "bold": True,
                "italic": False,
                "text_color_hex": ban_cv["text_color_hex"],
                "bg_color_hex": ban_cv["bg_color_hex"],
                "align": "center",
                "rotation_deg": 0.0,
                "bg_mode": "stroke_inpaint",
            }
        )

        # 6 tightly-spaced value rows
        for vs in data["value_specs"]:
            val_d_box = map_box_affine(vs["box"], m_u_to_d, deskew_img.size)
            cv_m = analyze_box_typography_cv(
                deskew_img,
                val_d_box,
                known_text=vs["old_text"],
                font_name="Noto Sans (Sans-serif)",
                bold=True,
                force_upright=True,
            )
            c_dist = _rgb_dist(cv_m["text_color_hex"], vs["gt_rgb"])
            self.assertLess(
                c_dist,
                32.0,
                f"[Tilted +7.5°] Color drift on '{vs['label']}': {cv_m['text_color_hex']} vs {vs['gt_rgb']} (dist={c_dist:.1f})",
            )
            ops.append(
                {
                    "enabled": True,
                    "box": val_d_box,
                    "ink_box": cv_m["ink_box"],
                    "baseline_y": cv_m["baseline_y"],
                    "text": vs["new_text"],
                    "font_name": "Noto Sans (Sans-serif)",
                    "font_size_px": cv_m["font_size_px"],
                    "bold": True,
                    "italic": False,
                    "text_color_hex": cv_m["text_color_hex"],
                    "bg_color_hex": cv_m["bg_color_hex"],
                    "align": "left",
                    "rotation_deg": 0.0,
                    "bg_mode": "stroke_inpaint",
                }
            )

        # Step 2: 2-Pass render at 0° + Reverse ROI Composite onto original tilted image
        final_img = render_text_items_with_deskew(
            orig_img=tilted,
            items=ops,
            deskew_img=deskew_img,
            m_inv=m_inv,
        )
        final_arr = np.asarray(final_img)

        # Assertion A: Every single black label ('HỌ VÀ TÊN:', 'Ngày sinh:', 'Trường:', 'Chuyên ngành:', 'HỌC LỰC:', 'Xếp loại:')
        # must remain completely intact (0% erased / untouched pixels!)
        for lbl, lbox_u in data["label_boxes"].items():
            # Map upright label box into tilted image coordinates, inset 1px on right to exclude border blend
            lbox_t = map_box_affine(
                (lbox_u[0], lbox_u[1], max(lbox_u[0] + 4, lbox_u[2] - 1), lbox_u[3]),
                data["m_tilt"],
                tilted.size,
            )
            lx1, ly1, lx2, ly2 = lbox_t
            diff_lbl = np.max(np.abs(final_arr[ly1:ly2, lx1:lx2].astype(np.int16) - orig_arr[ly1:ly2, lx1:lx2].astype(np.int16)), axis=2)
            # Dark label pixels in original tilted image
            orig_dark = np.mean(orig_arr[ly1:ly2, lx1:lx2], axis=2) < 120
            dark_count = int(np.count_nonzero(orig_dark))
            self.assertGreater(dark_count, 20)
            corrupted_dark = int(np.count_nonzero(orig_dark & (diff_lbl > 15)))
            self.assertEqual(
                corrupted_dark,
                0,
                f"Neighboring black label '{lbl}' lost {corrupted_dark}/{dark_count} dark pixels!",
            )

        # Assertion B: Untouched regions outside the card (corners/borders) are 100% bit-for-bit identical!
        self.assertTrue(np.array_equal(final_arr[:100, :100], orig_arr[:100, :100]), "Top-left untouched corner altered!")
        self.assertTrue(np.array_equal(final_arr[-100:, -100:], orig_arr[-100:, -100:]), "Bottom-right untouched corner altered!")

        # Assertion C: Verify 2-Pass actually rendered new text cleanly on all 6 rows (pixels changed inside value boxes)
        for vs in data["value_specs"]:
            vbox_t = map_box_affine(vs["box"], data["m_tilt"], tilted.size)
            vx1, vy1, vx2, vy2 = vbox_t
            changed_px = int(
                np.count_nonzero(
                    np.max(np.abs(final_arr[vy1:vy2, vx1:vx2].astype(np.int16) - orig_arr[vy1:vy2, vx1:vx2].astype(np.int16)), axis=2) > 20
                )
            )
            self.assertGreater(changed_px, 40, f"Value region for '{vs['label']}' was not rendered!")

    def test_05_two_pass_overlapping_tight_boxes_never_clip_previous_line(self) -> None:
        """Verify 2-Pass rendering prevents Box 2's erase pass from clipping Box 1's newly drawn descenders."""
        img = Image.new("RGB", (500, 140), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        fnt = load_pil_font("Noto Sans (Sans-serif)", 26, bold=True)
        draw.text((30, 20), "Line One AAA", font=fnt, fill=(20, 20, 20))
        draw.text((30, 50), "Line Two BBB", font=fnt, fill=(20, 20, 20))

        # Intentionally overlap Box 1 bottom (y=58) and Box 2 top (y=46), and draw 'ggg yyy' with deep descenders in Box 1!
        items = [
            {
                "enabled": True,
                "box": (26, 18, 320, 58),
                "text": "gggyyy qqq",
                "font_name": "Noto Sans (Sans-serif)",
                "font_size_px": 26,
                "bold": True,
                "text_color_hex": "#CC0000",
                "bg_mode": "inpaint",  # Full rect erase would destroy Box 1 descenders in 1-pass!
                "align": "left",
            },
            {
                "enabled": True,
                "box": (26, 46, 320, 86),
                "text": "Second Line",
                "font_name": "Noto Sans (Sans-serif)",
                "font_size_px": 26,
                "bold": True,
                "text_color_hex": "#0044AA",
                "bg_mode": "inpaint",
                "align": "left",
            },
        ]
        out = batch_render_text_items(img, items)
        arr = np.asarray(out)
        # Red pixels from Box 1's descenders inside the overlap band y=46..58 MUST survive!
        overlap_band = arr[46:58, 26:220]
        red_pixels = int(np.count_nonzero((overlap_band[:, :, 0] > 150) & (overlap_band[:, :, 1] < 80) & (overlap_band[:, :, 2] < 80)))
        self.assertGreater(red_pixels, 15, f"2-Pass failed: Box 2 erased Box 1's descenders in overlap band (red_px={red_pixels})!")

    def test_06_ai_routing_priority_and_429_free_tier_message(self) -> None:
        call_log: List[str] = []

        def fake_openai_provider(provider_id: str, provider_label: str, **kwargs: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            call_log.append(provider_id)
            if provider_id == "github":
                raise ai_client.AIClientError("GitHub rate limited")
            return {"ok": True}, {"provider": provider_id, "provider_label": provider_label, "used_model": kwargs.get("primary_model", "")}

        cfg_all = {
            "vision_provider_mode": "auto",
            "github_models_key": "gh_test_key",
            "github_models_model": "openai/gpt-4o",
            "openrouter_api_key": "or_test_key",
            "openrouter_model": "qwen/qwen2.5-vl-72b-instruct:free",
        }

        # 1) Localization task in auto mode: GitHub -> OpenRouter (before Gemini!)
        with patch.object(ai_client, "_run_openai_provider_with_model_fallback", side_effect=fake_openai_provider):
            data, meta = ai_client._run_vision_json_smart(
                api_keys=["gemini_test_key"],
                gemini_model="auto",
                prompt="locate boxes",
                images_bytes_and_mime=[(b"fake", "image/jpeg")],
                backup_cfg=cfg_all,
                task_type="localization",
            )
            self.assertEqual(call_log, ["github", "openrouter"])
            self.assertEqual(meta["provider"], "openrouter")

        # 2) General task in auto mode: Gemini runs FIRST before GitHub/OpenRouter!
        call_log.clear()
        fake_resp = MagicMock()
        fake_resp.text = json.dumps({"text": "OK"})
        with patch.object(ai_client, "_run_gemini_with_fallback", return_value=(fake_resp, {"provider": "gemini", "used_model": "gemini-3.5-flash-lite"})) as mock_gem:
            data_g, meta_g = ai_client._run_vision_json_smart(
                api_keys=["gemini_test_key"],
                gemini_model="auto",
                prompt="ocr box",
                images_bytes_and_mime=[(b"fake", "image/png")],
                backup_cfg=cfg_all,
                task_type="general",
            )
            self.assertEqual(mock_gem.call_count, 1)
            self.assertEqual(meta_g["provider"], "gemini")

        # 3) Gemini localization ranking puts full Flash BEFORE flash-lite!
        sample_models = [
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3.6-flash",
            "gemini-3.8-flash",
        ]
        loc_ranked = sorted(sample_models, key=ai_client._rank_vision_model_localization, reverse=True)
        self.assertEqual(loc_ranked[0], "gemini-3.8-flash")
        self.assertTrue("lite" not in loc_ranked[0] and "lite" not in loc_ranked[1])
        self.assertTrue("lite" in loc_ranked[-1])

        # 4) Gemini Image Edit 429 Free Tier (quota = 0) produces clear Vietnamese guidance
        ai_client._MODEL_COOLDOWN_UNTIL.clear()
        ai_client._LIVE_MODELS_CACHE.clear()
        with patch.object(ai_client, "_discover_live_gemini_models_cached", return_value=([], [])):
            def _raise_429(_client: Any, _mdl: str) -> Any:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded for free_tier_requests, limit: 0")

            with self.assertRaises(ai_client.AIClientError) as ctx:
                ai_client._run_gemini_with_fallback(
                    api_keys=["AIzaFakeKey1234567890"],
                    call_fn=_raise_429,
                    primary_model="auto",
                    fallback_models=("gemini-3.1-flash-lite-image",),
                    operation_label="Gemini Visual Command",
                    kind="image",
                )
            msg = str(ctx.exception)
            self.assertIn("429", msg)
            self.assertIn("Billing", msg)
            self.assertIn("Cloudflare Workers AI", msg)
            self.assertIn("v3.0", msg)

    def test_07_regression_native_pdf_table_and_barcode(self) -> None:
        # 1) Native PDF text extraction, substring Find & Replace, and PDF export
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 100), "Hop dong ngay 05/12/2025", fontsize=16, color=(0.05, 0.15, 0.6))
        page.insert_text((72, 140), "Tong gia tri: 15.000.000 VND", fontsize=14, color=(0.1, 0.1, 0.1))
        pdf_bytes = doc.tobytes()
        doc.close()

        dpi = 150
        page_img = render_pdf_page(pdf_bytes, 0, dpi=dpi)
        lines = extract_pdf_text_lines(pdf_bytes, 0, dpi=dpi)
        self.assertGreaterEqual(len(lines), 2)

        fr_ops = build_find_replace_ops_pdf(
            pdf_bytes=pdf_bytes,
            page_index=0,
            dpi=dpi,
            query="05/12/2025",
            replacement="15/12/2026",
            pdf_lines=lines,
            page_img=page_img,
        )
        self.assertEqual(len(fr_ops), 1)
        edited_page = batch_render_text_items(page_img, fr_ops)
        out_pdf = export_edited_pdf_bytes(pdf_bytes, {0: edited_page})
        self.assertTrue(out_pdf.startswith(b"%PDF-"))

        # Also test resolve_pdf_command_operations
        resolved = resolve_pdf_command_operations(
            raw_ops=[{"line_id": lines[0]["id"], "action": "replace", "match_substring": "05/12/2025", "new_text": "20/12/2026"}],
            pdf_bytes=pdf_bytes,
            page_index=0,
            dpi=dpi,
            pdf_lines=lines,
            page_img=page_img,
        )
        self.assertEqual(len(resolved), 1)
        self.assertEqual(resolved[0]["text"], "20/12/2026")

        # 2) Table gridline preservation during stroke cleaning
        tbl_img = Image.new("RGB", (400, 120), (255, 255, 255))
        tdraw = ImageDraw.Draw(tbl_img)
        tdraw.rectangle([40, 20, 360, 80], outline=(30, 30, 30), width=2)
        f_tbl = load_pil_font("Noto Sans (Sans-serif)", 22, bold=False)
        tdraw.text((60, 36), "12.500.000", font=f_tbl, fill=(20, 20, 20))
        # Box touching the top and bottom gridlines
        cleaned_tbl = clean_text_background_smart(tbl_img, (40, 20, 360, 80), dilate_px=2)
        arr_t = np.asarray(cleaned_tbl)
        # Top and bottom table border rows (y=20, y=80) must remain dark!
        self.assertLess(float(np.mean(arr_t[20, 50:350])), 90.0, "Top table gridline was erased!")
        self.assertLess(float(np.mean(arr_t[80, 50:350])), 90.0, "Bottom table gridline was erased!")

        # 3) Barcode / neighboring band rejection in analyze_box_typography_cv
        bc_img = Image.new("RGB", (420, 160), (255, 255, 255))
        bdraw = ImageDraw.Draw(bc_img)
        # Draw a thick barcode block at top (y=12..54)
        for bx in range(50, 340, 8):
            bdraw.rectangle([bx, 12, bx + 4, 54], fill=(10, 10, 10))
        # Draw 20px text below barcode (y=76..102)
        f_bc = load_pil_font("Noto Sans (Sans-serif)", 20, bold=True)
        bdraw.text((80, 76), "MSSV: 20215678", font=f_bc, fill=(15, 55, 160))
        # Loose box covering bottom of barcode + text line
        bc_meta = analyze_box_typography_cv(
            bc_img,
            box=(45, 30, 350, 112),
            known_text="MSSV: 20215678",
            font_name="Noto Sans (Sans-serif)",
            bold=True,
            force_upright=True,
        )
        # Must NOT explode font size to ~60px due to barcode!
        self.assertLessEqual(bc_meta["font_size_px"], 28, f"Barcode caused font size explosion: {bc_meta['font_size_px']}px")
        self.assertGreaterEqual(bc_meta["font_size_px"], 14)

    def test_08_plan_command_on_image_full_auto_deskew_pipeline(self) -> None:
        """Verify `plan_command_on_image_gemini` auto-deskews a +7.5° card BEFORE calling AI,
        calibrates ops at 0° with `orig_box` mapped back, and produces clean Reverse ROI output!
        """
        data = _build_synthetic_hard_card(tilt_deg=7.5)
        tilted = data["tilted_img"]
        captured_img_angles: List[float] = []

        def fake_vision_smart(**kwargs: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            # Inspect the actual JPEG image sent to AI -> it MUST already be deskewed to ~0°!
            raw_bytes, _ = kwargs["images_bytes_and_mime"][0]
            sent_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            sent_angle = detect_global_document_angle(sent_img)
            captured_img_angles.append(sent_angle)

            # Compute normalized 0..1000 box_2d for the 1st value row in deskewed space
            theta = detect_global_document_angle(tilted)
            d_img, m_fwd, _ = deskew_image_with_matrix(tilted, theta)
            m_t3 = np.vstack([data["m_tilt"], [0.0, 0.0, 1.0]])
            m_f3 = np.vstack([m_fwd, [0.0, 0.0, 1.0]])
            m_u_to_d = (m_f3 @ m_t3)[:2, :]

            vs0 = data["value_specs"][0]
            bx1, by1, bx2, by2 = map_box_affine(vs0["box"], m_u_to_d, d_img.size)
            dw, dh = d_img.size
            b2d = [
                round(by1 * 1000 / dh),
                round(bx1 * 1000 / dw),
                round(by2 * 1000 / dh),
                round(bx2 * 1000 / dw),
            ]
            return (
                {
                    "summary": "Đổi tên thành TRẦN MINH QUÂN",
                    "is_complex_graphic": False,
                    "needs_visual_ai": False,
                    "visual_prompt": "",
                    "operations": [
                        {
                            "action": "replace",
                            "box_2d": b2d,
                            "old_text": vs0["old_text"],
                            "new_text": vs0["new_text"],
                            "font_family": "Noto Sans",
                            "bold": True,
                            "italic": False,
                            "align": "left",
                            "rotation_deg": 0.0,
                            "reason": "Đổi họ tên",
                        }
                    ],
                },
                {"provider": "github", "provider_label": "GitHub Models", "used_model": "openai/gpt-4o"},
            )

        with patch.object(ai_client, "_run_vision_json_smart", side_effect=fake_vision_smart) as mock_v:
            plan = ai_client.plan_command_on_image_gemini(
                api_key=[],
                command="Đổi NGUYỄN VĂN AN thành TRẦN MINH QUÂN",
                full_img=tilted,
                backup_cfg={"vision_provider_mode": "auto", "github_models_key": "gh_fake"},
            )
            self.assertEqual(mock_v.call_args.kwargs.get("task_type"), "localization")

        self.assertEqual(len(captured_img_angles), 1)
        self.assertEqual(captured_img_angles[0], 0.0, f"Image sent to AI was NOT deskewed (angle={captured_img_angles[0]}°)")
        self.assertAlmostEqual(plan["deskew_angle"], 7.5, delta=0.6)
        self.assertIsNotNone(plan["deskew_img"])
        self.assertIsNotNone(plan["deskew_m_inv"])
        self.assertEqual(len(plan["operations"]), 1)

        op0 = plan["operations"][0]
        self.assertEqual(op0["rotation_deg"], 0.0)
        self.assertAlmostEqual(op0["orig_rotation_deg"], 7.5, delta=0.6)
        self.assertIn("orig_box", op0)
        # Verify dark blue color preserved accurately
        self.assertLess(_rgb_dist(op0["text_color_hex"], data["value_specs"][0]["gt_rgb"]), 32.0)

        # Render with Reverse ROI Composite and verify untouched corner stays bit-exact
        out = render_text_items_with_deskew(
            orig_img=tilted,
            items=plan["operations"],
            deskew_img=plan["deskew_img"],
            m_inv=plan["deskew_m_inv"],
        )
        self.assertTrue(np.array_equal(np.asarray(out)[:100, :100], np.asarray(tilted)[:100, :100]))

    def test_09_streamlit_apptest_smoke(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25)
        at.run()
        self.assertFalse(at.exception, f"Streamlit AppTest raised exception: {at.exception}")
        # Verify v3.0 branding loaded cleanly
        all_md = "\n".join(m.value for m in at.markdown)
        self.assertIn("v3.0", all_md)


if __name__ == "__main__":
    unittest.main(verbosity=2)
