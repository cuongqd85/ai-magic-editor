"""Compatibility wrapper for streamlit-drawable-canvas across v0.9.x (Fabric v4/v5)
and v0.13+ (Components v2 + Fabric v6).

Key compatibility fixes:
- Filters optional kwargs (`display_toolbar`, `return_image_data`, `max_display_height`) cleanly.
- Ensures `update_streamlit=True` is always forwarded for immediate object sync after mouse-up.
- Normalizes Fabric.js v6 PascalCase object types (`Rect`, `Line`, `Circle`, `LabeledRect`)
  alongside legacy lowercase types (`rect`, `line`, `circle`) so downstream extractors never miss
  drawn shapes at any Zoom level or inside scrollable containers.
"""

from __future__ import annotations

import base64
import inspect
import io
from typing import Any, Dict, Optional

from PIL import Image


def _pil_image_to_data_url(image: Any, *args: Any, **kwargs: Any) -> str:
    """Fallback data-URI encoder for legacy streamlit-drawable-canvas (<=0.9.x)."""
    if isinstance(image, str):
        return image
    if isinstance(image, Image.Image):
        buf = io.BytesIO()
        img = image if image.mode in ("RGB", "RGBA") else image.convert("RGBA")
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    if isinstance(image, (bytes, bytearray)):
        b64 = base64.b64encode(image).decode("ascii")
        return f"data:image/png;base64,{b64}"
    raise TypeError(f"Unsupported image type for canvas background: {type(image)}")


def _ensure_legacy_patch() -> None:
    try:
        import streamlit.elements.image as st_image

        if not hasattr(st_image, "image_to_url"):
            st_image.image_to_url = _pil_image_to_data_url  # type: ignore[attr-defined]
    except Exception:
        pass


def normalize_canvas_json(json_data: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Normalize Fabric.js v5/v6 serialized canvas JSON (lowercase canonical `type` values)."""
    if not isinstance(json_data, dict):
        return json_data
    objects = json_data.get("objects")
    if not isinstance(objects, list):
        return json_data
    norm_objs = []
    for obj in objects:
        if isinstance(obj, dict):
            item = dict(obj)
            if "type" in item and item["type"] is not None:
                item["type"] = str(item["type"]).strip().lower()
            norm_objs.append(item)
        else:
            norm_objs.append(obj)
    out = dict(json_data)
    out["objects"] = norm_objs
    return out


def _is_fabric_v6(st_canvas_mod: Any) -> bool:
    ver = str(getattr(st_canvas_mod, "__version__", "") or "")
    parts = [int(p) for p in ver.split(".")[:2] if p.isdigit()]
    if len(parts) >= 2:
        return (parts[0], parts[1]) >= (0, 10)
    return hasattr(st_canvas_mod, "_REMOVED_DRAWING_MODES")


def _normalize_initial_drawing(initial_drawing: Optional[Dict[str, Any]], fabric_v6: bool) -> Optional[Dict[str, Any]]:
    if not isinstance(initial_drawing, dict):
        return initial_drawing
    objects = initial_drawing.get("objects")
    if not isinstance(objects, list):
        return initial_drawing
    type_map_v6 = {"rect": "Rect", "line": "Line", "circle": "Circle", "labeledrect": "LabeledRect"}
    norm_objs = []
    for obj in objects:
        if isinstance(obj, dict):
            item = dict(obj)
            t = str(item.get("type", "")).strip()
            if fabric_v6:
                item["type"] = type_map_v6.get(t.lower(), t)
            else:
                item["type"] = t.lower()
            norm_objs.append(item)
        else:
            norm_objs.append(obj)
    out = dict(initial_drawing)
    out["objects"] = norm_objs
    return out


def render_canvas(**kwargs: Any) -> Any:
    """Call `st_canvas`, filtering version-specific kwargs, adapting `initial_drawing` & `drawing_mode`
    across v0.9.x (Fabric v4/v5) and v0.13+ (Fabric v6), and normalizing returned JSON.
    """
    _ensure_legacy_patch()
    import streamlit_drawable_canvas as sdc
    from streamlit_drawable_canvas import st_canvas

    # Default to immediate realtime sync unless caller explicitly overrides
    kwargs.setdefault("update_streamlit", True)

    fabric_v6 = _is_fabric_v6(sdc)
    removed_modes = getattr(sdc, "_REMOVED_DRAWING_MODES", {})
    if kwargs.get("drawing_mode") in removed_modes:
        kwargs["drawing_mode"] = "rect"

    if kwargs.get("initial_drawing") is not None:
        kwargs["initial_drawing"] = _normalize_initial_drawing(kwargs["initial_drawing"], fabric_v6)

    sig = inspect.signature(st_canvas)
    accepted = set(sig.parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in accepted}
    result = st_canvas(**filtered)

    if result is not None and getattr(result, "json_data", None) is not None:
        try:
            result.json_data = normalize_canvas_json(result.json_data)
        except Exception:
            pass
    return result
