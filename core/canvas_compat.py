"""Compatibility wrapper for streamlit-drawable-canvas across v0.9.x and v0.13+ (Components v2)."""

from __future__ import annotations

import base64
import inspect
import io
from typing import Any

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


def render_canvas(**kwargs: Any) -> Any:
    """Call `st_canvas` filtering optional kwargs cleanly across library versions."""
    _ensure_legacy_patch()
    from streamlit_drawable_canvas import st_canvas

    sig = inspect.signature(st_canvas)
    accepted = set(sig.parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in accepted}
    return st_canvas(**filtered)
