"""Reusable Assets Library (`saved_assets/`) for stamps, signatures, and logos."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional

from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "saved_assets"


def ensure_assets_dir() -> Path:
    """Create `saved_assets/` if it does not exist yet."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    return ASSETS_DIR


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^\w\-\s\u00C0-\u1EF9]+", "", (name or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("_")
    return cleaned or "mau_khong_ten"


def list_saved_assets() -> List[str]:
    """Return sorted list of saved asset display names (without .png extension)."""
    ensure_assets_dir()
    names = []
    for p in sorted(ASSETS_DIR.glob("*.png"), key=lambda x: x.name.lower()):
        names.append(p.stem)
    return names


def save_asset(name: str, img: Image.Image) -> str:
    """Save an RGBA PIL image into `saved_assets/<safe_name>.png` and return its stem."""
    ensure_assets_dir()
    stem = _sanitize_name(name)
    out_path = ASSETS_DIR / f"{stem}.png"
    img.convert("RGBA").save(out_path, format="PNG", optimize=True)
    return stem


def load_asset(name: str) -> Optional[Image.Image]:
    """Load a saved RGBA asset by its stem name."""
    ensure_assets_dir()
    p = ASSETS_DIR / f"{name}.png"
    if not p.exists():
        return None
    return Image.open(p).convert("RGBA")


def delete_asset(name: str) -> bool:
    """Delete a saved asset from `saved_assets/`."""
    ensure_assets_dir()
    p = ASSETS_DIR / f"{name}.png"
    if p.exists():
        p.unlink()
        return True
    return False
