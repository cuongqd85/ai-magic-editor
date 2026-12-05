"""Cross-platform Vietnamese font resolver (Bundled fonts/ first -> OS system fonts fallback).

Prioritizes TrueType fonts bundled inside `<project>/fonts/` so Vietnamese diacritics
render identically on both Linux (Streamlit Community Cloud) and Windows (local).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import ImageFont

BASE_DIR = Path(__file__).resolve().parent.parent
BUNDLED_FONTS_DIR = BASE_DIR / "fonts"
WIN_FONTS_DIR = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
LINUX_FONT_DIRS = [
    Path("/usr/share/fonts/truetype/dejavu"),
    Path("/usr/share/fonts/truetype/liberation"),
    Path("/usr/share/fonts/truetype/noto"),
    Path("/usr/share/fonts"),
]

# Each entry: display_name -> (regular, bold, italic, bold_italic)
BUNDLED_CATALOG: Dict[str, Tuple[str, str, str, str]] = {
    "Noto Sans (Sans-serif)": (
        "NotoSans-Regular.ttf",
        "NotoSans-Bold.ttf",
        "NotoSans-Italic.ttf",
        "NotoSans-BoldItalic.ttf",
    ),
    "Noto Serif (Serif)": (
        "NotoSerif-Regular.ttf",
        "NotoSerif-Bold.ttf",
        "NotoSerif-Italic.ttf",
        "NotoSerif-BoldItalic.ttf",
    ),
    "Roboto (Sans-serif)": (
        "Roboto-Regular.ttf",
        "Roboto-Bold.ttf",
        "Roboto-Italic.ttf",
        "Roboto-BoldItalic.ttf",
    ),
    "Noto Sans Mono (Monospace)": (
        "NotoSansMono-Regular.ttf",
        "NotoSansMono-Bold.ttf",
        "NotoSansMono-Regular.ttf",
        "NotoSansMono-Bold.ttf",
    ),
}

WINDOWS_CATALOG: Dict[str, Tuple[str, str, str, str]] = {
    "Arial (Sans-serif)": ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
    "Times New Roman (Serif)": ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"),
    "Segoe UI (Sans-serif)": ("segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf", "segoeuiz.ttf"),
    "Calibri (Sans-serif)": ("calibri.ttf", "calibrib.ttf", "calibrii.ttf", "calibriz.ttf"),
    "Tahoma (Sans-serif)": ("tahoma.ttf", "tahomabd.ttf", "tahoma.ttf", "tahomabd.ttf"),
    "Cambria (Serif)": ("cambria.ttc", "cambriab.ttf", "cambriai.ttf", "cambriaz.ttf"),
    "Georgia (Serif)": ("georgia.ttf", "georgiab.ttf", "georgiai.ttf", "georgiaz.ttf"),
    "Verdana (Sans-serif)": ("verdana.ttf", "verdanab.ttf", "verdanai.ttf", "verdanaz.ttf"),
    "Consolas (Monospace)": ("consola.ttf", "consolab.ttf", "consolai.ttf", "consolaz.ttf"),
    "Courier New (Monospace)": ("cour.ttf", "courbd.ttf", "couri.ttf", "courbi.ttf"),
}

LINUX_FALLBACK_CATALOG: Dict[str, Tuple[str, str, str, str]] = {
    "DejaVu Sans (Sans-serif)": (
        "DejaVuSans.ttf",
        "DejaVuSans-Bold.ttf",
        "DejaVuSans-Oblique.ttf",
        "DejaVuSans-BoldOblique.ttf",
    ),
    "DejaVu Serif (Serif)": (
        "DejaVuSerif.ttf",
        "DejaVuSerif-Bold.ttf",
        "DejaVuSerif-Italic.ttf",
        "DejaVuSerif-BoldItalic.ttf",
    ),
    "DejaVu Sans Mono (Monospace)": (
        "DejaVuSansMono.ttf",
        "DejaVuSansMono-Bold.ttf",
        "DejaVuSansMono-Oblique.ttf",
        "DejaVuSansMono-BoldOblique.ttf",
    ),
}


def _find_in_linux_dirs(filename: str) -> Optional[Path]:
    for d in LINUX_FONT_DIRS:
        if not d.exists():
            continue
        direct = d / filename
        if direct.exists():
            return direct
    return None


def _resolve_from_catalog(
    name: str,
    bold: bool = False,
    italic: bool = False,
) -> Optional[Path]:
    idx = (1 if bold else 0) + (2 if italic else 0)

    if name in BUNDLED_CATALOG:
        files = BUNDLED_CATALOG[name]
        for fname in (files[idx], files[0]):
            p = BUNDLED_FONTS_DIR / fname
            if p.exists():
                return p

    if name in WINDOWS_CATALOG and WIN_FONTS_DIR.exists():
        files = WINDOWS_CATALOG[name]
        for fname in (files[idx], files[0]):
            p = WIN_FONTS_DIR / fname
            if p.exists():
                return p

    if name in LINUX_FALLBACK_CATALOG:
        files = LINUX_FALLBACK_CATALOG[name]
        for fname in (files[idx], files[0]):
            p = _find_in_linux_dirs(fname)
            if p is not None:
                return p

    return None


def available_fonts() -> List[str]:
    """Return all available fonts on this machine, prioritizing bundled `fonts/` first."""
    found: List[str] = []

    # 1. Bundled Vietnamese-safe fonts (always preferred & identical on Cloud + Local)
    for name, files in BUNDLED_CATALOG.items():
        if (BUNDLED_FONTS_DIR / files[0]).exists():
            found.append(name)

    # 2. Windows system fonts (when running locally on Windows)
    if WIN_FONTS_DIR.exists():
        for name, files in WINDOWS_CATALOG.items():
            if (WIN_FONTS_DIR / files[0]).exists():
                found.append(name)

    # 3. Linux system fonts (fallback if bundled fonts were missing on Linux)
    for name, files in LINUX_FALLBACK_CATALOG.items():
        if _find_in_linux_dirs(files[0]) is not None:
            found.append(name)

    return found or ["Noto Sans (Sans-serif)"]


def _pick_first_available(candidates: List[str], avail: List[str]) -> str:
    for c in candidates:
        if c in avail:
            return c
    return avail[0]


def map_ai_family_to_font(family: str) -> str:
    """Map AI-detected font family name or category to the best available Vietnamese font."""
    norm = (family or "").strip().lower()
    avail = available_fonts()

    # Exact generic category checks first (avoids 'serif' matching 'sans-serif')
    if norm in ("sans-serif", "sans serif", "sans"):
        return _pick_first_available(
            ["Noto Sans (Sans-serif)", "Roboto (Sans-serif)", "Arial (Sans-serif)", "DejaVu Sans (Sans-serif)"],
            avail,
        )
    if norm == "serif":
        return _pick_first_available(
            ["Noto Serif (Serif)", "Times New Roman (Serif)", "DejaVu Serif (Serif)"],
            avail,
        )
    if norm in ("monospace", "mono"):
        return _pick_first_available(
            ["Noto Sans Mono (Monospace)", "Consolas (Monospace)", "DejaVu Sans Mono (Monospace)"],
            avail,
        )

    # Direct font name match against installed/bundled fonts
    for name in avail:
        base_name = name.split("(")[0].strip().lower()
        if norm and (norm in base_name or base_name in norm):
            return name

    # Cross-platform aliases (e.g., Gemini says "Times New Roman" on Linux -> Noto Serif)
    if any(k in norm for k in ("times", "georgia", "cambria", "garamond", "serif")) and "sans" not in norm:
        return _pick_first_available(
            ["Times New Roman (Serif)", "Noto Serif (Serif)", "DejaVu Serif (Serif)"],
            avail,
        )
    if any(k in norm for k in ("mono", "courier", "consola", "code")):
        return _pick_first_available(
            ["Noto Sans Mono (Monospace)", "Consolas (Monospace)", "DejaVu Sans Mono (Monospace)"],
            avail,
        )
    return _pick_first_available(
        ["Noto Sans (Sans-serif)", "Roboto (Sans-serif)", "Arial (Sans-serif)", "DejaVu Sans (Sans-serif)"],
        avail,
    )


def resolve_font_path(font_name: str, bold: bool = False, italic: bool = False) -> Optional[Path]:
    """Resolve the best matching .ttf/.ttc file path for the requested font and style."""
    p = _resolve_from_catalog(font_name, bold=bold, italic=italic)
    if p is not None:
        return p

    # Guaranteed bundled fallback
    for fallback_name in ("Noto Sans (Sans-serif)", "Roboto (Sans-serif)", "Noto Serif (Serif)"):
        p = _resolve_from_catalog(fallback_name, bold=bold, italic=italic)
        if p is not None:
            return p

    # OS fallbacks
    for fallback_name in ("Arial (Sans-serif)", "DejaVu Sans (Sans-serif)"):
        p = _resolve_from_catalog(fallback_name, bold=bold, italic=italic)
        if p is not None:
            return p

    return None


def load_pil_font(
    font_name: str,
    size_px: int,
    bold: bool = False,
    italic: bool = False,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a PIL TrueType font with full Vietnamese Unicode glyph support."""
    size_px = max(6, int(round(size_px)))
    path = resolve_font_path(font_name, bold=bold, italic=italic)
    if path is not None:
        try:
            return ImageFont.truetype(str(path), size=size_px)
        except Exception:
            pass
    return ImageFont.load_default()
