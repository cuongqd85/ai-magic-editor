"""Cross-platform Vietnamese font resolver with PDF font-name parsing, metric-compatible
Linux fallbacks (Liberation / Carlito / Caladea), Windows system fonts, bundled Noto/Roboto,
and user-uploaded custom `.ttf`/`.otf` fonts (`custom_fonts/`).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import ImageFont

BASE_DIR = Path(__file__).resolve().parent.parent
BUNDLED_FONTS_DIR = BASE_DIR / "fonts"
CUSTOM_FONTS_DIR = BASE_DIR / "custom_fonts"
WIN_FONTS_DIR = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"

LINUX_FONT_DIRS = [
    Path("/usr/share/fonts/truetype/liberation"),
    Path("/usr/share/fonts/truetype/liberation2"),
    Path("/usr/share/fonts/truetype/crosextra"),
    Path("/usr/share/fonts/truetype/dejavu"),
    Path("/usr/share/fonts/truetype/noto"),
    Path("/usr/share/fonts/opentype/noto"),
    Path("/usr/share/fonts"),
]

# Each entry: display_name -> (regular, bold, italic, bold_italic)
WINDOWS_CATALOG: Dict[str, Tuple[str, str, str, str]] = {
    "Times New Roman (Serif)": ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"),
    "Arial (Sans-serif)": ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
    "Calibri (Sans-serif)": ("calibri.ttf", "calibrib.ttf", "calibrii.ttf", "calibriz.ttf"),
    "Cambria (Serif)": ("cambria.ttc", "cambriab.ttf", "cambriai.ttf", "cambriaz.ttf"),
    "Tahoma (Sans-serif)": ("tahoma.ttf", "tahomabd.ttf", "tahoma.ttf", "tahomabd.ttf"),
    "Segoe UI (Sans-serif)": ("segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf", "segoeuiz.ttf"),
    "Georgia (Serif)": ("georgia.ttf", "georgiab.ttf", "georgiai.ttf", "georgiaz.ttf"),
    "Verdana (Sans-serif)": ("verdana.ttf", "verdanab.ttf", "verdanai.ttf", "verdanaz.ttf"),
    "Consolas (Monospace)": ("consola.ttf", "consolab.ttf", "consolai.ttf", "consolaz.ttf"),
    "Courier New (Monospace)": ("cour.ttf", "courbd.ttf", "couri.ttf", "courbi.ttf"),
}

# Metric-compatible Linux equivalents for Times New Roman, Arial, Calibri, Cambria, Courier New
LINUX_METRIC_CATALOG: Dict[str, Tuple[str, str, str, str]] = {
    "Liberation Serif (≈ Times New Roman)": (
        "LiberationSerif-Regular.ttf",
        "LiberationSerif-Bold.ttf",
        "LiberationSerif-Italic.ttf",
        "LiberationSerif-BoldItalic.ttf",
    ),
    "Liberation Sans (≈ Arial)": (
        "LiberationSans-Regular.ttf",
        "LiberationSans-Bold.ttf",
        "LiberationSans-Italic.ttf",
        "LiberationSans-BoldItalic.ttf",
    ),
    "Carlito (≈ Calibri)": (
        "Carlito-Regular.ttf",
        "Carlito-Bold.ttf",
        "Carlito-Italic.ttf",
        "Carlito-BoldItalic.ttf",
    ),
    "Caladea (≈ Cambria)": (
        "Caladea-Regular.ttf",
        "Caladea-Bold.ttf",
        "Caladea-Italic.ttf",
        "Caladea-BoldItalic.ttf",
    ),
    "Liberation Mono (≈ Courier New)": (
        "LiberationMono-Regular.ttf",
        "LiberationMono-Bold.ttf",
        "LiberationMono-Italic.ttf",
        "LiberationMono-BoldItalic.ttf",
    ),
}

BUNDLED_CATALOG: Dict[str, Tuple[str, str, str, str]] = {
    "Noto Serif (Serif)": (
        "NotoSerif-Regular.ttf",
        "NotoSerif-Bold.ttf",
        "NotoSerif-Italic.ttf",
        "NotoSerif-BoldItalic.ttf",
    ),
    "Noto Sans (Sans-serif)": (
        "NotoSans-Regular.ttf",
        "NotoSans-Bold.ttf",
        "NotoSans-Italic.ttf",
        "NotoSans-BoldItalic.ttf",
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

LINUX_FALLBACK_CATALOG: Dict[str, Tuple[str, str, str, str]] = {
    "DejaVu Serif (Serif)": (
        "DejaVuSerif.ttf",
        "DejaVuSerif-Bold.ttf",
        "DejaVuSerif-Italic.ttf",
        "DejaVuSerif-BoldItalic.ttf",
    ),
    "DejaVu Sans (Sans-serif)": (
        "DejaVuSans.ttf",
        "DejaVuSans-Bold.ttf",
        "DejaVuSans-Oblique.ttf",
        "DejaVuSans-BoldOblique.ttf",
    ),
    "DejaVu Sans Mono (Monospace)": (
        "DejaVuSansMono.ttf",
        "DejaVuSansMono-Bold.ttf",
        "DejaVuSansMono-Oblique.ttf",
        "DejaVuSansMono-BoldOblique.ttf",
    ),
}


def ensure_custom_fonts_dir() -> Path:
    CUSTOM_FONTS_DIR.mkdir(parents=True, exist_ok=True)
    return CUSTOM_FONTS_DIR


def register_custom_font(filename: str, data: bytes) -> str:
    """Save a user-uploaded `.ttf` or `.otf` font into `custom_fonts/` and return display name."""
    ensure_custom_fonts_dir()
    ext = Path(filename).suffix.lower()
    if ext not in (".ttf", ".otf", ".ttc"):
        raise ValueError("Chỉ hỗ trợ file font .ttf, .otf hoặc .ttc.")
    stem = re.sub(r"[^\w\-\s]+", "", Path(filename).stem).strip() or "CustomFont"
    safe_name = re.sub(r"\s+", "_", stem)
    out_path = CUSTOM_FONTS_DIR / f"{safe_name}{ext}"
    out_path.write_bytes(data)
    # Validate font loads properly in Pillow
    try:
        ImageFont.truetype(str(out_path), size=16)
    except Exception as exc:
        out_path.unlink(missing_ok=True)
        raise ValueError(f"File font không hợp lệ hoặc bị hỏng: {exc}") from exc
    return f"{safe_name} (Custom)"


def _custom_font_map() -> Dict[str, Path]:
    if not CUSTOM_FONTS_DIR.exists():
        return {}
    mapping: Dict[str, Path] = {}
    for p in sorted(CUSTOM_FONTS_DIR.iterdir(), key=lambda x: x.name.lower()):
        if p.is_file() and p.suffix.lower() in (".ttf", ".otf", ".ttc"):
            mapping[f"{p.stem} (Custom)"] = p
    return mapping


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
    # 0. Custom user-uploaded fonts
    custom_map = _custom_font_map()
    if name in custom_map:
        return custom_map[name]

    idx = (1 if bold else 0) + (2 if italic else 0)

    if name in WINDOWS_CATALOG and WIN_FONTS_DIR.exists():
        files = WINDOWS_CATALOG[name]
        for fname in (files[idx], files[0]):
            p = WIN_FONTS_DIR / fname
            if p.exists():
                return p

    if name in LINUX_METRIC_CATALOG:
        files = LINUX_METRIC_CATALOG[name]
        for fname in (files[idx], files[0]):
            p = _find_in_linux_dirs(fname)
            if p is not None:
                return p

    if name in BUNDLED_CATALOG:
        files = BUNDLED_CATALOG[name]
        for fname in (files[idx], files[0]):
            p = BUNDLED_FONTS_DIR / fname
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
    """Return all available Vietnamese-safe fonts, prioritizing real document fonts
    (Custom -> Windows Times/Arial/Calibri -> Linux Liberation/Carlito -> Bundled Noto/Roboto).
    """
    found: List[str] = []

    # 1. User-uploaded custom fonts
    found.extend(_custom_font_map().keys())

    # 2. Windows native document fonts (exact match for VN Office/PDF docs)
    if WIN_FONTS_DIR.exists():
        for name, files in WINDOWS_CATALOG.items():
            if (WIN_FONTS_DIR / files[0]).exists():
                found.append(name)

    # 3. Metric-compatible Linux fonts (Times/Arial/Calibri/Cambria equivalents on Cloud)
    for name, files in LINUX_METRIC_CATALOG.items():
        if _find_in_linux_dirs(files[0]) is not None:
            found.append(name)

    # 4. Bundled cross-platform Vietnamese fonts
    for name, files in BUNDLED_CATALOG.items():
        if (BUNDLED_FONTS_DIR / files[0]).exists():
            found.append(name)

    # 5. Linux DejaVu fallback
    for name, files in LINUX_FALLBACK_CATALOG.items():
        if _find_in_linux_dirs(files[0]) is not None:
            found.append(name)

    return found or ["Noto Sans (Sans-serif)"]


def _pick_first_available(candidates: List[str], avail: List[str]) -> str:
    for c in candidates:
        if c in avail:
            return c
    return avail[0]


def strip_pdf_font_prefix(raw_name: str) -> str:
    """Strip PDF embedded subset prefix like `ABCDEF+TimesNewRomanPS-BoldMT` -> `TimesNewRomanPS-BoldMT`."""
    s = (raw_name or "").strip()
    if "+" in s:
        prefix, rest = s.split("+", 1)
        if len(prefix) == 6 and prefix.isalpha():
            return rest.strip()
    return s


def parse_pdf_font_info(raw_pdf_font: str, flags: int = 0) -> Tuple[str, bool, bool]:
    """Parse a raw PyMuPDF font name + span flags into `(mapped_font_name, bold, italic)`."""
    clean = strip_pdf_font_prefix(raw_pdf_font)
    low = clean.lower()

    # PyMuPDF flags: bit 1 (2) = italic, bit 4 (16) = bold
    is_bold = bool(flags & 16) or any(
        tok in low for tok in ("bold", "black", "heavy", "demi", "semibold", "semi-bold", "bd")
    )
    is_italic = bool(flags & 2) or any(tok in low for tok in ("italic", "oblique", "slant"))

    mapped = map_ai_family_to_font(clean)
    return mapped, is_bold, is_italic


def map_ai_family_to_font(family: str) -> str:
    """Map an AI-detected or PDF font name/category to the closest metric-matching available font."""
    clean = strip_pdf_font_prefix(family or "")
    norm = re.sub(r"[\-_,]+", " ", clean).strip().lower()
    avail = available_fonts()

    # Direct match against custom fonts first
    for name in avail:
        if name.endswith("(Custom)"):
            base = name.replace("(Custom)", "").strip().lower()
            if base and (base in norm or norm in base):
                return name

    # Specific Office / PDF document font families (metric-exact matching!)
    if any(k in norm for k in ("times", "timesnewroman", "tnr", "vni-times", "vntimes")):
        return _pick_first_available(
            ["Times New Roman (Serif)", "Liberation Serif (≈ Times New Roman)", "Noto Serif (Serif)", "DejaVu Serif (Serif)"],
            avail,
        )
    if any(k in norm for k in ("cambria", "caladea")):
        return _pick_first_available(
            ["Cambria (Serif)", "Caladea (≈ Cambria)", "Times New Roman (Serif)", "Noto Serif (Serif)"],
            avail,
        )
    if "georgia" in norm:
        return _pick_first_available(
            ["Georgia (Serif)", "Times New Roman (Serif)", "Liberation Serif (≈ Times New Roman)", "Noto Serif (Serif)"],
            avail,
        )
    if any(k in norm for k in ("calibri", "carlito")):
        return _pick_first_available(
            ["Calibri (Sans-serif)", "Carlito (≈ Calibri)", "Arial (Sans-serif)", "Noto Sans (Sans-serif)"],
            avail,
        )
    if any(k in norm for k in ("arial", "helvetica", "helv", "liberation sans")):
        return _pick_first_available(
            ["Arial (Sans-serif)", "Liberation Sans (≈ Arial)", "Noto Sans (Sans-serif)", "Roboto (Sans-serif)"],
            avail,
        )
    if "tahoma" in norm:
        return _pick_first_available(
            ["Tahoma (Sans-serif)", "Segoe UI (Sans-serif)", "Arial (Sans-serif)", "Noto Sans (Sans-serif)"],
            avail,
        )
    if "segoe" in norm:
        return _pick_first_available(
            ["Segoe UI (Sans-serif)", "Calibri (Sans-serif)", "Noto Sans (Sans-serif)", "Arial (Sans-serif)"],
            avail,
        )
    if "verdana" in norm:
        return _pick_first_available(
            ["Verdana (Sans-serif)", "Tahoma (Sans-serif)", "Arial (Sans-serif)", "Noto Sans (Sans-serif)"],
            avail,
        )
    if "roboto" in norm:
        return _pick_first_available(
            ["Roboto (Sans-serif)", "Noto Sans (Sans-serif)", "Arial (Sans-serif)"],
            avail,
        )
    if "noto serif" in norm or "notoserif" in norm:
        return _pick_first_available(
            ["Noto Serif (Serif)", "Times New Roman (Serif)", "Liberation Serif (≈ Times New Roman)"],
            avail,
        )
    if "noto sans mono" in norm or "notosansmono" in norm:
        return _pick_first_available(
            ["Noto Sans Mono (Monospace)", "Consolas (Monospace)", "Liberation Mono (≈ Courier New)"],
            avail,
        )
    if "noto sans" in norm or "notosans" in norm:
        return _pick_first_available(
            ["Noto Sans (Sans-serif)", "Arial (Sans-serif)", "Liberation Sans (≈ Arial)"],
            avail,
        )
    if "consola" in norm:
        return _pick_first_available(
            ["Consolas (Monospace)", "Noto Sans Mono (Monospace)", "Liberation Mono (≈ Courier New)"],
            avail,
        )
    if any(k in norm for k in ("courier", "mono", "code", "fixed")):
        return _pick_first_available(
            ["Courier New (Monospace)", "Liberation Mono (≈ Courier New)", "Noto Sans Mono (Monospace)", "Consolas (Monospace)"],
            avail,
        )

    # Generic categories — prioritize standard VN document fonts (Times New Roman / Arial) before Noto
    if norm in ("sans-serif", "sans serif", "sans"):
        return _pick_first_available(
            ["Arial (Sans-serif)", "Liberation Sans (≈ Arial)", "Noto Sans (Sans-serif)", "Roboto (Sans-serif)", "DejaVu Sans (Sans-serif)"],
            avail,
        )
    if norm == "serif" or ("serif" in norm and "sans" not in norm) or any(k in norm for k in ("garamond", "palatino", "book", "roman", "mincho")):
        return _pick_first_available(
            ["Times New Roman (Serif)", "Liberation Serif (≈ Times New Roman)", "Noto Serif (Serif)", "DejaVu Serif (Serif)"],
            avail,
        )

    # Direct substring fallback
    for name in avail:
        base_name = name.split("(")[0].strip().lower()
        if norm and base_name and (norm in base_name or base_name in norm):
            return name

    return _pick_first_available(
        ["Arial (Sans-serif)", "Liberation Sans (≈ Arial)", "Noto Sans (Sans-serif)", "Roboto (Sans-serif)"],
        avail,
    )


def resolve_font_path(font_name: str, bold: bool = False, italic: bool = False) -> Optional[Path]:
    """Resolve the best matching .ttf/.ttc/.otf file path for the requested font and style."""
    p = _resolve_from_catalog(font_name, bold=bold, italic=italic)
    if p is not None:
        return p

    # Guaranteed fallbacks
    for fallback_name in (
        "Arial (Sans-serif)",
        "Liberation Sans (≈ Arial)",
        "Noto Sans (Sans-serif)",
        "Times New Roman (Serif)",
        "Liberation Serif (≈ Times New Roman)",
        "Noto Serif (Serif)",
        "Roboto (Sans-serif)",
        "DejaVu Sans (Sans-serif)",
    ):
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
