"""Document I/O utilities for images (PNG/JPG/WEBP) and multi-page PDFs via PyMuPDF."""

from __future__ import annotations

import io
from typing import Dict

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]
from PIL import Image, ImageOps


def load_image_from_bytes(data: bytes) -> Image.Image:
    """Open an image from bytes, honoring EXIF orientation and converting to RGB."""
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        if img.mode == "RGBA":
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[3])
            return bg
        return img.convert("RGB")
    return img


def get_pdf_page_count(pdf_bytes: bytes) -> int:
    """Return number of pages in a PDF byte buffer."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        return len(doc)


def render_pdf_page(pdf_bytes: bytes, page_index: int, dpi: int = 200) -> Image.Image:
    """Render a 0-based PDF page to an RGB PIL Image at the requested DPI."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        page_index = max(0, min(page_index, len(doc) - 1))
        page = doc[page_index]
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)


def export_image_to_png_bytes(img: Image.Image) -> bytes:
    """Encode PIL Image as lossless PNG bytes (fast compress_level=1 for snappy UI)."""
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def export_image_to_single_page_pdf_bytes(img: Image.Image) -> bytes:
    """Wrap a single PIL Image into a crisp 1-page PDF matching its aspect ratio."""
    doc = fitz.open()
    # Map pixels at 150 DPI to PDF points (72 pt/inch) so page size feels natural
    w_pt = img.width * 72.0 / 150.0
    h_pt = img.height * 72.0 / 150.0
    page = doc.new_page(width=w_pt, height=h_pt)
    png_bytes = export_image_to_png_bytes(img)
    page.insert_image(fitz.Rect(0, 0, w_pt, h_pt), stream=png_bytes)
    out = doc.tobytes(deflate=True)
    doc.close()
    return out


def export_edited_pdf_bytes(
    original_pdf_bytes: bytes,
    edited_pages: Dict[int, Image.Image],
) -> bytes:
    """Rebuild original multi-page PDF replacing only edited pages with crisp PNG renders."""
    src_doc = fitz.open(stream=original_pdf_bytes, filetype="pdf")
    out_doc = fitz.open()
    try:
        for idx in range(len(src_doc)):
            if idx in edited_pages:
                orig_rect = src_doc[idx].rect
                new_page = out_doc.new_page(width=orig_rect.width, height=orig_rect.height)
                png_bytes = export_image_to_png_bytes(edited_pages[idx])
                new_page.insert_image(orig_rect, stream=png_bytes)
            else:
                out_doc.insert_pdf(src_doc, from_page=idx, to_page=idx)
        return out_doc.tobytes(deflate=True)
    finally:
        src_doc.close()
        out_doc.close()
