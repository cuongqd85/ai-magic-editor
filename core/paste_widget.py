"""Zero-dependency Clipboard Image Paste widget built on Streamlit Components v2 (`st.components.v2`).

Lets users press Ctrl+V (or click a Paste button / drag-and-drop) right inside the Command AI panel
to attach a stamp, signature, logo, or photo directly from their clipboard!
"""

from __future__ import annotations

import base64
import io
from typing import Optional

import streamlit as st
from PIL import Image

_PASTE_HTML = """
<div class="paste-zone" tabindex="0" id="pasteZone" title="Bấm vào đây rồi nhấn Ctrl+V để dán ảnh, hoặc kéo thả ảnh vào">
  <div class="paste-left">
    <span class="paste-icon">📋</span>
    <div class="paste-text">
      <div class="paste-title">Dán ảnh từ Clipboard (Ctrl+V)</div>
      <div class="paste-sub" id="pasteStatus">Bấm vào khung rồi nhấn Ctrl+V, kéo thả ảnh, hoặc bấm nút bên phải</div>
    </div>
  </div>
  <button type="button" class="paste-btn" id="pasteBtn">📥 Dán ảnh</button>
</div>
"""

_PASTE_CSS = """
.paste-zone {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 10px 12px;
  border-radius: 10px;
  border: 1.5px dashed rgba(124, 92, 255, 0.65);
  background: rgba(124, 92, 255, 0.08);
  color: #E2E8F0;
  font-family: system-ui, -apple-system, sans-serif;
  cursor: pointer;
  outline: none;
  transition: border-color 0.15s ease, background 0.15s ease;
}
.paste-zone:hover, .paste-zone:focus, .paste-zone.drag-over {
  border-color: #38BDF8;
  background: rgba(56, 189, 248, 0.14);
}
.paste-left {
  display: flex;
  align-items: center;
  gap: 9px;
  min-width: 0;
}
.paste-icon {
  font-size: 1.25rem;
  flex-shrink: 0;
}
.paste-title {
  font-size: 0.84rem;
  font-weight: 700;
  color: #F1F5F9;
}
.paste-sub {
  font-size: 0.74rem;
  color: #94A3B8;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.paste-btn {
  flex-shrink: 0;
  border: 1px solid rgba(124, 92, 255, 0.6);
  background: rgba(124, 92, 255, 0.25);
  color: #F8FAFC;
  border-radius: 7px;
  padding: 6px 11px;
  font-size: 0.78rem;
  font-weight: 600;
  cursor: pointer;
}
.paste-btn:hover {
  background: rgba(124, 92, 255, 0.45);
}
"""

_PASTE_JS = """
export default function(component) {
  const { setTriggerValue, parentElement } = component;
  const zone = parentElement.querySelector("#pasteZone");
  const btn = parentElement.querySelector("#pasteBtn");
  const status = parentElement.querySelector("#pasteStatus");

  if (!zone) return;

  function emitBlob(blob) {
    if (!blob) return;
    if (status) status.textContent = "⏳ Đang nhận ảnh vừa dán...";
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string" && reader.result.startsWith("data:image")) {
        if (status) status.textContent = "✅ Đã nhận ảnh từ Clipboard!";
        setTriggerValue("pasted_image", reader.result);
      }
    };
    reader.readAsDataURL(blob);
  }

  function handlePasteEvent(e) {
    const items = (e.clipboardData || window.clipboardData)?.items;
    if (!items) return;
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      if (it.type && it.type.indexOf("image") !== -1) {
        e.preventDefault();
        emitBlob(it.getAsFile());
        return;
      }
    }
  }

  zone.addEventListener("paste", handlePasteEvent);

  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("drag-over");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("drag-over");
    const files = e.dataTransfer?.files;
    if (files && files.length > 0 && files[0].type.startsWith("image/")) {
      emitBlob(files[0]);
    }
  });

  if (btn) {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      try {
        if (navigator.clipboard && navigator.clipboard.read) {
          const clipItems = await navigator.clipboard.read();
          for (const ci of clipItems) {
            const imgType = ci.types.find((t) => t.startsWith("image/"));
            if (imgType) {
              const blob = await ci.getType(imgType);
              emitBlob(blob);
              return;
            }
          }
          if (status) status.textContent = "⚠️ Clipboard chưa có ảnh. Hãy Copy ảnh trước rồi bấm lại.";
        } else {
          zone.focus();
          if (status) status.textContent = "👉 Hãy nhấn tổ hợp Ctrl+V ngay bây giờ!";
        }
      } catch (err) {
        zone.focus();
        if (status) status.textContent = "👉 Trình duyệt chặn nút đọc nhanh — hãy bấm khung và nhấn Ctrl+V!";
      }
    });
  }
}
"""

_CLIPBOARD_COMPONENT = None


def _get_clipboard_component():
    global _CLIPBOARD_COMPONENT
    if _CLIPBOARD_COMPONENT is not None:
        return _CLIPBOARD_COMPONENT
    if hasattr(st, "components") and hasattr(st.components, "v2") and hasattr(st.components.v2, "component"):
        _CLIPBOARD_COMPONENT = st.components.v2.component(
            "ai_magic_clipboard_paste",
            html=_PASTE_HTML,
            css=_PASTE_CSS,
            js=_PASTE_JS,
        )
    return _CLIPBOARD_COMPONENT


def render_clipboard_image_paste(key: str = "cmd_clipboard_paste") -> Optional[bytes]:
    """Render a Ctrl+V / Click-to-Paste / Drag-Drop image zone.
    Returns raw PNG/image bytes on the rerun triggered by a new paste; otherwise None.
    """
    comp = _get_clipboard_component()
    if comp is None:
        return None
    try:
        res = comp(key=key, on_pasted_image_change=lambda: None)
        data_url = getattr(res, "pasted_image", None)
        if not data_url and isinstance(res, dict):
            data_url = res.get("pasted_image")
        if isinstance(data_url, str) and data_url.startswith("data:image") and "," in data_url:
            _, b64_part = data_url.split(",", 1)
            raw = base64.b64decode(b64_part)
            # Validate image decodes cleanly
            Image.open(io.BytesIO(raw)).verify()
            return raw
    except Exception:
        return None
    return None
