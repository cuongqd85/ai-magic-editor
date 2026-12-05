"""Cross-platform configuration & secure API key loader (Cloud st.secrets + Local JSON).

Priority order for each key:
1. Streamlit Secrets (`st.secrets`, e.g., Streamlit Community Cloud)
2. Environment variables (`GEMINI_API_KEY`, `REPLICATE_API_KEY`, etc.)
3. Local persistent file `config.local.json` (Windows/local desktop)
4. Built-in defaults
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = BASE_DIR / "config.local.json"

DEFAULT_CONFIG: Dict[str, Any] = {
    "gemini_api_key": "",
    "replicate_api_key": "",
    "gemini_vision_model": "gemini-2.5-flash",
    "gemini_image_model": "gemini-2.5-flash-image",
    "replicate_inpaint_model": "allenhooo/lama",
    "replicate_rembg_model": "lucataco/remove-bg",
    "pdf_dpi": 200,
}

# Mapping from config key -> possible key names in st.secrets and os.environ
_SECRET_ALIASES: Dict[str, Tuple[str, ...]] = {
    "gemini_api_key": ("GEMINI_API_KEY", "gemini_api_key"),
    "replicate_api_key": ("REPLICATE_API_KEY", "replicate_api_key"),
    "gemini_vision_model": ("GEMINI_VISION_MODEL", "gemini_vision_model"),
    "gemini_image_model": ("GEMINI_IMAGE_MODEL", "gemini_image_model"),
    "replicate_inpaint_model": ("REPLICATE_INPAINT_MODEL", "replicate_inpaint_model"),
    "replicate_rembg_model": ("REPLICATE_REMBG_MODEL", "replicate_rembg_model"),
}


def _read_from_st_secrets(key: str) -> str:
    """Safely look up a key in Streamlit `st.secrets` (supports flat or `[api_keys]`/`[ai]` sections)."""
    aliases = _SECRET_ALIASES.get(key, (key, key.upper()))
    try:
        import streamlit as st

        secrets = st.secrets
        # Trigger safe probe so missing secrets.toml doesn't blow up
        for alias in aliases:
            if alias in secrets:
                val = str(secrets[alias]).strip()
                if val:
                    return val
        for section in ("api_keys", "ai", "general"):
            if section in secrets:
                sub = secrets[section]
                for alias in aliases:
                    if alias in sub:
                        val = str(sub[alias]).strip()
                        if val:
                            return val
    except Exception:
        return ""
    return ""


def _read_from_env(key: str) -> str:
    """Look up a key from process environment variables."""
    for alias in _SECRET_ALIASES.get(key, (key.upper(),)):
        val = os.environ.get(alias, "").strip()
        if val:
            return val
    return ""


def _read_local_json() -> Dict[str, Any]:
    if not CONFIG_FILE.exists():
        return {}
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def is_cloud_environment() -> bool:
    """Heuristic check for Streamlit Community Cloud / hosted Linux container."""
    if os.environ.get("STREAMLIT_SHARING_MODE") or os.environ.get("STREAMLIT_CLOUD"):
        return True
    if Path("/mount/src").exists():
        return True
    return False


def load_config_with_sources() -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Load merged config and track where each API key originated ('secrets'|'env'|'local'|'none')."""
    cfg = dict(DEFAULT_CONFIG)
    sources: Dict[str, str] = {
        "gemini_api_key": "none",
        "replicate_api_key": "none",
    }

    # Layer 1 (lowest priority): local config.local.json
    local_data = _read_local_json()
    for k, v in local_data.items():
        if k in cfg and v not in (None, ""):
            cfg[k] = v
            if k in sources and str(v).strip():
                sources[k] = "local"

    # Layer 2: environment variables
    for k in _SECRET_ALIASES:
        env_val = _read_from_env(k)
        if env_val:
            cfg[k] = env_val
            if k in sources:
                sources[k] = "env"

    # Layer 3 (highest priority): Streamlit Cloud st.secrets
    for k in _SECRET_ALIASES:
        sec_val = _read_from_st_secrets(k)
        if sec_val:
            cfg[k] = sec_val
            if k in sources:
                sources[k] = "secrets"

    return cfg, sources


def load_config() -> Dict[str, Any]:
    """Load effective configuration merged across st.secrets, env vars, and local JSON."""
    cfg, _ = load_config_with_sources()
    return cfg


def save_config(cfg: Dict[str, Any]) -> Tuple[bool, str]:
    """Persist configuration locally to `config.local.json` when writable.

    Returns (saved_to_disk, human_message).
    """
    merged = dict(DEFAULT_CONFIG)
    merged.update(cfg)
    try:
        CONFIG_FILE.write_text(
            json.dumps(merged, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return True, "Đã lưu cấu hình vào máy cục bộ (`config.local.json`)."
    except OSError:
        return (
            False,
            "Đã áp dụng Key cho phiên làm việc hiện tại. Trên Streamlit Cloud, hãy lưu cố định trong mục App Settings → Secrets.",
        )


def clear_keys() -> Dict[str, Any]:
    """Clear API keys stored in `config.local.json` while keeping non-secret preferences."""
    local_data = _read_local_json()
    local_data["gemini_api_key"] = ""
    local_data["replicate_api_key"] = ""
    try:
        if CONFIG_FILE.exists():
            CONFIG_FILE.write_text(
                json.dumps(local_data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
    except OSError:
        pass
    return load_config()
