"""Cross-platform configuration & multi-key API secret loader (Cloud st.secrets + Local JSON).

Supports both new Google AI Studio `AQ.*` keys and classic `AIza*` keys with zero prefix
filtering, plus automatic multi-key fallback lists (`GEMINI_API_KEYS = ["key1", "key2"]`).

Priority order:
1. Streamlit Secrets (`st.secrets`, e.g., Streamlit Community Cloud)
2. Environment variables (`GEMINI_API_KEYS`, `GEMINI_API_KEY`, `REPLICATE_API_KEY`, ...)
3. Local persistent file `config.local.json` (Windows/local desktop)
4. Built-in defaults
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = BASE_DIR / "config.local.json"

DEFAULT_CONFIG: Dict[str, Any] = {
    "gemini_api_keys": [],
    "gemini_api_key": "",
    "replicate_api_key": "",
    "gemini_vision_model": "gemini-3.5-flash",
    "gemini_image_model": "gemini-3.1-flash-image",
    "replicate_inpaint_model": "allenhooo/lama",
    "replicate_rembg_model": "lucataco/remove-bg",
    "pdf_dpi": 200,
}

_SCALAR_SECRET_ALIASES: Dict[str, Tuple[str, ...]] = {
    "replicate_api_key": ("REPLICATE_API_KEY", "replicate_api_key"),
    "gemini_vision_model": ("GEMINI_VISION_MODEL", "gemini_vision_model"),
    "gemini_image_model": ("GEMINI_IMAGE_MODEL", "gemini_image_model"),
    "replicate_inpaint_model": ("REPLICATE_INPAINT_MODEL", "replicate_inpaint_model"),
    "replicate_rembg_model": ("REPLICATE_REMBG_MODEL", "replicate_rembg_model"),
}


def normalize_key_list(raw: Any) -> List[str]:
    """Normalize any key input (list, tuple, comma/newline string) into deduplicated key list.

    Accepts any key format (`AQ.*`, `AIza*`, etc.) without prefix restrictions.
    """
    items: List[str] = []
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = re.split(r"[\r\n,;]+", raw)
        items.extend(p.strip() for p in parts if p.strip())
    elif isinstance(raw, Sequence):
        for entry in raw:
            if entry is None:
                continue
            s = str(entry).strip()
            if s:
                items.append(s)
    else:
        s = str(raw).strip()
        if s:
            items.append(s)

    seen = set()
    deduped: List[str] = []
    for k in items:
        if k not in seen:
            seen.add(k)
            deduped.append(k)
    return deduped


def mask_api_key(key: str) -> str:
    """Return a safe redacted preview of an API key for logs/UI (e.g. 'AQ.Ab8R...Anw')."""
    k = (key or "").strip()
    if len(k) <= 10:
        return "***" if k else ""
    return f"{k[:7]}...{k[-4:]}"


def _extract_gemini_keys_from_mapping(mapping: Any) -> List[str]:
    """Extract Gemini API keys from a dict-like mapping (st.secrets / JSON / section)."""
    found: List[str] = []
    if mapping is None:
        return found

    def _safe_get(obj: Any, key_name: str) -> Any:
        try:
            if key_name in obj:
                return obj[key_name]
        except Exception:
            pass
        return None

    for list_alias in ("GEMINI_API_KEYS", "gemini_api_keys"):
        val = _safe_get(mapping, list_alias)
        if val is not None:
            found.extend(normalize_key_list(val))

    for single_alias in (
        "GEMINI_API_KEY",
        "gemini_api_key",
        "GEMINI_API_KEY_1",
        "gemini_api_key_1",
        "GEMINI_API_KEY_2",
        "gemini_api_key_2",
        "GEMINI_API_KEY_BACKUP",
        "gemini_api_key_backup",
    ):
        val = _safe_get(mapping, single_alias)
        if val is not None:
            found.extend(normalize_key_list(val))

    return normalize_key_list(found)


def _read_gemini_keys_from_st_secrets() -> List[str]:
    try:
        import streamlit as st

        secrets = st.secrets
        keys = _extract_gemini_keys_from_mapping(secrets)
        for section in ("api_keys", "ai", "general"):
            if section in secrets:
                keys.extend(_extract_gemini_keys_from_mapping(secrets[section]))
        return normalize_key_list(keys)
    except Exception:
        return []


def _read_gemini_keys_from_env() -> List[str]:
    return _extract_gemini_keys_from_mapping(os.environ)


def _read_scalar_from_st_secrets(key: str) -> str:
    aliases = _SCALAR_SECRET_ALIASES.get(key, (key, key.upper()))
    try:
        import streamlit as st

        secrets = st.secrets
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


def _read_scalar_from_env(key: str) -> str:
    for alias in _SCALAR_SECRET_ALIASES.get(key, (key.upper(),)):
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
    """Load merged config and track API key sources ('secrets'|'env'|'local'|'none')."""
    cfg = dict(DEFAULT_CONFIG)
    sources: Dict[str, str] = {
        "gemini_api_keys": "none",
        "gemini_api_key": "none",
        "replicate_api_key": "none",
    }

    # Layer 1 (lowest priority): local config.local.json
    local_data = _read_local_json()
    local_gemini_keys = _extract_gemini_keys_from_mapping(local_data)
    if local_gemini_keys:
        cfg["gemini_api_keys"] = local_gemini_keys
        cfg["gemini_api_key"] = local_gemini_keys[0]
        sources["gemini_api_keys"] = "local"
        sources["gemini_api_key"] = "local"

    for k, v in local_data.items():
        if k in cfg and k not in ("gemini_api_keys", "gemini_api_key") and v not in (None, ""):
            cfg[k] = v
            if k in sources and str(v).strip():
                sources[k] = "local"

    # Layer 2: environment variables
    env_gemini_keys = _read_gemini_keys_from_env()
    if env_gemini_keys:
        cfg["gemini_api_keys"] = env_gemini_keys
        cfg["gemini_api_key"] = env_gemini_keys[0]
        sources["gemini_api_keys"] = "env"
        sources["gemini_api_key"] = "env"

    for k in _SCALAR_SECRET_ALIASES:
        env_val = _read_scalar_from_env(k)
        if env_val:
            cfg[k] = env_val
            if k in sources:
                sources[k] = "env"

    # Layer 3 (highest priority): Streamlit Cloud st.secrets
    sec_gemini_keys = _read_gemini_keys_from_st_secrets()
    if sec_gemini_keys:
        cfg["gemini_api_keys"] = sec_gemini_keys
        cfg["gemini_api_key"] = sec_gemini_keys[0]
        sources["gemini_api_keys"] = "secrets"
        sources["gemini_api_key"] = "secrets"

    for k in _SCALAR_SECRET_ALIASES:
        sec_val = _read_scalar_from_st_secrets(k)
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
    """Persist configuration locally to `config.local.json` when writable."""
    merged = dict(DEFAULT_CONFIG)
    merged.update(cfg)
    keys = normalize_key_list(merged.get("gemini_api_keys") or merged.get("gemini_api_key"))
    merged["gemini_api_keys"] = keys
    merged["gemini_api_key"] = keys[0] if keys else ""
    try:
        CONFIG_FILE.write_text(
            json.dumps(merged, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return True, f"Đã lưu cấu hình ({len(keys)} Gemini Key) vào máy cục bộ (`config.local.json`)."
    except OSError:
        return (
            False,
            "Đã áp dụng Key cho phiên hiện tại. Trên Streamlit Cloud, hãy lưu cố định trong App Settings → Secrets.",
        )


def clear_keys() -> Dict[str, Any]:
    """Clear API keys stored in `config.local.json` while keeping non-secret preferences."""
    local_data = _read_local_json()
    local_data["gemini_api_keys"] = []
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
