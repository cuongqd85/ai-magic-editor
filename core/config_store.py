"""Cross-platform configuration & multi-provider API secret loader (Cloud st.secrets + Local JSON).

Supports ALL providers simultaneously with both automatic failover AND direct user selection:
1. Gemini API multi-key + multi-model failover (`GEMINI_API_KEYS`)
2. GitHub Models Free (`GITHUB_MODELS_KEY` -> `models.github.ai/inference`, e.g. `openai/gpt-4o`)
3. OpenRouter Free (`OPENROUTER_API_KEY` -> `openrouter.ai/api/v1`, e.g. `qwen/qwen2.5-vl-72b-instruct:free`)
4. Groq / Custom OpenAI-compatible Vision (`GROQ_API_KEY` / `BACKUP_VISION_API_KEY`)
5. Cloudflare Workers AI Free Inpainting (`CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`)
6. Replicate API (optional)
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = BASE_DIR / "config.local.json"

GITHUB_MODELS_BASE_URL = "https://models.github.ai/inference"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

GITHUB_VISION_MODELS: List[str] = [
    "openai/gpt-4o",
    "openai/gpt-4.1",
    "openai/gpt-4o-mini",
    "meta/llama-4-scout-17b-16e-instruct",
    "meta/llama-4-maverick-17b-128e-instruct-fp8",
]

OPENROUTER_VISION_MODELS: List[str] = [
    "qwen/qwen2.5-vl-72b-instruct:free",
    "qwen/qwen2.5-vl-32b-instruct:free",
    "mistralai/mistral-small-3.1-24b-instruct:free",
    "google/gemma-3-27b-it:free",
    "openrouter/free",
]

GROQ_VISION_MODELS: List[str] = [
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
]

DEFAULT_CONFIG: Dict[str, Any] = {
    # 1. Gemini ("auto" = tự động quét & ưu tiên model mới nhất còn hỗ trợ từ API)
    "gemini_api_keys": [],
    "gemini_api_key": "",
    "gemini_vision_model": "auto",
    "gemini_image_model": "auto",
    # 2. GitHub Models (Free GPT-4o / GPT-4.1 / Llama-4)
    "github_models_key": "",
    "github_models_model": "openai/gpt-4o",
    # 3. OpenRouter (Free Qwen-VL / Mistral / Gemma)
    "openrouter_api_key": "",
    "openrouter_model": "qwen/qwen2.5-vl-72b-instruct:free",
    # 4. Groq / Custom OpenAI-compatible (optional 4th provider)
    "groq_api_key": "",
    "groq_model": "meta-llama/llama-4-scout-17b-16e-instruct",
    "custom_vision_api_key": "",
    "custom_vision_base_url": "",
    "custom_vision_model": "",
    # Provider selection mode: "auto" | "gemini" | "github" | "openrouter" | "groq" | "custom"
    "vision_provider_mode": "auto",
    # 5. Cloudflare Workers AI (Free daily neurons for Inpainting)
    "cloudflare_account_id": "",
    "cloudflare_api_token": "",
    # 6. Replicate
    "replicate_api_key": "",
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
    "vision_provider_mode": ("VISION_PROVIDER_MODE", "vision_provider_mode"),
    "github_models_key": ("GITHUB_MODELS_KEY", "GITHUB_TOKEN", "github_models_key"),
    "github_models_model": ("GITHUB_MODELS_MODEL", "github_models_model"),
    "openrouter_api_key": ("OPENROUTER_API_KEY", "openrouter_api_key"),
    "openrouter_model": ("OPENROUTER_MODEL", "openrouter_model"),
    "groq_api_key": ("GROQ_API_KEY", "groq_api_key"),
    "groq_model": ("GROQ_MODEL", "groq_model"),
    "custom_vision_api_key": ("CUSTOM_VISION_API_KEY", "BACKUP_VISION_API_KEY", "custom_vision_api_key"),
    "custom_vision_base_url": ("CUSTOM_VISION_BASE_URL", "BACKUP_VISION_BASE_URL", "custom_vision_base_url"),
    "custom_vision_model": ("CUSTOM_VISION_MODEL", "BACKUP_VISION_MODEL", "custom_vision_model"),
    "cloudflare_account_id": ("CLOUDFLARE_ACCOUNT_ID", "cloudflare_account_id"),
    "cloudflare_api_token": ("CLOUDFLARE_API_TOKEN", "cloudflare_api_token"),
}


def normalize_key_list(raw: Any) -> List[str]:
    """Normalize any key input (list, tuple, comma/newline string) into deduplicated key list."""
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
    """Return a safe redacted preview of an API key for logs/UI."""
    k = (key or "").strip()
    if len(k) <= 10:
        return "***" if k else ""
    return f"{k[:7]}...{k[-4:]}"


def _extract_gemini_keys_from_mapping(mapping: Any) -> List[str]:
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
        "github_models_key": "none",
        "openrouter_api_key": "none",
        "groq_api_key": "none",
        "custom_vision_api_key": "none",
        "cloudflare_api_token": "none",
        "replicate_api_key": "none",
    }

    # Layer 1: local config.local.json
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

    # Normalize legacy vision_provider_mode values cleanly
    if cfg.get("vision_provider_mode") not in ("auto", "gemini", "github", "openrouter", "groq", "custom"):
        cfg["vision_provider_mode"] = "auto"

    return cfg, sources


def load_config() -> Dict[str, Any]:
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
        return True, f"Đã lưu cấu hình ({len(keys)} Gemini Key + các Key dự phòng) vào `config.local.json`."
    except OSError:
        return (
            False,
            "Đã áp dụng Key cho phiên hiện tại. Trên Streamlit Cloud, hãy lưu cố định trong App Settings → Secrets.",
        )


def clear_keys() -> Dict[str, Any]:
    """Clear API keys stored in `config.local.json` while keeping non-secret preferences."""
    local_data = _read_local_json()
    for secret_k in (
        "gemini_api_keys",
        "gemini_api_key",
        "github_models_key",
        "openrouter_api_key",
        "groq_api_key",
        "custom_vision_api_key",
        "cloudflare_api_token",
        "replicate_api_key",
    ):
        local_data[secret_k] = [] if secret_k == "gemini_api_keys" else ""
    try:
        if CONFIG_FILE.exists():
            CONFIG_FILE.write_text(
                json.dumps(local_data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
    except OSError:
        pass
    return load_config()
