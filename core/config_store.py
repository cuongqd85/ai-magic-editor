"""Cross-platform configuration & multi-provider API secret loader (Cloud st.secrets + Local JSON).

Supports:
- Gemini API multi-key failover (`GEMINI_API_KEYS`, supporting both `AQ.*` and `AIza*` keys)
- Free OpenAI-compatible Vision backup providers:
  - GitHub Models (`models.github.ai/inference`, e.g. `openai/gpt-4o`)
  - OpenRouter (`openrouter.ai/api/v1`, e.g. `qwen/qwen2.5-vl-72b-instruct:free`)
  - Groq (`api.groq.com/openai/v1`, e.g. `meta-llama/llama-4-scout-17b-16e-instruct`)
  - Custom OpenAI-compatible endpoint
- Cloudflare Workers AI (10,000 free neurons/day for Stable Diffusion Inpainting)
- Replicate API (optional)
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = BASE_DIR / "config.local.json"

BACKUP_VISION_PRESETS: Dict[str, Dict[str, str]] = {
    "GitHub Models (GPT-4o / Llama-4 Free)": {
        "key": "github_models",
        "base_url": "https://models.github.ai/inference",
        "default_model": "openai/gpt-4o",
        "placeholder": "ghp_... hoặc github_pat_...",
        "help": "Dùng Personal Access Token của chính tài khoản GitHub (miễn phí ~50–150 req/ngày, cực ổn định).",
    },
    "OpenRouter (Qwen-VL / Mistral Free)": {
        "key": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "qwen/qwen2.5-vl-72b-instruct:free",
        "placeholder": "sk-or-v1-...",
        "help": "Miễn phí ~50 req/ngày không cần thẻ; Qwen-VL đọc tiếng Việt & định vị tọa độ rất chuẩn.",
    },
    "Groq (Llama-4 Vision Siêu nhanh Free)": {
        "key": "groq",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "placeholder": "gsk_...",
        "help": "Miễn phí ~1.000 req/ngày, phản hồi dưới 1 giây.",
    },
    "Tùy chỉnh (OpenAI-compatible API)": {
        "key": "custom",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "placeholder": "sk-...",
        "help": "Bất kỳ endpoint chuẩn OpenAI `/chat/completions` nào có hỗ trợ Vision.",
    },
}

DEFAULT_CONFIG: Dict[str, Any] = {
    "gemini_api_keys": [],
    "gemini_api_key": "",
    "replicate_api_key": "",
    "gemini_vision_model": "gemini-2.5-flash",
    "gemini_image_model": "gemini-2.5-flash-image",
    "replicate_inpaint_model": "allenhooo/lama",
    "replicate_rembg_model": "lucataco/remove-bg",
    # Backup OpenAI-compatible Vision provider (GitHub Models / OpenRouter / Groq / Custom)
    "vision_provider_mode": "auto",  # "auto" (Gemini -> Backup), "backup_first", "gemini_only"
    "backup_vision_preset": "GitHub Models (GPT-4o / Llama-4 Free)",
    "backup_vision_api_key": "",
    "backup_vision_base_url": "https://models.github.ai/inference",
    "backup_vision_model": "openai/gpt-4o",
    # Cloudflare Workers AI (Free daily neurons for Inpainting)
    "cloudflare_account_id": "",
    "cloudflare_api_token": "",
    "pdf_dpi": 200,
}

_SCALAR_SECRET_ALIASES: Dict[str, Tuple[str, ...]] = {
    "replicate_api_key": ("REPLICATE_API_KEY", "replicate_api_key"),
    "gemini_vision_model": ("GEMINI_VISION_MODEL", "gemini_vision_model"),
    "gemini_image_model": ("GEMINI_IMAGE_MODEL", "gemini_image_model"),
    "replicate_inpaint_model": ("REPLICATE_INPAINT_MODEL", "replicate_inpaint_model"),
    "replicate_rembg_model": ("REPLICATE_REMBG_MODEL", "replicate_rembg_model"),
    "vision_provider_mode": ("VISION_PROVIDER_MODE", "vision_provider_mode"),
    "backup_vision_preset": ("BACKUP_VISION_PRESET", "backup_vision_preset"),
    "backup_vision_api_key": (
        "BACKUP_VISION_API_KEY",
        "GITHUB_MODELS_KEY",
        "GITHUB_TOKEN",
        "OPENROUTER_API_KEY",
        "GROQ_API_KEY",
        "backup_vision_api_key",
    ),
    "backup_vision_base_url": ("BACKUP_VISION_BASE_URL", "backup_vision_base_url"),
    "backup_vision_model": ("BACKUP_VISION_MODEL", "backup_vision_model"),
    "cloudflare_account_id": ("CLOUDFLARE_ACCOUNT_ID", "cloudflare_account_id"),
    "cloudflare_api_token": ("CLOUDFLARE_API_TOKEN", "cloudflare_api_token"),
}


def infer_backup_preset_from_key(api_key: str) -> Tuple[str, str, str]:
    """Auto-infer `(preset_label, base_url, default_model)` from a backup key prefix."""
    k = (api_key or "").strip()
    if k.startswith("sk-or-"):
        lbl = "OpenRouter (Qwen-VL / Mistral Free)"
    elif k.startswith("gsk_"):
        lbl = "Groq (Llama-4 Vision Siêu nhanh Free)"
    elif k.startswith(("ghp_", "github_pat_")):
        lbl = "GitHub Models (GPT-4o / Llama-4 Free)"
    else:
        lbl = "GitHub Models (GPT-4o / Llama-4 Free)"
    p = BACKUP_VISION_PRESETS[lbl]
    return lbl, p["base_url"], p["default_model"]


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


def _read_scalar_from_st_secrets(key: str) -> Tuple[str, str]:
    """Return `(value, matched_alias)` from `st.secrets`."""
    aliases = _SCALAR_SECRET_ALIASES.get(key, (key, key.upper()))
    try:
        import streamlit as st

        secrets = st.secrets
        for alias in aliases:
            if alias in secrets:
                val = str(secrets[alias]).strip()
                if val:
                    return val, alias
        for section in ("api_keys", "ai", "general"):
            if section in secrets:
                sub = secrets[section]
                for alias in aliases:
                    if alias in sub:
                        val = str(sub[alias]).strip()
                        if val:
                            return val, alias
    except Exception:
        return "", ""
    return "", ""


def _read_scalar_from_env(key: str) -> Tuple[str, str]:
    for alias in _SCALAR_SECRET_ALIASES.get(key, (key.upper(),)):
        val = os.environ.get(alias, "").strip()
        if val:
            return val, alias
    return "", ""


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


def _apply_auto_preset_for_alias(cfg: Dict[str, Any], alias: str, explicit_url: bool, explicit_model: bool) -> None:
    if explicit_url and explicit_model:
        return
    if alias == "OPENROUTER_API_KEY":
        lbl = "OpenRouter (Qwen-VL / Mistral Free)"
    elif alias == "GROQ_API_KEY":
        lbl = "Groq (Llama-4 Vision Siêu nhanh Free)"
    elif alias in ("GITHUB_MODELS_KEY", "GITHUB_TOKEN"):
        lbl = "GitHub Models (GPT-4o / Llama-4 Free)"
    else:
        lbl, url, mod = infer_backup_preset_from_key(cfg.get("backup_vision_api_key", ""))
        if not explicit_url:
            cfg["backup_vision_base_url"] = url
        if not explicit_model:
            cfg["backup_vision_model"] = mod
        cfg["backup_vision_preset"] = lbl
        return
    p = BACKUP_VISION_PRESETS[lbl]
    cfg["backup_vision_preset"] = lbl
    if not explicit_url:
        cfg["backup_vision_base_url"] = p["base_url"]
    if not explicit_model:
        cfg["backup_vision_model"] = p["default_model"]


def load_config_with_sources() -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Load merged config and track API key sources ('secrets'|'env'|'local'|'none')."""
    cfg = dict(DEFAULT_CONFIG)
    sources: Dict[str, str] = {
        "gemini_api_keys": "none",
        "gemini_api_key": "none",
        "replicate_api_key": "none",
        "backup_vision_api_key": "none",
        "cloudflare_api_token": "none",
    }
    explicit_backup_url = False
    explicit_backup_model = False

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
            if k == "backup_vision_base_url":
                explicit_backup_url = True
            if k == "backup_vision_model":
                explicit_backup_model = True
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
        env_val, alias = _read_scalar_from_env(k)
        if env_val:
            cfg[k] = env_val
            if k == "backup_vision_base_url":
                explicit_backup_url = True
            if k == "backup_vision_model":
                explicit_backup_model = True
            if k == "backup_vision_api_key":
                _apply_auto_preset_for_alias(cfg, alias, explicit_backup_url, explicit_backup_model)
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
        sec_val, alias = _read_scalar_from_st_secrets(k)
        if sec_val:
            cfg[k] = sec_val
            if k == "backup_vision_base_url":
                explicit_backup_url = True
            if k == "backup_vision_model":
                explicit_backup_model = True
            if k == "backup_vision_api_key":
                _apply_auto_preset_for_alias(cfg, alias, explicit_backup_url, explicit_backup_model)
            if k in sources:
                sources[k] = "secrets"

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
        return True, f"Đã lưu cấu hình ({len(keys)} Gemini Key) vào máy cục bộ (`config.local.json`)."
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
        "replicate_api_key",
        "backup_vision_api_key",
        "cloudflare_api_token",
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
