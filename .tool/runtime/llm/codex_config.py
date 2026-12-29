from __future__ import annotations

import json
import os
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11 runtime path.
    import tomli as tomllib


def apply_codex_openai_environment() -> dict:
    """Load OpenAI-compatible settings from Codex config when env vars are absent.

    Inputs:
        None. Reads `~/.codex/config.toml` and `~/.codex/auth.json` when present.
    Outputs:
        Non-secret metadata describing which settings were discovered/applied.
    """

    metadata: dict = {
        "config_path": None,
        "auth_path": None,
        "provider": None,
        "model": None,
        "base_url": None,
        "api_key_available": bool(os.environ.get("OPENAI_API_KEY")),
        "applied": [],
    }
    codex_home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")).expanduser()
    config_path = codex_home / "config.toml"
    auth_path = codex_home / "auth.json"
    config = _load_toml(config_path)
    if config:
        metadata["config_path"] = str(config_path)
        provider_name = str(config.get("model_provider") or "OpenAI")
        provider = (config.get("model_providers") or {}).get(provider_name, {})
        model = str(config.get("model") or "") or None
        base_url = str(provider.get("base_url") or "") or None
        metadata.update({"provider": provider_name, "model": model, "base_url": base_url})
        if model and not os.environ.get("OPENAI_MODEL"):
            os.environ["OPENAI_MODEL"] = model
            metadata["applied"].append("OPENAI_MODEL")
        if base_url and not os.environ.get("OPENAI_BASE_URL"):
            os.environ["OPENAI_BASE_URL"] = base_url
            metadata["applied"].append("OPENAI_BASE_URL")

    if not os.environ.get("OPENAI_API_KEY"):
        api_key = _load_codex_api_key(auth_path)
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
            metadata["auth_path"] = str(auth_path)
            metadata["api_key_available"] = True
            metadata["applied"].append("OPENAI_API_KEY")
    else:
        metadata["api_key_available"] = True
    return metadata


def codex_openai_environment_status() -> dict:
    """Return non-secret status for the Codex/OpenAI environment bridge.

    Inputs:
        None.
    Outputs:
        Metadata without secret values, safe for logs and artifacts.
    """

    metadata = apply_codex_openai_environment()
    return {
        "provider": metadata.get("provider"),
        "model": os.environ.get("OPENAI_MODEL") or metadata.get("model"),
        "base_url": os.environ.get("OPENAI_BASE_URL") or metadata.get("base_url"),
        "api_key_available": bool(os.environ.get("OPENAI_API_KEY")),
        "applied": metadata.get("applied", []),
    }


def _load_toml(path: Path) -> dict:
    """Read a TOML file if it exists.

    Inputs:
        path: TOML file path.
    Outputs:
        Parsed dictionary, or an empty dict on missing/unreadable input.
    """

    if not path.exists():
        return {}
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_codex_api_key(path: Path) -> str | None:
    """Read an OpenAI API key from Codex auth JSON without exposing it.

    Inputs:
        path: `~/.codex/auth.json` path.
    Outputs:
        API key string when present, otherwise None.
    """

    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    key = payload.get("OPENAI_API_KEY") or payload.get("openai_api_key")
    return str(key) if key else None


# End of file: bridges Codex OpenAI-compatible config into runtime env safely.
