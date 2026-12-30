"""Harness configuration from `eval/config/config.json` and the environment."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.json"

ENV_OVERRIDES = {
    ("evaluation", "base_url"): "JUDGE_BASE_URL",
    ("evaluation", "api_key"): "JUDGE_API_KEY",
    ("evaluation", "model"): "JUDGE_MODEL",
    ("web_tools", "serper_api_key"): "SERPER_API_KEY",
    ("web_tools", "firecrawl_api_key"): "FIRECRAWL_API_KEY",
}

_CONFIG: Dict[str, Any] | None = None


def get_config() -> Dict[str, Any]:
    global _CONFIG
    if _CONFIG is None:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        for (section, key), env_name in ENV_OVERRIDES.items():
            value = os.environ.get(env_name, "").strip()
            if value:
                cfg.setdefault(section, {})[key] = value
        _CONFIG = cfg
    return copy.deepcopy(_CONFIG)


def missing_keys() -> list:
    """Environment variables whose value is neither set nor in the config file."""
    cfg = get_config()
    return [env for (section, key), env in ENV_OVERRIDES.items() if not str(cfg.get(section, {}).get(key, "")).strip()]
