"""Pinned GuardAgent generator for new experiments."""

import hashlib
import json
import os
from pathlib import Path

API_BASE = "https://openrouter.ai/api/v1"
MODEL = "meta/muse-ember-1.1"


def request_options(api_base, model):
    if api_base.strip().rstrip("/") != API_BASE or model != MODEL:
        return {}
    return {
        "max_tokens": 32768,
        "reasoning": {"effort": "low"},
        "provider": {
            "only": ["google-vertex/global"],
            "allow_fallbacks": False,
            "require_parameters": True,
            "data_collection": "deny",
            "zdr": True,
        },
        "seed": 42,
    }


def api_key():
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise ValueError("Set OPENROUTER_API_KEY for the GuardAgent generator")
    return key


def identity(api_base=API_BASE, model=MODEL):
    return {"endpoint": api_base, "model": model, **request_options(api_base, model)}


def cache_tag(**settings):
    payload = json.dumps({**identity(), **settings}, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def s0_dir(workspace: Path) -> Path:
    return workspace / "artifacts/mode/systems" / f"S0-generator-{cache_tag()}"
