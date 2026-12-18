"""Content-addressed update cache shared across experiment arms."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from scripts.mode.storage import write_json
from scripts.training_cases import normalize_prompt

CODE_VERSION = "mode-updates-v1"


def update_key(
    kind: str,
    parent_fingerprint: str,
    train_rows: Iterable[dict[str, Any]],
    settings: dict[str, Any],
) -> str:
    """sha256 over parent + sorted (normalized prompt, label) + settings."""
    rows = sorted(
        {
            (
                normalize_prompt(row["prompt"]),
                row["prompt_harm_label"],
            )
            for row in train_rows
        }
    )
    payload = {
        "kind": kind,
        "parent": parent_fingerprint,
        "rows": rows,
        "settings": settings,
        "code_version": CODE_VERSION,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]


def run_cached_update(
    root: Path,
    kind: str,
    parent_fingerprint: str,
    train_rows: Iterable[dict[str, Any]],
    settings: dict[str, Any],
    work: Callable[[Path], dict[str, Any]],
    *,
    progress: Callable[[str], None] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run ``work(staging)`` once per update key; reuse finished updates.

    ``work`` must produce the update artifact under the staging directory and
    return {"artifact": <name or relative path>, "llm_calls": int}.
    Returns {"dir", "key", "cached", "done"}.
    """
    key = update_key(kind, parent_fingerprint, train_rows, settings)
    target = Path(root) / kind / key
    done_path = target / "done.json"
    if done_path.exists():
        done = json.loads(done_path.read_text(encoding="utf-8"))
        return {"dir": target, "key": key, "cached": True, "done": done}
    if target.exists():
        shutil.rmtree(target)
    staging = target.with_name(target.name + ".work")
    if staging.exists() and not resume:
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    result = work(staging)
    seconds = time.monotonic() - began
    done = {
        "kind": kind,
        "key": key,
        "parent": parent_fingerprint,
        "seconds": result.pop("seconds", None) or seconds,
        "llm_calls": result.get("llm_calls", 0),
        **result,
    }
    write_json(staging / "done.json", done)
    staging.rename(target)
    if progress is not None:
        progress(f"{kind} update {key} finished in {done['seconds']:.0f}s")
    return {"dir": target, "key": key, "cached": False, "done": done}
