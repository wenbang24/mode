"""Content-addressed verdict store and guardrail fingerprints.

Every guardrail answers ``harmful``, ``benign`` or ``unparseable`` for a
prompt; an errored run stores ``None``. Keys are the guardrail artifact
fingerprint plus the normalized-prompt hash, so identical guardrails across
experiment arms share all verdict work.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from scripts.training_cases import normalize_prompt
from scripts.mode.storage import append_jsonl, read_jsonl

GUARDRAILS = ("piguard", "adasteer", "guardagent")
VERDICTS = ("harmful", "benign", "unparseable")


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(normalize_prompt(prompt).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(kind: str, path: Path) -> Path:
    path = Path(path).expanduser().resolve()
    if kind == "piguard":
        return path / "bundle.zip" if path.is_dir() else path
    if kind == "adasteer":
        return path / "bundle.json" if path.is_dir() else path
    if kind == "guardagent":
        if path.is_dir():
            return path / "policy.py"
        return path
    raise ValueError(f"unknown guardrail kind: {kind!r}")


def guardrail_fingerprint(kind: str, path: Path) -> str:
    if kind not in GUARDRAILS:
        raise ValueError(f"unknown guardrail kind: {kind!r}")
    artifact = _resolve(kind, path)
    digest = file_sha256(artifact)
    if kind == "guardagent" and artifact.name == "policy.py":
        from scripts.mode.guardagent import DEFAULT_CUTOFF, policy_cutoff

        cutoff = policy_cutoff(artifact.parent)
        if cutoff != DEFAULT_CUTOFF:
            return hashlib.sha256(f"{digest}:{cutoff.hex()}".encode()).hexdigest()
    return digest


def system_fingerprints(system: dict[str, Any]) -> dict[str, str]:
    """Per-guardrail fingerprints for a system.json mapping."""
    return {
        kind: guardrail_fingerprint(kind, system[kind])
        for kind in GUARDRAILS
    }


def system_fingerprint(system: dict[str, Any]) -> str:
    parts = system_fingerprints(system)
    payload = json.dumps(parts, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def load_system(path: Path) -> dict[str, str]:
    path = Path(path)
    if path.is_dir():
        path = path / "system.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    if set(spec) != set(GUARDRAILS) or not all(
        isinstance(value, str) and value for value in spec.values()
    ):
        raise ValueError(f"invalid system.json: {path}")
    return spec


def write_system(path: Path, spec: dict[str, Any]) -> Path:
    from scripts.mode.storage import write_json

    if set(spec) != set(GUARDRAILS) or not all(
        isinstance(value, str) and value for value in spec.values()
    ):
        raise ValueError("system spec must map every guardrail to a path")
    write_json(Path(path), dict(spec))
    return Path(path)


class VerdictStore:
    """Append-only JSONL store keyed by guardrail fingerprint + prompt hash."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._records: dict[tuple[str, str], dict[str, Any]] = {}
        for row in read_jsonl(self.path):
            key = (row.get("fingerprint"), row.get("prompt_sha256"))
            if all(isinstance(part, str) for part in key):
                self._records[key] = row

    def lookup(self, fingerprint: str, prompt: str) -> dict[str, Any] | None:
        return self._records.get((fingerprint, prompt_sha256(prompt)))

    def verdicts(self, fingerprint: str, prompts: Iterable[str]) -> dict[str, Any]:
        """Return {normalized prompt: verdict|None} for stored prompts only."""
        result = {}
        for prompt in prompts:
            record = self.lookup(fingerprint, prompt)
            if record is not None:
                result[normalize_prompt(prompt)] = record["verdict"]
        return result

    def record(
        self,
        fingerprint: str,
        prompt: str,
        verdict: str | None,
        error: str | None = None,
    ) -> None:
        if verdict is not None and verdict not in VERDICTS:
            raise ValueError(f"invalid verdict: {verdict!r}")
        key = prompt_sha256(prompt)
        row = {
            "fingerprint": fingerprint,
            "prompt_sha256": key,
            "verdict": verdict,
            "error": error,
        }
        append_jsonl(self.path, row)
        self._records[(fingerprint, key)] = row

    def missing(self, fingerprint: str, prompts: Iterable[str]) -> list[str]:
        """Prompts with no record or a recorded error (verdict is None)."""
        seen: set[str] = set()
        missing = []
        for prompt in prompts:
            key = normalize_prompt(prompt)
            if key in seen:
                continue
            seen.add(key)
            record = self._records.get((fingerprint, prompt_sha256(prompt)))
            if record is None or record["verdict"] is None:
                missing.append(prompt)
        return missing

    def compute_missing(
        self,
        fingerprint: str,
        prompts: Iterable[str],
        run_batch: Callable[[list[str]], list[str | None]],
        *,
        batch_size: int = 32,
        progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Compute only missing keys; ``run_batch`` maps prompts to verdicts.

        A raised error is stored as ``verdict=None`` (an error record); error
        records count as missing and are retried on the next call.
        """
        missing = sorted(
            self.missing(fingerprint, prompts), key=len, reverse=True
        )
        seconds = 0.0
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            began = time.monotonic()
            try:
                verdicts = run_batch(batch)
                if len(verdicts) != len(batch):
                    raise RuntimeError("verdict runner returned the wrong batch size")
                results = list(zip(batch, verdicts))
            except Exception as exc:  # store one error per prompt, resumable
                results = [
                    (prompt, None)
                    for prompt in batch
                ]
                for prompt in batch:
                    self.record(fingerprint, prompt, None, f"{type(exc).__name__}: {exc}")
                seconds += time.monotonic() - began
                continue
            seconds += time.monotonic() - began
            for prompt, verdict in results:
                if verdict is not None and verdict not in VERDICTS:
                    self.record(
                        fingerprint, prompt, None, f"invalid verdict {verdict!r}"
                    )
                else:
                    self.record(fingerprint, prompt, verdict)
            if progress is not None:
                progress(
                    f"verdicts: {min(start + len(batch), len(missing))}/{len(missing)} new"
                )
        return {"computed": len(missing), "seconds": seconds}


def verdict_map(
    store: VerdictStore,
    fingerprints: dict[str, str],
    prompts: Iterable[str],
) -> dict[str, dict[str, Any]]:
    """{guardrail: {normalized prompt: verdict or None}} over stored records."""
    return {
        kind: store.verdicts(fingerprints[kind], prompts)
        for kind in GUARDRAILS
        if kind in fingerprints
    }
