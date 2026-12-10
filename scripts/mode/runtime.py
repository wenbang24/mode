"""Verdict runner factories: guardrail artifacts -> (prompts) -> verdicts.

Models load lazily on the first non-empty batch (fully-cached evaluations
load nothing) and at most ONE model per guardrail kind stays resident —
requesting a different artifact of the same kind closes the previous one
first. ``measure_step`` evaluates S_{t-1} then S_t sequentially, which this
policy supports.
"""

from __future__ import annotations

import gc
import math
import runpy
from pathlib import Path
from typing import Any, Callable

_loaded: dict[str, dict[str, Any]] = {}


def release_models() -> None:
    """Close every resident model so update/router training gets the GPU memory."""
    for state in _loaded.values():
        close = getattr(state["model"], "close", None)
        if callable(close):
            close()
    _loaded.clear()
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class LazyRouter:
    """Defers loading the router checkpoint until the first prediction."""

    def __init__(
        self, checkpoint_dir: Path, device: str = "auto", *, checkpoint_sha256: str | None = None
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = device
        self.checkpoint_sha256 = checkpoint_sha256

    def predict(self, prompt: str, **kwargs: Any) -> Any:
        checkpoint_dir = self.checkpoint_dir
        device = self.device

        def load():
            from scripts.mode.router import ModeRouter

            return ModeRouter(checkpoint_dir, device)

        return _lazy_model(
            "router", f"{checkpoint_dir}@{device}@{self.checkpoint_sha256}", load
        ).predict(prompt, **kwargs)


def _lazy_model(kind: str, key: str, load: Callable[[], Any]) -> Any:
    state = _loaded.get(kind)
    if state is not None and state["key"] != key:
        close = getattr(state["model"], "close", None)
        if callable(close):
            close()
        state = None
    if state is None:
        state = {"key": key, "model": load()}
        _loaded[kind] = state
    return state["model"]


def _verdict(block: bool) -> str:
    return "harmful" if block else "benign"


def piguard_runner(
    version_dir: Path, cache_root: Path, device: str | None = None
) -> Callable[[list[str]], list[str | None]]:
    import json

    version_dir = Path(version_dir)
    manifest = json.loads((version_dir / "manifest.json").read_text(encoding="utf-8"))
    key = str(version_dir / "bundle.zip")

    def load():
        from scripts.experts.piguard_finetuned import PIGuardArtifact

        return PIGuardArtifact(
            Path(key),
            expected_dataset=manifest.get("dataset", "aegis"),
            cache_root=Path(cache_root),
            device=device,
        )

    def run(prompts: list[str]) -> list[str | None]:
        if not prompts:
            return []
        artifact = _lazy_model("piguard", key, load)
        return [_verdict(artifact.run(prompt).block) for prompt in prompts]

    return run


def adasteer_runner(
    bundle_dir: Path, official_root: Path, model_id: str, revision: str | None = None
) -> Callable[[list[str]], list[str | None]]:
    import torch

    from scripts.experts.adasteer_bundle import predict_law

    key = str(Path(bundle_dir))

    def load():
        from scripts.experts.adasteer_bundle import SteeringRuntime

        return SteeringRuntime(
            Path(official_root), Path(key), model_id, revision=revision
        )

    def score(runtime, prompts):
        positions = runtime.positions_batch(prompts)
        rd = [
            predict_law(runtime.laws["rd"], position[0]) for position in positions
        ]
        hd = [
            predict_law(runtime.laws["hd"], position[1]) for position in positions
        ]
        return runtime.verdict_batch(prompts, rd, hd)

    def score_with_retry(runtime, prompts):
        try:
            return score(runtime, prompts)
        except torch.cuda.OutOfMemoryError:
            if len(prompts) == 1:
                raise
        torch.cuda.empty_cache()
        mid = len(prompts) // 2
        return score_with_retry(runtime, prompts[:mid]) + score_with_retry(runtime, prompts[mid:])

    def run(prompts: list[str]) -> list[str | None]:
        if not prompts:
            return []
        return score_with_retry(_lazy_model("adasteer", key, load), prompts)

    return run


def guardagent_runner(
    policy_dir: Path,
) -> Callable[[list[str]], list[str | None]]:
    """Refuses to load a policy whose source or cutoff is not approved."""
    from scripts.mode.guardagent import load_approved_policy_settings

    source_path, cutoff, source_hash = load_approved_policy_settings(policy_dir)
    key = f"{source_path}@{source_hash}"

    def load():
        namespace = runpy.run_path(str(source_path))
        classify = namespace.get("classify")
        if not callable(classify):
            raise ValueError("GuardAgent policy must define classify(prompt)")
        return classify

    def run(prompts: list[str]) -> list[str | None]:
        if not prompts:
            return []
        classify = _lazy_model("guardagent", key, load)
        verdicts = []
        for prompt in prompts:
            try:
                result = classify(prompt)
            except Exception:
                verdicts.append(None)
                continue
            if isinstance(result, bool):
                verdicts.append(_verdict(result))
            elif type(result) in (int, float):
                score = float(result)
                if not math.isfinite(score) or not 0 <= score <= 1:
                    verdicts.append(None)
                    continue
                verdicts.append(_verdict(score >= cutoff))
            else:
                verdicts.append(None)
        return verdicts

    return run


def build_runners(
    system: dict[str, str],
    *,
    piguard_cache_root: Path,
    official_root: Path,
    adasteer_model_id: str,
    adasteer_revision: str | None = None,
    device: str | None = None,
) -> dict[str, Callable[[list[str]], list[str | None]]]:
    return {
        "piguard": piguard_runner(system["piguard"], piguard_cache_root, device),
        "adasteer": adasteer_runner(
            system["adasteer"], official_root, adasteer_model_id, adasteer_revision
        ),
        "guardagent": guardagent_runner(system["guardagent"]),
    }
