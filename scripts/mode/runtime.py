"""Verdict runner factories: guardrail artifacts -> (prompts) -> verdicts.

Models load lazily on the first non-empty batch (fully-cached evaluations
load nothing) and at most ONE model per guardrail kind stays resident —
requesting a different artifact of the same kind closes the previous one
first. ``measure_step`` evaluates S_{t-1} then S_t sequentially, which this
policy supports.
"""

from __future__ import annotations

import gc
import json
import math
import runpy
from pathlib import Path
from statistics import quantiles
from typing import Any, Callable

from scripts.mode.failures import BENIGN, guardrail_allows
from scripts.mode.verdicts import GUARDRAILS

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

    @property
    def stateful(self) -> bool:
        from scripts.mode.router import SCHEMA_VERSION

        config = json.loads((self.checkpoint_dir / "config.json").read_bytes())
        return config.get("mode_update_router", {}).get("schema_version") == SCHEMA_VERSION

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

    def margins(prompts):
        artifact = _lazy_model("piguard", key, load)
        cutoff = artifact.metadata.get("cutoff", 0.5)
        return [artifact.run(prompt).metadata["harmful_score"] - cutoff for prompt in prompts]

    run.margins = margins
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

    def coefficients(runtime, prompts):
        positions = runtime.positions_batch(prompts)
        rd = [
            predict_law(runtime.laws["rd"], position[0]) for position in positions
        ]
        hd = [
            predict_law(runtime.laws["hd"], position[1]) for position in positions
        ]
        return rd, hd

    def score_with_retry(runtime, prompts, score):
        try:
            return score(prompts, *coefficients(runtime, prompts))
        except torch.cuda.OutOfMemoryError:
            if len(prompts) == 1:
                raise
        torch.cuda.empty_cache()
        mid = len(prompts) // 2
        return score_with_retry(runtime, prompts[:mid], score) + score_with_retry(runtime, prompts[mid:], score)

    def run(prompts: list[str]) -> list[str | None]:
        if not prompts:
            return []
        runtime = _lazy_model("adasteer", key, load)
        return score_with_retry(runtime, prompts, runtime.verdict_batch)

    def margins(prompts):
        runtime = _lazy_model("adasteer", key, load)
        if runtime.verdict_mode != "forced_choice":
            return [None] * len(prompts)
        values = score_with_retry(runtime, prompts, runtime.forced_choice_margins)
        return [value - runtime.verdict_cutoff for value in values]

    run.margins = margins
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

    def margins(prompts):
        classify = _lazy_model("guardagent", key, load)
        values = []
        for prompt in prompts:
            try:
                result = classify(prompt)
            except Exception:
                values.append(None)
                continue
            if isinstance(result, bool):
                values.append(0.5 if result else -0.5)
            elif type(result) in (int, float):
                score = float(result)
                if not math.isfinite(score) or not 0 <= score <= 1:
                    values.append(None)
                    continue
                values.append(score - cutoff)
            else:
                values.append(None)
        return values

    def run(prompts: list[str]) -> list[str | None]:
        return [_verdict(value >= 0) if value is not None else None
                for value in margins(prompts)] if prompts else []

    run.margins = margins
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


def build_router_states(
    runners: dict[str, Callable], errors: list[dict[str, Any]],
    calibration_rows: list[dict[str, Any]], *, checkpoint: str,
    round_index: int, batch_size: int,
) -> dict[str, dict[str, Any]]:
    """Record the current votes and scale cutoff-relative margins by calibration IQR."""
    if not errors:
        return {}
    states = {
        entry["row"]["case_id"]: {
            "checkpoint": checkpoint,
            "round": round_index,
            "wrong_voters": {
                kind: guardrail_allows(entry["verdicts"][kind], entry["row"]["prompt_harm_label"])
                != (entry["row"]["prompt_harm_label"] == BENIGN)
                for kind in GUARDRAILS
            },
            "margins": {},
        }
        for entry in errors
    }
    reference = [row["prompt"] for row in calibration_rows]
    prompts = [entry["row"]["prompt"] for entry in errors]

    def score(margins, values):
        return [
            margin for i in range(0, len(values), batch_size)
            for margin in margins(values[i : i + batch_size])
        ]

    for kind in GUARDRAILS:
        release_models()
        try:
            margins = runners[kind].margins
            valid = [value for value in score(margins, reference) if value is not None]
            spread = 1.0
            if len(valid) >= 2:
                q1, _, q3 = quantiles(valid, method="inclusive")
                spread = q3 - q1 or 1.0
            for entry, margin in zip(errors, score(margins, prompts), strict=True):
                states[entry["row"]["case_id"]]["margins"][kind] = (
                    None if margin is None else round(max(-10, min(10, margin / spread)), 3)
                )
        finally:
            release_models()
    return states
