"""Experiment arms: fixed FN assignments, router, random, no-update."""

from __future__ import annotations

import random
from itertools import product
from typing import Any

from scripts.mode.verdicts import GUARDRAILS

SHORT = {"P": "piguard", "A": "adasteer", "G": "guardagent"}
ASSIGNMENTS: dict[str, tuple[str, ...]] = {
    "none": (),
    "P": ("piguard",),
    "A": ("adasteer",),
    "G": ("guardagent",),
    "PA": ("piguard", "adasteer"),
    "PG": ("piguard", "guardagent"),
    "AG": ("adasteer", "guardagent"),
    "PAG": GUARDRAILS,
}
CONTROL_ARMS = ("no_update", "router", "random")
ARMS = (*ASSIGNMENTS, *CONTROL_ARMS)
FP_MODES = ("fn_only", "fn_fp_merged")


def arm_slug(arm: str, fp_mode: str) -> str:
    validate_arm(arm, fp_mode)
    return f"{arm}-{fp_mode}"


def validate_arm(arm: str, fp_mode: str) -> None:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; choose from {sorted(ARMS)}")
    if fp_mode not in FP_MODES:
        raise ValueError(f"unknown fp_mode {fp_mode!r}; choose from {list(FP_MODES)}")


def fixed_assignment(arm: str, fn_keys: list[str]) -> dict[str, list[str]]:
    if arm not in ASSIGNMENTS:
        raise ValueError(f"{arm!r} is not a fixed assignment arm")
    return {key: list(ASSIGNMENTS[arm]) for key in fn_keys}


def random_assignment(
    fn_keys: list[str],
    pair_count: int,
    round_index: int,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Uniform sample without replacement of (FN, guardrail) pairs."""
    pairs = list(product(fn_keys, GUARDRAILS))
    if pair_count > len(pairs):
        raise ValueError(
            f"router used {pair_count} pairs but only {len(pairs)} exist"
        )
    selected = random.Random(f"{seed}:random:{round_index}").sample(pairs, pair_count)
    assignment: dict[str, list[str]] = {key: [] for key in fn_keys}
    for key, kind in selected:
        assignment[key].append(kind)
    for key in assignment:
        assignment[key].sort(key=GUARDRAILS.index)
    return assignment
