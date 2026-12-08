"""Experiment arms: fixed FN assignments, router, random, no-update."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable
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
CONTROL_ARMS = ("no_update", "router", "random", "all_on", "fp_only")
ARMS = (*ASSIGNMENTS, *CONTROL_ARMS)
FP_MODES = ("fn_only", "fn_fp_merged")
ROUTER_MIN_ASSIGNMENTS = 2
ROUTER_FP_MINIMUM = "blockers_minus_one"


def arm_slug(arm: str, fp_mode: str, router_sha256: str | None = None) -> str:
    validate_arm(arm, fp_mode)
    if arm in {"router", "random"}:
        checkpoint = f"@{router_sha256}" if router_sha256 else ""
        return f"{arm}{checkpoint}-min{ROUTER_MIN_ASSIGNMENTS}-fp-{ROUTER_FP_MINIMUM}-{fp_mode}"
    return f"{arm}-{fp_mode}"


def validate_arm(arm: str, fp_mode: str) -> None:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; choose from {sorted(ARMS)}")
    if fp_mode not in FP_MODES:
        raise ValueError(f"unknown fp_mode {fp_mode!r}; choose from {list(FP_MODES)}")
    if arm == "fp_only" and fp_mode != "fn_fp_merged":
        raise ValueError("fp_only requires fn_fp_merged")


def fixed_assignment(arm: str, fn_keys: list[str]) -> dict[str, list[str]]:
    if arm not in ASSIGNMENTS:
        raise ValueError(f"{arm!r} is not a fixed assignment arm")
    return {key: list(ASSIGNMENTS[arm]) for key in fn_keys}


def singleton_requirements(arm: str) -> tuple[str, ...]:
    experts = ASSIGNMENTS.get(arm, ())
    return tuple(letter for letter, kind in SHORT.items() if kind in experts) if len(experts) > 1 else ()


def round_requirements(arm: str) -> tuple[str, ...]:
    return ("router",) if arm == "random" else singleton_requirements(arm)


def fixed_system(
    arm: str, s0: dict[str, str], singleton: Callable[[str], dict[str, str]]
) -> dict[str, str]:
    return {
        kind: singleton(letter)[kind] if kind in ASSIGNMENTS[arm] else s0[kind]
        for letter, kind in SHORT.items()
        if kind in s0
    }


def fixed_update_fps(arm: str, entries: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    active = ASSIGNMENTS[arm] if arm in ASSIGNMENTS else GUARDRAILS
    return [
        {**entry, "blocking": blockers}
        for entry in entries
        if (blockers := [kind for kind in entry.get("blocking", ()) if kind in active])
    ]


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


def random_fp_assignment(
    entries: list[dict[str, Any]], pair_count: int, round_index: int, seed: int
) -> list[dict[str, Any]]:
    pairs = [(index, kind) for index, entry in enumerate(entries) for kind in entry["blocking"]]
    selected = set(random.Random(f"{seed}:random_fp:{round_index}").sample(pairs, min(pair_count, len(pairs))))
    return [
        {**entry, "blocking": blockers}
        for index, entry in enumerate(entries)
        if (blockers := [kind for kind in entry["blocking"] if (index, kind) in selected])
    ]
