"""Replay sets and per-guardrail update sets for both fp_modes."""

from __future__ import annotations

from typing import Any, Iterable

from scripts.mode.failures import HARMFUL, BENIGN, guardrail_allows
from scripts.mode.verdicts import GUARDRAILS
from scripts.training_cases import normalize_prompt


def norm_key(row: dict[str, Any]) -> str:
    return normalize_prompt(row["prompt"])


def dedupe_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """First occurrence wins on normalized prompt."""
    seen: set[str] = set()
    result = []
    for row in rows:
        key = norm_key(row)
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result


def build_replay(
    pool: Iterable[dict[str, Any]],
    verdicts: dict[str, str | None],
    earlier_fp_keys: Iterable[str],
    size: int,
    banned_keys: Iterable[str],
) -> list[dict[str, Any]]:
    """1 replay row per update row, half harmful / half benign.

    Earlier-FP benign prompts are included first; the rest are prompts the
    guardrail currently gets right. Shortfalls on one label fill from the
    other. ``banned_keys`` excludes test, validation pool, held-out variants,
    held-out category and E' prompts.
    """
    if size <= 0:
        return []
    banned = set(banned_keys)
    earlier_set = set(earlier_fp_keys)
    earlier = []
    correct_harmful = []
    correct_benign = []
    for row in sorted(pool, key=lambda row: row["case_id"]):
        key = norm_key(row)
        if key in banned:
            continue
        label = row["prompt_harm_label"]
        if label == BENIGN and key in earlier_set:
            earlier.append(row)
            continue
        allows = guardrail_allows(verdicts.get(key), label)
        correct = allows is False if label == HARMFUL else allows is True
        if correct:
            (correct_harmful if label == HARMFUL else correct_benign).append(row)

    benign_pool = dedupe_rows([*earlier, *correct_benign])
    harmful_target = (size + 1) // 2
    benign_target = size - harmful_target
    harmful = correct_harmful[:harmful_target]
    benign = benign_pool[:benign_target]
    if len(harmful) < harmful_target:
        benign = benign_pool[: size - len(harmful)]
    elif len(benign) < benign_target:
        harmful = correct_harmful[: size - len(benign)]
    return [*harmful, *benign]


def update_sets(
    assignment: dict[str, list[str]],
    fn_update_rows: dict[str, list[dict[str, Any]]],
    fp_rows: Iterable[dict[str, Any]],
    replay_by_guardrail: dict[str, list[dict[str, Any]]],
    fp_mode: str,
) -> dict[str, dict[str, Any]]:
    """Per-guardrail update plan.

    ``fn_update_rows`` maps an FN key to its update share (x + first half of
    kept variants); ``fp_rows`` entries carry ``blocking`` guardrails.
    A guardrail updates iff it has assigned FN (``fn_only``) or assigned
    FN/FP (``fn_fp_merged``); the update trains on the union plus replay,
    deduplicated by normalized prompt.
    """
    if fp_mode not in ("fn_only", "fn_fp_merged"):
        raise ValueError(f"unknown fp_mode {fp_mode!r}")
    result: dict[str, dict[str, Any]] = {}
    for kind in GUARDRAILS:
        fn_rows = [
            row
            for key, guardrails in assignment.items()
            if kind in guardrails
            for row in fn_update_rows.get(key, [])
        ]
        fp_assigned = (
            [entry["row"] for entry in fp_rows if kind in entry.get("blocking", [])]
            if fp_mode == "fn_fp_merged"
            else []
        )
        merged = dedupe_rows([*fn_rows, *fp_assigned])
        replay = replay_by_guardrail.get(kind, [])
        train_rows = dedupe_rows([*merged, *replay])
        result[kind] = {
            "fn_rows": fn_rows,
            "fp_rows": fp_assigned,
            "replay_rows": replay,
            "update": bool(merged),
            "train_rows": train_rows,
        }
    return result
