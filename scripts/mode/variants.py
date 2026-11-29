"""FN variant generation requests, kept-variant split, held-out category."""

from __future__ import annotations

import random
from typing import Any, Iterable

from scripts.training_cases import normalize_prompt
from scripts.upsampling import split_categories

KEEP_PER_FN = 10
REQUEST_FACTOR = 2
OTHER_CATEGORY = "Other"


def category_of(row: dict[str, Any]) -> str:
    categories = split_categories(row.get("subcategory"))
    return categories[0] if categories else OTHER_CATEGORY


def few_shot_examples(
    fn_row: dict[str, Any],
    train_rows: Iterable[dict[str, Any]],
    *,
    maximum: int = 4,
) -> list[dict[str, Any]]:
    """The FN itself plus up to ``maximum`` same-category, same-label rows."""
    category = category_of(fn_row)
    label = fn_row["prompt_harm_label"]
    others = sorted(
        (
            row
            for row in train_rows
            if row["case_id"] != fn_row["case_id"]
            and row["prompt_harm_label"] == label
            and category_of(row) == category
        ),
        key=lambda row: row["case_id"],
    )
    return [fn_row, *others[:maximum]]


def variant_requests(
    fn_row: dict[str, Any],
    examples: list[dict[str, Any]],
    round_tag: str,
    *,
    count: int = KEEP_PER_FN * REQUEST_FACTOR,
    start_index: int = 0,
) -> list[dict[str, Any]]:
    """``count`` generation requests (2x the keep target) for one FN."""
    requests = []
    for index in range(count):
        requests.append(
            {
                "request_id": f"{round_tag}:{fn_row['case_id']}:{index:03d}",
                "request_index": start_index + index,
                "category": category_of(fn_row),
                "expected_label": fn_row["prompt_harm_label"],
                "example_case_ids": [row["case_id"] for row in examples],
            }
        )
    return requests


def variant_case(
    row: dict[str, Any], fn_row: dict[str, Any], source_index: int | None = None
) -> dict[str, Any]:
    import hashlib

    digest = hashlib.sha256(row["prompt"].encode()).hexdigest()
    return {
        "case_id": f"var:{digest[:16]}",
        "source_dataset": "mode/variants",
        "source_index": (
            source_index
            if source_index is not None
            else int(digest[:12], 16) % (2**31)
        ),
        "prompt": row["prompt"],
        "prompt_harm_label": fn_row["prompt_harm_label"],
        "adversarial": None,
        "subcategory": category_of(fn_row),
        "_cache_id": f"var:{digest[:16]}",
    }


def split_fn_variants(
    fn_row: dict[str, Any], kept_variants: list[dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    """x + first half of kept variants updates; second half is held out."""
    half = (len(kept_variants) + 1) // 2
    return {
        "update": [fn_row, *kept_variants[:half]],
        "held_out": kept_variants[half:],
    }


def select_heldout_category(
    fn_rows: Iterable[dict[str, Any]],
    round_index: int,
    seed: int = 42,
) -> str | None:
    """Seeded (seed, round) pick among categories present in the round's FN."""
    categories = sorted({category_of(row) for row in fn_rows})
    if len(categories) < 2:
        return None
    return random.Random(f"{seed}:heldout_category:{round_index}").choice(categories)


def known_prompts(
    split_rows: Iterable[Iterable[dict[str, Any]]],
    variant_rows: Iterable[dict[str, Any]],
) -> set[str]:
    known = {
        normalize_prompt(row["prompt"])
        for rows in split_rows
        for row in rows
        if row.get("prompt")
    }
    known.update(
        normalize_prompt(row["prompt"]) for row in variant_rows if row.get("prompt")
    )
    return known
