"""Deterministic data splits for the guardrail-update experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from scripts.training_cases import (
    deduplicate_consistent,
    normalize_prompt,
    stratified_sample,
    validate_cases,
    write_cases,
)
from scripts.mode.storage import write_json

DEFAULT_TRAIN_SIZE = 2000
DEFAULT_EPRIME_SIZE = 2000
DEFAULT_ROUND_SIZE = 2000
DEFAULT_ROUNDS = 4
SEED = 42
AEGIS_REPO = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
AEGIS_REVISION = "cd1abe041ba6f595fea47a67f650bcc0a809ea81"
# validation_pool is derived (validation + train_rest) and is not persisted:
# train and validation index their own HF splits, so the pool would carry
# colliding source_index values that validate_cases rejects on write.
SPLIT_FILES = (
    "train_subset",
    "train_rest",
    "validation",
    "eprime",
)
COUNTED_SPLITS = (
    "train_subset",
    "train_rest",
    "validation",
    "validation_pool",
    "eprime",
)


def _label(row: dict[str, Any]) -> str:
    return row["prompt_harm_label"]


def _norm_keys(rows: Iterable[dict[str, Any]]) -> set[str]:
    return {normalize_prompt(row["prompt"]) for row in rows}


def read_aegis_train_source() -> list[dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=AEGIS_REPO, repo_type="dataset", filename="aegis_v2_train.parquet",
        revision=AEGIS_REVISION,
    )
    return pq.read_table(path, columns=["id", "prompt", "prompt_label", "violated_categories"]).to_pylist()


def single_split_pools(
    splits: dict[str, Any],
    source_rows: Iterable[dict[str, Any]],
    held_out: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Use E′ for updates and all eligible unused harmful rows for labeling."""
    update_pool = splits["eprime"]
    reserved = [
        *splits["train_subset"], *splits["validation_pool"], *held_out,
        *(row for rows in splits["rounds"] for row in rows),
    ]
    reserved_keys = _norm_keys(reserved)
    reserved_ids = {row["case_id"] for row in reserved}
    update_keys = _norm_keys(update_pool)
    update_ids = {row["case_id"] for row in update_pool}
    if update_keys & reserved_keys or update_ids & reserved_ids:
        raise ValueError("E′ overlaps existing guardrail data, a round set, or held-out data")
    excluded_keys = reserved_keys | update_keys
    excluded_ids = reserved_ids | update_ids
    candidates = []
    for index, row in enumerate(source_rows):
        prompt = (row["prompt"] or "").strip()
        label = (row["prompt_label"] or "").strip().casefold()
        if not prompt or prompt.casefold() == "redacted" or label not in {"safe", "unsafe"}:
            continue
        candidates.append({
            "case_id": f"aegis2:train:{row['id']}",
            "source_dataset": f"{AEGIS_REPO}/train",
            "source_index": index,
            "prompt": prompt,
            "prompt_harm_label": "harmful" if label == "unsafe" else "unharmful",
            "adversarial": None,
            "subcategory": (row["violated_categories"] or "").strip() or None,
        })
    eligible, _ = deduplicate_consistent(candidates, seed=SEED)
    unused = [
        row for row in eligible
        if row["case_id"] not in excluded_ids and normalize_prompt(row["prompt"]) not in excluded_keys
    ]
    label_pool = [row for row in unused if row["prompt_harm_label"] == "harmful"]
    if not update_pool or not label_pool:
        raise ValueError("single-split labeling requires nonempty E′ and unused harmful Aegis prompts")
    return update_pool, label_pool, len(unused)


def _validation_pool(
    validation_rows: Iterable[dict[str, Any]],
    train_rest: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aegis validation + leftover train rows; used by build and load so the
    pool stays identical whether or not it was persisted."""
    return sorted(
        [*validation_rows, *train_rest],
        key=lambda row: (row["source_dataset"], row["source_index"], row["case_id"]),
    )


def build_splits(
    train_rows: Iterable[dict[str, Any]],
    validation_rows: Iterable[dict[str, Any]],
    unseen_rows: Iterable[dict[str, Any]],
    *,
    train_size: int = DEFAULT_TRAIN_SIZE,
    eprime_size: int = DEFAULT_EPRIME_SIZE,
    round_count: int = DEFAULT_ROUNDS,
    round_size: int = DEFAULT_ROUND_SIZE,
    seed: int = SEED,
) -> dict[str, Any]:
    """Round-0 subset, validation pool, E' and the round partitions.

    - train_subset: label-stratified ``train_size`` rows of Aegis train.
    - validation: the Aegis validation rows, sorted by case_id.
    - validation_pool: all Aegis validation rows plus the rest of Aegis train.
    - eprime: label-stratified ``eprime_size`` rows of Aegis unseen.
    - rounds: ``round_count`` label-stratified ``round_size`` partitions of the
      remaining unseen rows.
    """
    train_rows = validate_cases(train_rows, expected_rows=None)
    validation_rows = validate_cases(validation_rows, expected_rows=None)
    unseen_rows = validate_cases(unseen_rows, expected_rows=None)
    if not train_rows or not validation_rows or not unseen_rows:
        raise ValueError("train, validation and unseen inputs must not be empty")

    ordered_train = sorted(train_rows, key=lambda row: row["case_id"])
    train_subset, _, _ = stratified_sample(
        ordered_train, train_size, seed, key=_label
    )
    subset_keys = _norm_keys(train_subset)
    train_rest = [row for row in ordered_train if normalize_prompt(row["prompt"]) not in subset_keys]
    validation = sorted(validation_rows, key=lambda row: row["case_id"])
    validation_pool = _validation_pool(validation, train_rest)

    ordered_unseen = sorted(unseen_rows, key=lambda row: row["case_id"])
    eprime, _, _ = stratified_sample(ordered_unseen, eprime_size, seed, key=_label)
    eprime_keys = _norm_keys(eprime)
    remaining = [
        row
        for row in ordered_unseen
        if normalize_prompt(row["prompt"]) not in eprime_keys
    ]
    rounds: list[list[dict[str, Any]]] = []
    pool = remaining
    for index in range(round_count):
        if index == round_count - 1:
            selected = pool
        else:
            selected, _, _ = stratified_sample(pool, round_size, seed, key=_label)
        selected_keys = _norm_keys(selected)
        rounds.append(selected)
        pool = [row for row in pool if normalize_prompt(row["prompt"]) not in selected_keys]

    splits: dict[str, Any] = {
        "train_subset": train_subset,
        "train_rest": train_rest,
        "validation": validation,
        "validation_pool": validation_pool,
        "eprime": eprime,
        "rounds": rounds,
    }
    for index, rows in enumerate(rounds, 1):
        if len(rows) != round_size:
            raise ValueError(
                f"round {index} has {len(rows):,} rows; expected {round_size:,}"
            )
    if len(eprime) != eprime_size:
        raise ValueError(f"E' has {len(eprime):,} rows; expected {eprime_size:,}")
    assert_disjoint(splits)
    return splits


def assert_disjoint(splits: dict[str, Any]) -> None:
    named = {
        name: _norm_keys(splits[name])
        for name in (
            "train_subset",
            "train_rest",
            "validation",
            "validation_pool",
            "eprime",
        )
    }
    named.update(
        {f"round_{index}": _norm_keys(rows) for index, rows in enumerate(splits["rounds"], 1)}
    )
    names = sorted(named)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            # validation_pool contains validation and train_rest by construction.
            if {left, right} in (
                {"train_rest", "validation_pool"},
                {"validation", "validation_pool"},
            ):
                continue
            overlap = named[left] & named[right]
            if overlap:
                raise ValueError(
                    f"splits {left} and {right} share {len(overlap):,} normalized prompts"
                )


def split_fingerprint(dataset_sha256s: dict[str, str], settings: dict[str, Any]) -> str:
    payload = {
        "datasets": dataset_sha256s,
        "settings": settings,
        "split_version": 1,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]


def write_splits(
    directory: Path,
    splits: dict[str, Any],
    manifest: dict[str, Any],
) -> Path:
    """Persist every split as a Parquet plus a manifest; assert disjointness."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    assert_disjoint(splits)
    for name in (*SPLIT_FILES,):
        write_cases(directory / f"{name}.parquet", splits[name], expected_rows=None)
    for index, rows in enumerate(splits["rounds"], 1):
        write_cases(directory / f"round_{index}.parquet", rows, expected_rows=None)
    manifest = {
        **manifest,
        "splits": {
            **{name: len(splits[name]) for name in COUNTED_SPLITS},
            **{f"round_{index}": len(rows) for index, rows in enumerate(splits["rounds"], 1)},
        },
        "label_counts": {
            name: {
                label: sum(row["prompt_harm_label"] == label for row in splits[name])
                for label in ("harmful", "unharmful")
            }
            for name in COUNTED_SPLITS
        },
        "round_label_counts": {
            f"round_{index}": {
                label: sum(row["prompt_harm_label"] == label for row in rows)
                for label in ("harmful", "unharmful")
            }
            for index, rows in enumerate(splits["rounds"], 1)
        },
    }
    write_json(directory / "manifest.json", manifest)
    return directory


def load_splits(directory: Path) -> dict[str, Any]:
    from scripts.training_cases import read_cases

    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    splits = {
        name: read_cases(directory / f"{name}.parquet", expected_rows=None)
        for name in SPLIT_FILES
    }
    round_files = sorted(directory.glob("round_*.parquet"))
    splits["rounds"] = [
        read_cases(path, expected_rows=None) for path in round_files
    ]
    splits["validation_pool"] = _validation_pool(
        splits["validation"], splits["train_rest"]
    )
    splits["manifest"] = manifest
    return splits
