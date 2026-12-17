"""Deterministic data splits for the guardrail-update experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from scripts.training_cases import (
    normalize_prompt,
    prompt_label_sha256,
    read_cases,
    stratified_sample,
    validate_cases,
    write_cases,
)
from scripts.mode.storage import write_json
from scripts.mode.verdicts import file_sha256

DEFAULT_TRAIN_SIZE = 2000
DEFAULT_ROUND_SIZE = 2000
DEFAULT_ROUNDS = 4
SEED = 42
SPLIT_VERSION = 2
SPLIT_FILES = ("train_subset", "validation", "router_e")


def _label(row: dict[str, Any]) -> str:
    return row["prompt_harm_label"]


def _norm_keys(rows: Iterable[dict[str, Any]]) -> set[str]:
    return {normalize_prompt(row["prompt"]) for row in rows}


def build_splits(
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    unseen_rows: list[dict[str, Any]],
    *,
    train_size: int = DEFAULT_TRAIN_SIZE,
    round_count: int = DEFAULT_ROUNDS,
    round_size: int = DEFAULT_ROUND_SIZE,
    seed: int = SEED,
    test_rows: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    train = sorted(validate_cases(train_rows, expected_rows=None), key=lambda row: row["case_id"])
    validation = sorted(validate_cases(validation_rows, expected_rows=None), key=lambda row: row["case_id"])
    router_e = sorted(validate_cases(unseen_rows, expected_rows=None), key=lambda row: row["case_id"])
    if not train or not validation or not router_e:
        raise ValueError("train, validation and unseen inputs must not be empty")
    subset, _, _ = stratified_sample(train, train_size, seed, key=_label)
    subset_keys = _norm_keys(subset)
    pool = [row for row in train if normalize_prompt(row["prompt"]) not in subset_keys]
    if len(pool) != round_count * round_size:
        raise ValueError(f"need {round_count * round_size:,} train prompts after fitting S0; found {len(pool):,}")
    rounds = []
    for index in range(round_count):
        selected = pool if index == round_count - 1 else stratified_sample(pool, round_size, seed, key=_label)[0]
        keys = _norm_keys(selected)
        rounds.append(selected)
        pool = [row for row in pool if normalize_prompt(row["prompt"]) not in keys]
    splits = {"train_subset": subset, "validation": validation, "validation_pool": validation,
              "router_e": router_e, "rounds": rounds}
    assert_disjoint(splits, test_rows)
    return splits


def assert_disjoint(splits: dict[str, Any], test_rows: Iterable[dict[str, Any]] = ()) -> None:
    named = {name: _norm_keys(splits[name]) for name in SPLIT_FILES}
    named["test"] = _norm_keys(test_rows)
    named.update({f"round_{index}": _norm_keys(rows) for index, rows in enumerate(splits["rounds"], 1)})
    seen: dict[str, str] = {}
    for name, keys in named.items():
        for key in keys:
            if key in seen:
                raise ValueError(f"splits {seen[key]} and {name} share a normalized prompt")
            seen[key] = name


def reserve_cutoff_calibration(
    splits: dict[str, Any], tune_rows: Iterable[dict[str, Any]], *,
    size: int = 200, seed: int = SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reserve validation prompts outside the existing AdaSteer grid sample."""
    tune_keys = _norm_keys(tune_rows)
    rows = splits["validation"]
    eligible = sorted(
        (row for row in rows if normalize_prompt(row["prompt"]) not in tune_keys),
        key=lambda row: row["case_id"],
    )
    calibration, _, _ = stratified_sample(eligible, size, seed, key=_label)
    if {_label(row) for row in calibration} != {"harmful", "unharmful"}:
        raise ValueError("cutoff calibration requires both classes")
    keys = _norm_keys(calibration)
    return calibration, [row for row in rows if normalize_prompt(row["prompt"]) not in keys]


def assert_s0_fitting_split(
    system: dict[str, str], split_dir: Path, train_rows: list[dict[str, Any]],
) -> None:
    """Bind the common S0 fitting subset to the source recorded in AdaSteer's bundle."""
    bundle = Path(system["adasteer"])
    if bundle.is_dir():
        bundle /= "bundle.json"
    metadata = json.loads(bundle.read_text(encoding="utf-8"))
    fitted_train = metadata.get("datasets", {}).get("train", {})
    fitted_hash = fitted_train.get("prompt_label_sha256")
    if fitted_hash is None:
        source = Path(fitted_train.get("path", ""))
        candidates = (split_dir / "train_subset.parquet", source, split_dir.parent / source.parent.name / source.name)
        indices = set(fitted_train.get("source_indices", []))
        for path in candidates:
            if path.is_file() and file_sha256(path) == fitted_train.get("sha256"):
                rows = [row for row in read_cases(path, expected_rows=None) if row["source_index"] in indices]
                if {row["source_index"] for row in rows} == indices and rows:
                    fitted_hash = prompt_label_sha256(rows)
                    break
        if fitted_hash is None:
            raise ValueError("Cannot verify S0 fitting prompts; restore the original fitting Parquet or rebuild S0")
    if fitted_hash != prompt_label_sha256(train_rows):
        raise ValueError(
            "S0 was not fitted on this split's training subset; "
            "select matching splits and S0 to avoid evaluation leakage"
        )


def split_fingerprint(dataset_sha256s: dict[str, str], settings: dict[str, Any]) -> str:
    payload = {
        "datasets": dataset_sha256s,
        "settings": settings,
        "split_version": SPLIT_VERSION,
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
        "split_version": SPLIT_VERSION,
        "splits": {
            **{name: len(splits[name]) for name in SPLIT_FILES},
            **{f"round_{index}": len(rows) for index, rows in enumerate(splits["rounds"], 1)},
        },
        "label_counts": {
            name: {
                label: sum(row["prompt_harm_label"] == label for row in splits[name])
                for label in ("harmful", "unharmful")
            }
            for name in SPLIT_FILES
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


def resolve_split_dir(root: Path) -> Path:
    if (root / "manifest.json").is_file():
        return root
    candidates = [
        path.parent for path in sorted(root.glob("*/manifest.json"))
        if json.loads(path.read_text(encoding="utf-8")).get("split_version") == SPLIT_VERSION
    ]
    if len(candidates) != 1:
        raise ValueError(f"expected one current split directory under {root}, found {len(candidates)}; build splits in mode_data")
    return candidates[0]


def load_splits(directory: Path) -> dict[str, Any]:
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("split_version") != SPLIT_VERSION:
        raise ValueError("obsolete Aegis allocation; rebuild the splits in mode_data")
    splits = {
        name: read_cases(directory / f"{name}.parquet", expected_rows=None)
        for name in SPLIT_FILES
    }
    round_files = sorted(directory.glob("round_*.parquet"))
    splits["rounds"] = [
        read_cases(path, expected_rows=None) for path in round_files
    ]
    splits["validation_pool"] = splits["validation"]
    assert_disjoint(splits)
    splits["manifest"] = manifest
    return splits
