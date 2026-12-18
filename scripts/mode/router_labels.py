"""Build expert updates and masked router labels from Aegis Unseen."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from scripts.mode.failures import BENIGN, HARMFUL, PRIMARY_VOTE, failure_set, guardrail_allows
from scripts.mode.replay import norm_key
from scripts.mode.router import LEGACY_SCHEMA_VERSION, SCHEMA_VERSION
from scripts.mode.verdicts import GUARDRAILS, file_sha256

LABEL_RECIPE = "guardrail-mistakes-v1"
ERROR_TYPES = {HARMFUL: "fn", BENIGN: "fp"}


def verdict_correct(row: dict[str, Any], verdicts: dict[str, str | None]) -> bool | None:
    label = row["prompt_harm_label"]
    allows = guardrail_allows(verdicts.get(norm_key(row)), label)
    return None if allows is None else allows == (label == BENIGN)


def plan_labeling(
    rows: list[dict[str, Any]], verdicts: dict[str, dict[str, str | None]], *, seed: int = 42,
) -> dict[str, Any]:
    rows = sorted(rows, key=lambda row: row["case_id"])
    failures = failure_set(rows, verdicts)
    excluded = {entry["row"]["case_id"] for entry in failures["excluded"]}
    groups = {}
    for kind in GUARDRAILS:
        correct = {label: [] for label in ERROR_TYPES}
        wrong = {label: [] for label in ERROR_TYPES}
        for row in rows:
            if row["case_id"] in excluded:
                continue
            bucket = correct if verdict_correct(row, verdicts[kind]) else wrong
            bucket[row["prompt_harm_label"]].append(row["case_id"])
        cohorts = {"trained": {}, "held_out": {}}
        for label, error_type in ERROR_TYPES.items():
            cases = wrong[label]
            random.Random(f"{seed}:{kind}:{error_type}:holdout").shuffle(cases)
            count = min(len(cases) - 1, max(1, round(len(cases) / 10))) if cases else 0
            cohorts["held_out"][error_type] = cases[:count]
            cohorts["trained"][error_type] = cases[count:]
        n = sum(map(len, cohorts["trained"].values()))
        rng = random.Random(f"{seed}:{kind}:correct")
        rng.shuffle(correct[HARMFUL])
        rng.shuffle(correct[BENIGN])
        h = min(len(correct[HARMFUL]), (n + 1) // 2)
        b = min(len(correct[BENIGN]), n - h)
        h = min(len(correct[HARMFUL]), n - b)
        groups[kind] = {
            **cohorts,
            "correct": correct[HARMFUL][:h] + correct[BENIGN][:b],
            "correct_shortfall": n - h - b,
        }
    return {
        "excluded_baseline": len(excluded),
        "groups": groups,
        "ensemble_errors": {
            error_type: [entry["row"]["case_id"] for entry in failures[error_type]]
            for error_type in ("fn", "fp")
        },
    }


def update_plans(
    plan: dict[str, Any], rows_by_id: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    plans = {}
    for kind, groups in plan["groups"].items():
        fn = [rows_by_id[case_id] for case_id in groups["trained"]["fn"]]
        fp = [rows_by_id[case_id] for case_id in groups["trained"]["fp"]]
        correct = [rows_by_id[case_id] for case_id in groups["correct"]]
        plans[kind] = {
            "update": bool(fn or fp),
            "fn_rows": fn,
            "fp_rows": fp,
            "replay_rows": correct,
            "train_rows": [*fn, *fp, *correct],
        }
    return plans


def label_examples(
    plan: dict[str, Any], rows_by_id: dict[str, dict[str, Any]],
    verdicts: dict[str, dict[str, str | None]],
    *, router_states: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    labels: dict[str, dict[str, tuple[int, str]]] = {kind: {} for kind in GUARDRAILS}
    missing: set[str] = set()
    rates = []
    for kind, groups in plan["groups"].items():
        for cohort in ("trained", "held_out"):
            for error_type, ids in groups[cohort].items():
                fixed = skipped = 0
                for case_id in ids:
                    correct = verdict_correct(rows_by_id[case_id], verdicts[kind])
                    if correct is None:
                        missing.add(case_id)
                        skipped += 1
                        continue
                    labels[kind][case_id] = (int(correct), cohort)
                    fixed += correct
                total = len(ids) - skipped
                rates.append({
                    "guardrail": kind, "error_type": error_type, "cohort": cohort,
                    "fixed": fixed, "total": total, "skipped": skipped,
                    "fix_rate": fixed / total if total else None,
                })
    rows = []
    for error_type, ids in plan["ensemble_errors"].items():
        for case_id in ids:
            if case_id in missing:
                continue
            outcomes = {kind: labels[kind].get(case_id, (None, None)) for kind in GUARDRAILS}
            rows.append({
                "case_id": case_id,
                "state": rows_by_id[case_id]["prompt"],
                "error_type": error_type,
                "labels": {kind: outcome[0] for kind, outcome in outcomes.items()},
                "update_cohort": {kind: outcome[1] for kind, outcome in outcomes.items()},
                **({"router_state": router_states[case_id]} if router_states is not None else {}),
            })
    return rows, rates


def profile_metadata(
    split_fingerprint: str, s0_fingerprints: dict[str, str], *, stateful: bool = False,
    guardagent_generator: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "label_recipe": LABEL_RECIPE,
        "router_schema_version": SCHEMA_VERSION if stateful else LEGACY_SCHEMA_VERSION,
        "split_fingerprint": split_fingerprint,
        "s0_fingerprints": s0_fingerprints,
        "primary_vote": PRIMARY_VOTE,
        **({"guardagent_generator": guardagent_generator} if guardagent_generator is not None else {}),
    }


def load_profile(path: Path, metadata: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = path.read_bytes()
    profile = json.loads(raw)
    if profile.get("metadata") != metadata:
        raise ValueError("stale router profile; score E with the current S0, split, and generator")
    return profile["plan"], {**metadata, "profile_sha256": hashlib.sha256(raw).hexdigest()}


def label_dataset_hashes(data_dir: Path) -> dict[str, str]:
    return {name: file_sha256(data_dir / f"{name}.jsonl") for name in ("train", "validation")}


def current_label_provenance(data_dir: Path, profile_path: Path, metadata: dict[str, Any]) -> dict[str, Any] | None:
    try:
        _, provenance = load_profile(profile_path, metadata)
        provenance["label_dataset_sha256"] = label_dataset_hashes(data_dir)
        marker = json.loads((data_dir / "provenance.json").read_bytes())
    except (OSError, ValueError):
        return None
    return provenance if marker == provenance else None


def completed_label_dataset(router_dir: Path, done: dict[str, Any]) -> bool:
    try:
        return done.get("label_dataset_sha256") == label_dataset_hashes(router_dir / "data")
    except OSError:
        return False
