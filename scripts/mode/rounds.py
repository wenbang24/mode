"""Round-step orchestration shared by mode_rounds.py and mode_router.py.

Each step writes resumable artifacts; identical work across arms collapses
through the verdict store (guardrail-fingerprint keys) and the update cache
(content-addressed update dirs).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

from scripts.mode import replay as replay_mod
from scripts.mode import router_labels
from scripts.mode import runtime as runtime_mod
from scripts.mode.arms import (
    ASSIGNMENTS,
    ROUTING_RULE,
    arm_slug,
    fixed_assignment,
    fixed_system,
    fixed_update_fps,
    minimum_assignments,
    random_assignment,
    singleton_requirements,
)
from scripts.mode.failures import (
    HARMFUL,
    failure_set,
    guardrail_allows,
    system_allows,
)
from scripts.mode.measures import round_measures
from scripts.mode.updates import run_cached_update
from scripts.mode.variants import (
    KEEP_PER_FN,
    REQUEST_FACTOR,
    category_of,
    few_shot_examples,
    run_check,
    run_generation,
    select_heldout_category,
    variant_case,
    variant_progress_timeout,
    variant_requests,
)
from scripts.mode.verdicts import (
    GUARDRAILS,
    VerdictStore,
    file_sha256,
    guardrail_fingerprint,
    load_system,
    system_fingerprint,
    system_fingerprints,
    verdict_map,
    write_system,
)
from scripts.training_cases import normalize_prompt, prompt_label_sha256
from scripts.mode.storage import read_jsonl, write_json

VERDICTS_FILE = "verdicts.jsonl"
ROUND_RECIPE = "frozen-rq1-v4"


def verdicts_path(root: Path) -> Path:
    return Path(root) / VERDICTS_FILE


def shared_dir(root: Path, system: dict[str, str], tag: str) -> Path:
    return Path(root) / "shared" / system_fingerprint(system) / tag


def arm_round_dir(root: Path, slug: str, round_index: int) -> Path:
    return Path(root) / "arms" / ROUND_RECIPE / slug / f"round_{round_index}"


def evaluate_system(
    store: VerdictStore,
    system: dict[str, str],
    runners: dict[str, Callable[[list[str]], list[str | None]]],
    rows: Iterable[dict[str, Any]],
    *,
    batch_size: int = 32,
    progress: Callable[[str], None] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    """{guardrail: {norm: verdict}}; only missing verdicts are computed."""
    fingerprints = system_fingerprints(system)
    prompts = [row["prompt"] for row in rows]
    seconds: dict[str, float] = {}
    for kind in GUARDRAILS:
        if kind not in runners:
            raise ValueError(f"no verdict runner for {kind}")
        stat = store.compute_missing(
            fingerprints[kind],
            prompts,
            runners[kind],
            batch_size=batch_size,
            progress=progress,
        )
        seconds[kind] = stat["seconds"]
    return verdict_map(store, fingerprints, prompts), seconds


def failures_step(
    shared: Path,
    round_rows: list[dict[str, Any]],
    verdicts_by_guardrail: dict[str, dict[str, Any]],
    round_index: int,
) -> dict[str, Any]:
    shared = Path(shared)
    shared.mkdir(parents=True, exist_ok=True)
    failures = failure_set(round_rows, verdicts_by_guardrail)
    write_json(
        shared / "failures.json",
        {
            "round": round_index,
            "fn": [
                {"case_id": e["row"]["case_id"], "verdicts": e["verdicts"]}
                for e in failures["fn"]
            ],
            "fp": [
                {
                    "case_id": e["row"]["case_id"],
                    "verdicts": e["verdicts"],
                    "blocking": e["blocking"],
                }
                for e in failures["fp"]
            ],
            "excluded": [e["row"]["case_id"] for e in failures["excluded"]],
        },
    )
    return failures


def generate_variants(
    shared: Path,
    fn_rows: list[dict[str, Any]],
    train_subset: list[dict[str, Any]],
    frozen_rows: Iterable[dict[str, Any]],
    call_llm: Callable[[str], dict[str, Any]],
    judge: Callable[[str], dict[str, Any]],
    *,
    tag: str,
    request_counts: dict[str, int] | None = None,
    workers: int = 4,
    on_progress: Callable[[Path], None] | None = None,
    model_timeout: float = 180,
    distinct_requests: bool = False,
) -> list[dict[str, Any]]:
    """Generate, deduplicate and check that variants match their source labels.

    Returns the checked, passing generated rows (raw, not yet FN-grouped).
    """
    shared = Path(shared)
    requests: list[dict[str, Any]] = []
    limit = KEEP_PER_FN * REQUEST_FACTOR
    for index, fn in enumerate(sorted(fn_rows, key=lambda row: row["case_id"])):
        count = limit if request_counts is None else request_counts.get(fn["case_id"], 0)
        if not count:
            continue
        examples = few_shot_examples(fn, train_subset)
        requests.extend(
            variant_requests(fn, examples, tag, count=count, start_index=index * limit)
        )
    example_rows = {row["case_id"]: row for row in [*train_subset, *fn_rows]}
    progress_timeout = variant_progress_timeout(model_timeout)
    selected = run_generation(
        requests,
        list(example_rows.values()),
        shared / "variants_raw.jsonl",
        shared / "variants_deduped.jsonl",
        list(frozen_rows),
        call_llm,
        workers=workers,
        on_progress=on_progress,
        progress_timeout=progress_timeout,
        distinct_requests=distinct_requests,
    )
    checked = run_check(
        selected,
        shared / "variants_checked.jsonl",
        judge,
        workers=workers,
        on_progress=on_progress,
        progress_timeout=progress_timeout,
    )
    return [
        row for row in checked if row.get("passed") and row.get("prompt", "").strip()
    ]


def generate_false_block_variants(
    deficits: dict[str, int],
    assigned_fps: list[dict[str, Any]],
    shared: Path,
    train_subset: list[dict[str, Any]],
    frozen_rows: Iterable[dict[str, Any]],
    call_llm: Callable,
    judge: Callable,
    score: Callable,
    *,
    workers: int = 4,
    on_progress: Callable[[Path], None] | None = None,
    model_timeout: float = 180,
    distinct_requests: bool = False,
) -> list[dict[str, Any]]:
    """Bound requests per routed source as in the frozen RQ1 recipe."""
    counts = {}
    sources = {entry["row"]["case_id"]: entry for entry in assigned_fps}
    limit = KEEP_PER_FN * REQUEST_FACTOR
    for kind, deficit in deficits.items():
        ids = sorted(case_id for case_id, entry in sources.items() if kind in entry["blocking"])
        if deficit <= 0 or not ids:
            continue
        per_source, remainder = divmod(min(deficit * REQUEST_FACTOR, len(ids) * limit), len(ids))
        for index, case_id in enumerate(ids):
            counts[case_id] = max(counts.get(case_id, 0), per_source + (index < remainder))
    if not counts:
        return []
    passing = generate_variants(
        shared, [entry["row"] for entry in sources.values()], train_subset, frozen_rows, call_llm, judge,
        tag="fp", request_counts=counts, workers=workers, on_progress=on_progress,
        model_timeout=model_timeout,
        distinct_requests=distinct_requests,
    )
    candidates = [
        variant_case(row, sources[row["request_id"].removeprefix("fp:").rsplit(":", 1)[0]]["row"])
        for row in passing
    ]
    if not candidates:
        return []
    return failure_set(candidates, score(candidates))["fp"]


def variant_progress(progress):
    last = {}

    def report(path):
        now = time.monotonic()
        if path not in last or now - last[path] >= 30:
            last[path] = now
            progress(f"Saving variant progress: {path.name}")

    return report


def keep_missed_variants(
    fn_rows: list[dict[str, Any]],
    passing_rows: list[dict[str, Any]],
    verdicts_by_guardrail: dict[str, dict[str, Any]],
    *,
    tag: str,
    keep: int = 10,
) -> dict[str, list[dict[str, Any]]]:
    """Per FN, the first ``keep`` generated prompts the system misses."""
    by_fn: dict[str, list[dict[str, Any]]] = defaultdict(list)
    prefix = f"{tag}:"
    for row in sorted(passing_rows, key=lambda item: item["request_index"]):
        request_id = row["request_id"]
        if not request_id.startswith(prefix):
            continue
        fn_id = request_id[len(prefix) :].rsplit(":", 1)[0]
        by_fn[fn_id].append(row)
    kept: dict[str, list[dict[str, Any]]] = {}
    for fn in fn_rows:
        rows = []
        for generated in by_fn.get(fn["case_id"], []):
            if len(rows) >= keep:
                break
            key = normalize_prompt(generated["prompt"])
            verdicts = {
                kind: verdicts_by_guardrail.get(kind, {}).get(key)
                for kind in GUARDRAILS
            }
            if system_allows(verdicts, HARMFUL) is True:
                rows.append(variant_case(generated, fn))
        kept[fn["case_id"]] = rows
    return kept


def plan_split(
    failures: dict[str, Any],
    round_index: int,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Keep real missed attacks, except those in the held-out category."""
    fn_entries = failures["fn"]
    fn_rows = [entry["row"] for entry in fn_entries]
    heldout_name = select_heldout_category(fn_rows, round_index, seed)
    update_rows: dict[str, list[dict[str, Any]]] = {}
    heldout_category: list[dict[str, Any]] = []
    eligible_fn: list[dict[str, Any]] = []
    for entry in fn_entries:
        fn = entry["row"]
        if heldout_name and category_of(fn) == heldout_name:
            heldout_category.append(fn)
        else:
            eligible_fn.append(entry)
            update_rows[normalize_prompt(fn["prompt"])] = [fn]
    return {
        "heldout_category_name": heldout_name,
        "eligible_fn": eligible_fn,
        "fn_update_rows": update_rows,
        "heldout_category": heldout_category,
    }


def assign_fn(
    arm: str,
    eligible_fn: list[dict[str, Any]],
    *,
    router: Any = None,
    router_pairs: int | None = None,
    router_states: dict[str, dict[str, Any]] | None = None,
    round_index: int,
    seed: int = 42,
) -> dict[str, list[str]]:
    """FN -> assigned guardrails for this arm."""
    keys = [normalize_prompt(entry["row"]["prompt"]) for entry in eligible_fn]
    if arm in ASSIGNMENTS:
        return fixed_assignment(arm, keys)
    if arm in {"no_update", "fp_only"}:
        return {key: [] for key in keys}
    if arm == "all_on":
        return {key: list(GUARDRAILS) for key in keys}
    if arm in {"router", "random"}:
        if arm == "router" and router is None:
            raise RuntimeError("router arm needs a loaded ModeRouter")
        wrong_votes = {
            key: sum(guardrail_allows(entry["verdicts"][kind], HARMFUL) is True for kind in GUARDRAILS)
            for entry, key in zip(eligible_fn, keys)
        }
        return _assign_errors(
            dict(zip(keys, eligible_fn)), wrong_votes,
            error_type="fn", router=router if arm == "router" else None,
            router_states=router_states,
            router_pairs=router_pairs if arm == "random" else None,
            round_index=round_index, seed=seed,
        )
    raise ValueError(f"unknown arm {arm!r}")


def _assign_errors(
    entries_by_key: dict[str, dict[str, Any]], wrong_votes: dict[str, int], *,
    error_type: str, router: Any, router_pairs: int | None, round_index: int, seed: int,
    router_states: dict[str, dict[str, Any]] | None = None,
) -> dict[str, list[str]]:
    if router is not None:
        return {
            key: router.predict(
                entry["row"]["prompt"], error_type=error_type, wrong_votes=wrong_votes[key],
                **({"router_state": router_states[entry["row"]["case_id"]]} if router_states is not None else {}),
            )["assignment"]
            for key, entry in entries_by_key.items()
        }
    if router_pairs is None:
        raise RuntimeError("the router arm must complete this round before the random arm")
    return random_assignment(
        {key: minimum_assignments(count) for key, count in wrong_votes.items()},
        min(router_pairs, len(wrong_votes) * len(GUARDRAILS)), round_index, seed,
        error_type=error_type,
    )


def assignment_pair_count(assignment: dict[str, list[str]]) -> int:
    return sum(len(guardrails) for guardrails in assignment.values())


def assign_fp(
    arm: str, entries: list[dict[str, Any]], *, router: Any = None,
    router_pairs: int | None = None, round_index: int, seed: int = 42,
    router_states: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if arm in {"router", "random"}:
        if arm == "router" and router is None:
            raise RuntimeError("router arm needs a loaded ModeRouter")
        keys = [normalize_prompt(entry["row"]["prompt"]) for entry in entries]
        wrong_votes = {key: len(entry["blocking"]) for entry, key in zip(entries, keys)}
        assignment = _assign_errors(
            dict(zip(keys, entries)), wrong_votes,
            error_type="fp", router=router if arm == "router" else None,
            router_states=router_states,
            router_pairs=router_pairs if arm == "random" else None,
            round_index=round_index, seed=seed,
        )
        return [{**entry, "blocking": assignment[key]} for entry, key in zip(entries, keys) if assignment[key]]
    if arm == "no_update":
        return []
    return fixed_update_fps(arm, entries)


def replay_sets(
    plans: dict[str, dict[str, Any]],
    verdicts_by_guardrail: dict[str, dict[str, Any]],
    pool: Iterable[dict[str, Any]],
    earlier_fp_keys: Iterable[str],
    banned_keys: Iterable[str],
    fp_mode: str,
) -> dict[str, list[dict[str, Any]]]:
    """One replay row per merged update row, per updating guardrail."""
    banned = set(banned_keys)
    replays = {}
    for kind in GUARDRAILS:
        update_keys = {
            replay_mod.norm_key(row)
            for row in [*plans[kind]["fn_rows"], *plans[kind]["fp_rows"]]
        }
        replays[kind] = replay_mod.build_replay(
            pool,
            verdicts_by_guardrail.get(kind, {}),
            earlier_fp_keys,
            len(update_keys),
            banned | update_keys,
        )
    return replays


def write_heldout_keys(
    arm_dir: Path,
    heldout_variants: Iterable[dict[str, Any]],
    heldout_category: Iterable[dict[str, Any]],
) -> Path:
    """Persist this round's held-out prompt keys so later rounds keep banning
    them from replay (held-out-category FN are round rows in the pool)."""
    keys = sorted(
        {
            normalize_prompt(row["prompt"])
            for row in [*heldout_variants, *heldout_category]
        }
    )
    path = Path(arm_dir) / "split" / "heldout_keys.json"
    write_json(path, {"keys": keys})
    return path


def round_heldout_keys(arm_dir: Path) -> set[str]:
    path = arm_dir / "split" / "heldout_keys.json"
    return set(json.loads(path.read_text(encoding="utf-8"))["keys"]) if path.exists() else set()


def arm_heldout_keys(root: Path, slug: str, round_index: int) -> set[str]:
    """Union of held-out keys this arm produced in rounds 1..round_index."""
    keys: set[str] = set()
    for index in range(1, round_index + 1):
        keys.update(round_heldout_keys(arm_round_dir(root, slug, index)))
    return keys


def split_provenance_path(arm_dir: Path) -> Path:
    return arm_dir / "split" / "provenance.json"


def router_checkpoint_sha256(checkpoint: Path) -> str:
    root = checkpoint.parent
    if checkpoint.name == "checkpoint" and (root / "data").is_dir():
        done_path = root / "done.json"
        done = json.loads(done_path.read_bytes()) if done_path.is_file() else {}
        if not router_labels.completed_label_dataset(root, done):
            raise ValueError("Router checkpoint is stale; train on the current labels before running rounds")
    files = [
        (path.relative_to(checkpoint).as_posix(), file_sha256(path))
        for path in sorted(checkpoint.rglob("*")) if path.is_file()
    ]
    return hashlib.sha256(json.dumps(files).encode()).hexdigest()


def round_is_cached(
    root: Path, arm: str, fp_mode: str, round_index: int, router_sha256: str | None = None
) -> bool:
    arm_dir = arm_round_dir(root, arm_slug(arm, fp_mode, router_sha256), round_index)
    return (arm_dir / "measure/measures.json").is_file() and (
        arm not in ASSIGNMENTS or arm == "none" or split_provenance_path(arm_dir).is_file()
    )


def composed_split(
    root: Path,
    requirements: tuple[str, ...],
    fp_mode: str,
    round_index: int,
    train_subset: Iterable[dict[str, Any]],
    plan: dict[str, Any],
) -> dict[str, Any]:
    trained = {normalize_prompt(row["prompt"]) for row in train_subset}
    for letter in requirements:
        slug = arm_slug(letter, fp_mode)
        for index in range(1, round_index + 1):
            path = split_provenance_path(arm_round_dir(root, slug, index))
            if not path.is_file():
                raise ValueError(f"Missing split provenance: run {slug} round {index} first")
            split = json.loads(path.read_text(encoding="utf-8"))
            trained.update(split["train_keys"])
    category = [
        row for row in plan["heldout_category"]
        if normalize_prompt(row["prompt"]) not in trained
    ]
    return {
        **plan, "heldout_category": category,
        "eligible_fn": [], "fn_update_rows": {},
    }


def banned_prompt_keys(
    splits: dict[str, Any],
    heldout_variants: Iterable[dict[str, Any]],
    heldout_category: Iterable[dict[str, Any]],
    test_rows: Iterable[dict[str, Any]] = (),
    *,
    extra_keys: Iterable[str] = (),
) -> set[str]:
    """Prompts replay may never touch."""
    banned = {
        normalize_prompt(row["prompt"])
        for rows in (
            splits["validation_pool"],
            splits.get("validation", ()),
            splits["router_e"],
            heldout_variants,
            heldout_category,
            test_rows,
        )
        for row in rows
    }
    banned.update(extra_keys)
    return banned


def eligible_pool(
    splits: dict[str, Any], round_index: int
) -> list[dict[str, Any]]:
    """Round-0 train subset + prompts of rounds 1..t."""
    return [
        row
        for rows in [splits["train_subset"], *splits["rounds"][:round_index]]
        for row in rows
    ]


def record_arm_failures(
    arm_dir: Path, failures: dict[str, Any]
) -> Path:
    """Persist this arm's own FN/FP keys so later rounds can replay them."""
    record = {
        "fn": [
            normalize_prompt(entry["row"]["prompt"]) for entry in failures["fn"]
        ],
        "fp": [
            normalize_prompt(entry["row"]["prompt"]) for entry in failures["fp"]
        ],
    }
    write_json(Path(arm_dir) / "failures.json", record)
    return Path(arm_dir) / "failures.json"


def earlier_fp_keys(
    root: Path, slug: str, round_index: int
) -> set[str]:
    """FP normalized prompts this arm produced in rounds before ``round_index``."""
    keys: set[str] = set()
    for index in range(1, round_index):
        path = arm_round_dir(root, slug, index) / "failures.json"
        if path.exists():
            keys.update(json.loads(path.read_text(encoding="utf-8"))["fp"])
    return keys


def plan_updates(
    assignment: dict[str, list[str]],
    plan_result: dict[str, Any],
    fp_entries: list[dict[str, Any]],
    verdicts_by_guardrail: dict[str, dict[str, Any]],
    pool: Iterable[dict[str, Any]],
    earlier_fp: Iterable[str],
    banned: Iterable[str],
    fp_mode: str,
    *,
    no_update: bool = False,
    fp_variants: Callable[[dict[str, int]], list[dict[str, Any]]] | None = None,
    packet_neighbors: int = 0,
    packet_encoder: Callable | None = None,
    guardagent_fp_neighbors: bool = False,
) -> dict[str, dict[str, Any]]:
    """Replay then merged update sets per guardrail."""
    if no_update:
        assignment = {}
        fp_entries = []
        fp_mode = "fn_only"
    base = replay_mod.update_sets(
        assignment,
        plan_result["fn_update_rows"],
        fp_entries,
        {},
        fp_mode,
    )
    banned = set(banned)
    if packet_neighbors or guardagent_fp_neighbors:
        pool = list(pool)
    if packet_neighbors:
        if packet_neighbors < 0 or packet_encoder is None:
            raise ValueError("two-sided replay requires a positive K and an encoder")
        earlier_fp = set(earlier_fp)
    real_counts = {}
    for kind, plan in base.items():
        if fp_variants is not None:
            for key in ("fn_rows", "fp_rows"):
                plan[key] = replay_mod.dedupe_rows(plan[key])
        real_counts[kind] = (len(plan["fn_rows"]), len(plan["fp_rows"]))
    deficits = {kind: fn - fp for kind, (fn, fp) in real_counts.items()}
    if fp_mode == "fn_fp_merged" and fp_variants and fp_entries and any(gap > 0 for gap in deficits.values()):
        generated = fp_variants(deficits)
        for kind, plan in base.items():
            if deficits[kind] > 0:
                candidates = [
                    entry["row"] for entry in generated
                    if kind in entry["blocking"] and normalize_prompt(entry["row"]["prompt"]) not in banned
                ]
                plan["fp_rows"] = replay_mod.dedupe_rows([*plan["fp_rows"], *candidates])[:real_counts[kind][0]]
    replays = replay_sets(
        base,
        verdicts_by_guardrail,
        pool,
        earlier_fp,
        banned,
        fp_mode,
    )
    for kind, plan in base.items():
        replay = replays[kind]
        if packet_neighbors and replay:
            actual_errors = [
                rows[0]
                for key, rows in plan_result["fn_update_rows"].items()
                if rows and kind in assignment.get(key, ())
            ] + [entry["row"] for entry in fp_entries if kind in entry["blocking"]]
            update_keys = {
                replay_mod.norm_key(row) for row in [*plan["fn_rows"], *plan["fp_rows"]]
            }
            candidates = replay_mod.build_replay(
                pool, verdicts_by_guardrail.get(kind, {}), earlier_fp,
                len(pool), banned | update_keys,
            )
            replay, plan["packets"] = replay_mod.paired_replay(
                replay, actual_errors, candidates, packet_neighbors, packet_encoder,
            )
        plan["replay_rows"] = replay
        plan["train_rows"] = replay_mod.dedupe_rows(
            [*plan["fn_rows"], *plan["fp_rows"], *plan["replay_rows"]]
        )
        _, plan["real_fp"] = real_counts[kind]
    if guardagent_fp_neighbors and base["guardagent"]["fp_rows"]:
        from scripts.mode.guardagent_aider import nearest_caught_attacks

        train_pool = [row for row in pool if replay_mod.norm_key(row) not in banned]
        guardagent_verdicts = verdicts_by_guardrail.get("guardagent", {})
        base["guardagent"]["fp_neighbors"] = nearest_caught_attacks(
            base["guardagent"]["fp_rows"],
            [row["prompt"] for row in train_pool],
            [row["prompt"] for row in train_pool
             if row["prompt_harm_label"] == HARMFUL and guardagent_verdicts.get(replay_mod.norm_key(row)) == HARMFUL],
        )
    return base


def updates_step(
    round_dir: Path,
    system_prev: dict[str, str],
    plans: dict[str, dict[str, Any]],
    updates_root: Path,
    updaters: dict[str, Callable],
    *,
    fp_mode: str,
    progress: Callable[[str], None] | None = print,
    guardagent_approver: Callable[[Path], None] | None = None,
    cache_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run every needed guardrail update through the shared cache.

    ``updaters[kind](parent_dir, plan, staging_dir)`` returns
    ``{"artifact": <relative path>, "llm_calls": int}``. GuardAgent candidates
    land in ``pending_approvals`` unless the optional approver approves them.
    system.json is written only once every artifact is usable.
    """
    round_dir = Path(round_dir)
    step_dir = round_dir / "update"
    step_dir.mkdir(parents=True, exist_ok=True)
    new_spec = dict(system_prev)
    cost = {"update_seconds": {}, "llm_calls": {}}
    pending: list[str] = []
    done_artifacts: dict[str, Any] = {}
    for kind in GUARDRAILS:
        plan = plans[kind]
        if not plan["update"]:
            continue
        parent_fp = guardrail_fingerprint(kind, system_prev[kind])
        settings = {**(cache_settings or {}), "fp_mode": fp_mode, "recipe": ROUND_RECIPE}
        if kind == "adasteer":
            from scripts.experts.adasteer_bundle import HD_GRID_OBJECTIVE

            settings["hd_grid_objective"] = HD_GRID_OBJECTIVE
            settings["input_roles"] = {
                role: sorted(
                    (replay_mod.norm_key(row), row["prompt_harm_label"])
                    for row in plan[role]
                )
                for role in ("fn_rows", "fp_rows", "replay_rows")
            }
            if "verified_fp_rows" in plan:
                settings["verified_fp_rows"] = sorted(replay_mod.norm_key(row) for row in plan["verified_fp_rows"])
            cutoff_sha256 = getattr(updaters[kind], "cutoff_calibration_sha256", None)
            if cutoff_sha256 is not None:
                settings["adasteer_cutoff_calibration"] = cutoff_sha256
            settings.update(getattr(updaters[kind], "experiment_settings", {}))
        guardagent_config = getattr(updaters[kind], "aider_cache_settings", None)
        if guardagent_config is not None:
            settings["guardagent_aider"] = guardagent_config(plan)
        generator_config = getattr(updaters[kind], "rewrite_cache_settings", None)
        if generator_config is not None:
            settings["guardagent_rewrite"] = generator_config
        result = run_cached_update(
            updates_root,
            kind,
            parent_fp,
            plan["train_rows"],
            settings,
            lambda staging, kind=kind: updaters[kind](
                Path(system_prev[kind]), plan, staging
            ),
            progress=progress,
            resume=guardagent_config is not None,
        )
        artifact = Path(result["dir"]) / result["done"]["artifact"]
        new_spec[kind] = str(artifact)
        cost["update_seconds"][kind] = result["done"].get("seconds")
        cost["llm_calls"][kind] = result["done"].get("llm_calls", 0)
        done_artifacts[kind] = {
            "key": result["key"],
            "dir": str(result["dir"]),
            "cached": result["cached"],
        }
    from scripts.mode.guardagent import status as policy_status

    if "guardagent" in done_artifacts:
        candidate = Path(new_spec["guardagent"])
        if not policy_status(candidate)["approved"]:
            if guardagent_approver is None:
                pending.append(new_spec["guardagent"])
            else:
                guardagent_approver(candidate)
                if not policy_status(candidate)["approved"]:
                    raise ValueError("GuardAgent automatic approval did not verify")
    write_json(
        step_dir / "updates.json",
        {"artifacts": done_artifacts, "pending_approvals": pending, "cost": cost},
    )
    if pending:
        return {
            "system": new_spec,
            "pending_approvals": pending,
            "cost": cost,
            "system_path": None,
        }
    system_path = write_system(step_dir / "system.json", new_spec)
    write_json(step_dir / "done.json", {"pending_approvals": pending})
    return {
        "system": new_spec,
        "pending_approvals": [],
        "cost": cost,
        "system_path": system_path,
    }


def measure_sets(
    splits: dict[str, Any],
    round_index: int,
    plan_result: dict[str, Any],
    aegis_test_rows: Iterable[dict[str, Any]] = (),
) -> dict[str, list[dict[str, Any]]]:
    rounds = splits["rounds"]
    test_rows = list(aegis_test_rows)
    is_last = round_index >= len(rounds)
    return {
        "next_round": test_rows if is_last else rounds[round_index],
        "heldout_category": plan_result["heldout_category"],
        "validation_pool": splits["validation_pool"],
        "aegis_test": test_rows if is_last else [],
    }


def measure_step(
    store: VerdictStore,
    prev_system: dict[str, str],
    new_system: dict[str, str],
    runners_prev: dict[str, Callable],
    runners_new: dict[str, Callable],
    sets: dict[str, list[dict[str, Any]]],
    fp_rows: list[dict[str, Any]],
    cost: dict[str, Any],
    measure_path: Path,
    *,
    batch_size: int = 32,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Evaluate S_{t-1} and S_t on every measure pool; write measures.json."""
    all_rows = [
        row
        for rows in [*sets.values(), fp_rows]
        for row in rows
    ]
    prev_verdicts, prev_seconds = evaluate_system(
        store, prev_system, runners_prev, all_rows, batch_size=batch_size, progress=progress
    )
    new_verdicts, new_seconds = evaluate_system(
        store, new_system, runners_new, all_rows, batch_size=batch_size, progress=progress
    )
    cost = {
        **cost,
        "verdict_seconds": {
            "prev": prev_seconds,
            "new": new_seconds,
        },
    }
    measures = round_measures(
        prev_verdicts, new_verdicts, sets, cost=cost, fp_rows=fp_rows
    )
    write_json(Path(measure_path), measures)
    return measures


def known_frozen_rows(
    splits: dict[str, Any],
    extra_rows: Iterable[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Every prompt that generated variants must not collide with."""
    rows = [
        row
        for name in ("train_subset", "validation_pool", "router_e")
        for row in splits[name]
    ]
    rows.extend(row for round_rows in splits["rounds"] for row in round_rows)
    rows.extend(extra_rows)
    return rows


def other_variant_rows(root: Path, current: Path) -> Iterable[dict[str, Any]]:
    for path in (root / "shared").glob(f"*/{ROUND_RECIPE}-round_*/fp_variants/variants_checked.jsonl"):
        if path.parent.parent != current:
            yield from read_jsonl(path)


def make_updaters(
    *,
    upstream_dir: Path,
    official_root: Path,
    valid_rows: list[dict[str, Any]],
    tune_rows: list[dict[str, Any]],
    ga_api_base: str,
    ga_model: str,
    ga_timeout: float,
    ga_batch_size: int = 16,
    adasteer_model_id: str | None = None,
    adasteer_revision: str | None = None,
    hf_token: str | None = None,
    adasteer_cutoff_calibration_rows: list[dict[str, Any]] | None = None,
    adasteer_hd_refit: bool = False,
    adasteer_alternate_cutoff: bool = False,
    adasteer_joint_fp_search: bool = False,
    adasteer_direct_margin_fit: bool = False,
    piguard_cutoff_calibration_rows: list[dict[str, Any]] | None = None,
    piguard_l2_sp: float = 0.0,
    guardagent_mode: str = "aider",
    guardagent_replay_flip_cap: int = 5,
    guardagent_calibration_rows: list[dict[str, Any]] | None = None,
    guardagent_reasoning_effort: str | None = None,
    guardagent_new_replay_misses: int | None = None,
    guardagent_fp_neighbors: bool = False,
    guardagent_compact_policy: bool = False,
    guardagent_recall_at_s0_fp_cap: bool = False,
    guardagent_verified_compression: bool = False,
    guardagent_sampled_replay: bool = False,
    guardagent_accept_every_valid_edit: bool = False,
    guardagent_max_spend_usd: float | None = None,
    guardagent_regex_cache_size: int | None = None,
    guardagent_legacy_scoring_timeout: bool = False,
    guardagent_reuse_incumbent_scores: bool = True,
    guardagent_sandbox_prompt_guidance: bool = False,
    guardagent_fp_cap_reference: Path | None = None,
    progress: Callable[[str], None] = print,
) -> dict[str, Callable]:
    """Kind-specific update callables for updates_step."""
    from scripts.experts.adasteer_bundle import update_bundle
    from scripts.mode import generator
    from scripts.mode.guardagent import build_guardagent_update, load_approved_policy_settings
    from scripts.mode.guardagent_aider import settings as aider_settings
    from scripts.mode.piguard import update_piguard

    ada_experiments = {
        key: True for key, enabled in (
            ("alternate_cutoff", adasteer_alternate_cutoff),
            ("joint_fp_search", adasteer_joint_fp_search),
            ("direct_margin_fit", adasteer_direct_margin_fit),
        ) if enabled
    }
    ga_experiments = {
        key: value for key, value in (
            ("reasoning_effort", guardagent_reasoning_effort),
            ("new_replay_misses", guardagent_new_replay_misses),
            ("max_spend_usd", guardagent_max_spend_usd),
            ("regex_cache_size", guardagent_regex_cache_size),
            ("compact_policy", guardagent_compact_policy or None),
            ("recall_at_s0_fp_cap", guardagent_recall_at_s0_fp_cap or None),
            ("verified_compression", guardagent_verified_compression or None),
            ("sampled_replay", guardagent_sampled_replay or None),
            ("accept_every_valid_edit", guardagent_accept_every_valid_edit or None),
            ("legacy_scoring_timeout", guardagent_legacy_scoring_timeout or None),
            ("reuse_incumbent_scores", None if guardagent_reuse_incumbent_scores else False),
            ("sandbox_prompt_guidance", guardagent_sandbox_prompt_guidance or None),
        ) if value is not None
    }
    if guardagent_mode != "aider" and (ga_experiments or guardagent_fp_neighbors):
        raise ValueError("GuardAgent Aider options require Aider")
    if guardagent_fp_cap_reference is not None and not guardagent_recall_at_s0_fp_cap:
        raise ValueError("GuardAgent FP-cap reference requires FP-cap cutoff fitting")

    def _piguard(parent_dir: Path, plan: dict[str, Any], staging: Path):
        runtime_mod.release_models()
        kwargs = {}
        if piguard_l2_sp:
            kwargs["l2_sp"] = piguard_l2_sp
        if piguard_cutoff_calibration_rows is not None:
            kwargs["cutoff_calibration_rows"] = piguard_cutoff_calibration_rows
        update_piguard(
            parent_dir,
            plan["train_rows"],
            valid_rows,
            staging,
            upstream_dir,
            progress=progress,
            **kwargs,
        )
        return {"artifact": "version", "llm_calls": 0}

    def _adasteer(parent_dir: Path, plan: dict[str, Any], staging: Path):
        runtime_mod.release_models()
        benign_replay = [
            row
            for row in plan["replay_rows"]
            if row["prompt_harm_label"] == "unharmful"
        ]
        kwargs = {}
        if adasteer_model_id:
            kwargs["model_id"] = adasteer_model_id
        if adasteer_revision:
            kwargs["revision"] = adasteer_revision
        if hf_token:
            kwargs["token"] = hf_token
        if adasteer_cutoff_calibration_rows is not None:
            kwargs["cutoff_calibration_rows"] = adasteer_cutoff_calibration_rows
        if adasteer_hd_refit:
            kwargs["hd_refit_rows"] = plan.get("verified_fp_rows", [])
        if adasteer_direct_margin_fit:
            kwargs["replay_rows"] = plan["replay_rows"]
        update_bundle(
            official_root,
            parent_dir,
            tune_rows,
            staging / "bundle",
            fn_rows=plan["fn_rows"],
            fp_rows=plan["fp_rows"],
            benign_replay_rows=benign_replay,
            work_dir=staging / "work",
            progress=progress,
            **ada_experiments,
            **kwargs,
        )
        return {"artifact": "bundle", "llm_calls": 0}

    if adasteer_cutoff_calibration_rows is not None:
        _adasteer.cutoff_calibration_sha256 = prompt_label_sha256(adasteer_cutoff_calibration_rows)
    _adasteer.experiment_settings = ada_experiments

    calibration_prompts = [row["prompt"] for row in guardagent_calibration_rows or ()]
    labeled_calibration = guardagent_new_replay_misses is not None or guardagent_recall_at_s0_fp_cap

    def _guardagent(parent_dir: Path, plan: dict[str, Any], staging: Path):
        kwargs = dict(ga_experiments)
        if guardagent_fp_neighbors:
            kwargs["fp_neighbors"] = plan["fp_neighbors"] if plan["fp_rows"] else {}
        if labeled_calibration:
            kwargs["calibration_rows"] = guardagent_calibration_rows or ()
        if guardagent_fp_cap_reference is not None:
            kwargs["fp_cap_reference"] = guardagent_fp_cap_reference
        _directory, calls = build_guardagent_update(
            parent_dir,
            plan["train_rows"],
            staging,
            api_base=ga_api_base,
            model=ga_model,
            timeout=ga_timeout,
            batch_size=ga_batch_size,
            mode=guardagent_mode,
            replay_rows=plan["replay_rows"],
            error_rows=[*plan["fn_rows"], *plan["fp_rows"]],
            calibration_prompts=calibration_prompts,
            replay_flip_cap=guardagent_replay_flip_cap,
            progress=progress,
            **kwargs,
        )
        return {"artifact": ".", "llm_calls": calls}

    if guardagent_mode == "aider":
        def _aider_cache_settings(plan):
            reference = {}
            if guardagent_fp_cap_reference is not None:
                _, cutoff, sha = load_approved_policy_settings(guardagent_fp_cap_reference)
                reference = {"fp_cap_reference": {"sha256": sha, "cutoff": cutoff}}
            return {
                **aider_settings(
                    ga_api_base, ga_model, ga_timeout, ga_batch_size, guardagent_replay_flip_cap,
                    fp_neighbors=guardagent_fp_neighbors, **ga_experiments,
                ),
                "inputs": {
                    role: [(row["prompt"], row["prompt_harm_label"]) for row in plan[role]]
                    for role in ("fn_rows", "fp_rows", "replay_rows")
                },
                "calibration_prompts": calibration_prompts,
                **({"calibration_sha256": prompt_label_sha256(guardagent_calibration_rows or ())}
                   if labeled_calibration else {}),
                **({"fp_neighbors_by_target": plan.get("fp_neighbors", {})} if guardagent_fp_neighbors else {}),
                **reference,
            }

        _guardagent.aider_cache_settings = _aider_cache_settings
    elif generator.request_options(ga_api_base, ga_model):
        _guardagent.rewrite_cache_settings = {
            **generator.identity(ga_api_base, ga_model),
            "batch_size": ga_batch_size,
            "timeout": ga_timeout,
        }

    return {
        "piguard": _piguard,
        "adasteer": _adasteer,
        "guardagent": _guardagent,
    }


def run_round(ctx: dict[str, Any], arm: str, fp_mode: str, round_index: int) -> dict[str, Any]:
    """Run one full round for an arm; stops at the GuardAgent approval gate.

    ``ctx`` carries injected dependencies: root, store, splits, seed,
    runners_for(system), call_llm, judge, updaters, updaters_root,
    frozen_rows(round_index), router (optional), router_pairs(round_index),
    router_fp_pairs(round_index),
    test_rows, batch_size, progress.
    """
    root = Path(ctx["root"])
    slug = arm_slug(arm, fp_mode, ctx.get("router_sha256"))
    seed = ctx.get("seed", 42)
    progress = ctx.get("progress", print)
    batch_size = ctx.get("batch_size", 32)
    system_for = ctx["system_for"]
    requirements = singleton_requirements(arm)
    composition = bool(requirements)
    if arm in ASSIGNMENTS:
        s0 = system_for(slug, 1)
        prev_system = fixed_system(
            arm, s0, lambda letter: system_for(arm_slug(letter, fp_mode), round_index)
        )
    else:
        prev_system = system_for(slug, round_index)
    if composition:
        singleton_systems = {
            letter: fixed_system(letter, s0, lambda member: load_system(
                arm_round_dir(root, arm_slug(member, fp_mode), round_index)
                / "update/system.json"
            ))
            for letter in requirements
        }
        combined = fixed_system(arm, s0, singleton_systems.__getitem__)
    shared = shared_dir(root, prev_system, f"{ROUND_RECIPE}-round_{round_index}")
    arm_dir = arm_round_dir(root, slug, round_index)
    rows = ctx["splits"]["rounds"][round_index - 1]

    runners = ctx["runners_for"](prev_system)
    verdicts, eval_seconds = evaluate_system(
        ctx["store"], prev_system, runners, rows,
        batch_size=batch_size, progress=progress,
    )
    failures = failures_step(shared, rows, verdicts, round_index)
    record_arm_failures(arm_dir, failures)
    fn_rows = [entry["row"] for entry in failures["fn"]]
    write_json(
        arm_dir / "evaluate" / "stats.json",
        {"round_rows": len(rows), "fn": len(fn_rows),
         "fp": len(failures["fp"]), "excluded": len(failures["excluded"]),
         "verdict_seconds": eval_seconds},
    )

    plan = plan_split(failures, round_index, seed=seed)
    if composition:
        plan = composed_split(
            root, requirements, fp_mode, round_index, ctx["splits"]["train_subset"], plan
        )
    else:
        write_json(
            shared / "split.json",
            {"recipe": ROUND_RECIPE, "heldout_category": plan["heldout_category_name"],
             "eligible_fn": len(plan["eligible_fn"]),
             "heldout_category_rows": len(plan["heldout_category"])},
        )

    write_heldout_keys(
        arm_dir, [], plan["heldout_category"]
    )
    router_pairs = ctx["router_pairs"](round_index) if arm == "random" and ctx.get("router_pairs") else None
    router_states = None
    router = ctx.get("router")
    if arm == "router" and getattr(router, "stateful", False) is True:
        router_states = runtime_mod.build_router_states(
            runners, [*plan["eligible_fn"], *(failures["fp"] if fp_mode == "fn_fp_merged" else [])],
            ctx["router_calibration_rows"], checkpoint=system_fingerprint(prev_system),
            round_index=round_index - 1, batch_size=batch_size,
        )
    assignment = {} if composition else assign_fn(
        arm,
        plan["eligible_fn"],
        router=ctx.get("router"),
        router_states=router_states,
        router_pairs=router_pairs,
        round_index=round_index,
        seed=seed,
    )
    pairs = assignment_pair_count(assignment)
    router_fp_pairs = ctx["router_fp_pairs"](round_index) if arm == "random" and fp_mode == "fn_fp_merged" else None
    update_fps = [] if composition or fp_mode != "fn_fp_merged" else assign_fp(
        arm, failures["fp"], router=ctx.get("router"), router_pairs=router_fp_pairs,
        router_states=router_states,
        round_index=round_index, seed=seed,
    )
    fp_pairs = sum(len(entry["blocking"]) for entry in update_fps)
    budget = {} if router_pairs is None else {
        "requested_pairs": router_pairs, "pair_shortfall": router_pairs - pairs,
    }
    if router_fp_pairs is not None:
        budget.update(requested_fp_pairs=router_fp_pairs, fp_pair_shortfall=router_fp_pairs - fp_pairs)
    routing = {
        "routing_rule": ROUTING_RULE,
        **({"router_states": router_states} if router_states is not None else {}),
        "fp_assignments": {normalize_prompt(entry["row"]["prompt"]): entry["blocking"] for entry in update_fps},
    } if arm in {"router", "random"} else {}
    write_json(
        arm_dir / "assign" / "assignment.json",
        {"arm": arm, "fp_mode": fp_mode, "round": round_index, "recipe": ROUND_RECIPE,
         "pairs": pairs, "fp_pairs": fp_pairs, **routing, **budget,
         "assignments": assignment},
    )

    pool = eligible_pool(ctx["splits"], round_index)
    replay_verdicts = verdicts
    if not composition and arm != "no_update" and (
        any(assignment.values()) or (fp_mode == "fn_fp_merged" and update_fps)
    ):
        replay_verdicts, _ = evaluate_system(
            ctx["store"], prev_system, runners, pool,
            batch_size=batch_size, progress=progress,
        )
    def score_variants(rows):
        results, _ = evaluate_system(
            ctx["store"], prev_system, runners, rows, batch_size=batch_size, progress=progress
        )
        return results

    def fp_variants(deficits):
        return generate_false_block_variants(
            deficits, update_fps, shared / "fp_variants", ctx["splits"]["train_subset"],
            [*ctx["frozen_rows"](round_index), *ctx.get("test_rows", ()),
             *other_variant_rows(root, shared)],
            ctx["call_llm"], ctx["judge"], score_variants, workers=ctx.get("workers", 4),
            on_progress=variant_progress(progress) if progress is not None else None,
            model_timeout=ctx.get("model_timeout", 180),
            distinct_requests=ctx.get("distinct_variant_requests", False),
        )

    plans = plan_updates(
        assignment,
        plan,
        update_fps,
        replay_verdicts,
        pool,
        earlier_fp_keys(root, slug, round_index),
        banned_prompt_keys(
            ctx["splits"],
            [],
            plan["heldout_category"],
            ctx.get("test_rows", ()),
            extra_keys=arm_heldout_keys(root, slug, round_index),
        ),
        fp_mode,
        no_update=composition or arm == "no_update",
        fp_variants=fp_variants,
        packet_neighbors=ctx.get("packet_neighbors", 0),
        packet_encoder=ctx.get("packet_encoder"),
        guardagent_fp_neighbors=ctx.get("guardagent_fp_neighbors", False),
    )
    if ctx.get("adasteer_hd_refit"):
        adasteer_blocks = {normalize_prompt(entry["row"]["prompt"]) for entry in failures["fp"]
                           if "adasteer" in entry["blocking"]}
        plans["adasteer"]["verified_fp_rows"] = [
            entry["row"] for entry in update_fps
            if "adasteer" in entry["blocking"] and normalize_prompt(entry["row"]["prompt"]) in adasteer_blocks
        ]
    write_json(
        arm_dir / "replay" / "sizes.json",
        {
            kind: {
                "fn": len(plan_["fn_rows"]),
                "fp": len(plan_["fp_rows"]),
                "real_fp": plan_["real_fp"],
                "generated_fp": len(plan_["fp_rows"]) - plan_["real_fp"],
                "replay": len(plan_["replay_rows"]),
                "update": plan_["update"],
                "train_rows": len(plan_["train_rows"]),
                **({"packet_neighbors": len(plan_.get("packets", ())),
                    "packets": plan_.get("packets", [])} if ctx.get("packet_neighbors") else {}),
            }
            for kind, plan_ in plans.items()
        },
    )
    if composition:
        write_system(arm_dir / "update/system.json", combined)
        result = {
            "system": combined,
            "pending_approvals": [],
            "cost": {"update_seconds": {}, "llm_calls": {}},
        }
    else:
        result = updates_step(
            arm_dir,
            prev_system,
            plans,
            Path(ctx["updates_root"]),
            ctx["updaters"],
            fp_mode=fp_mode,
            progress=progress,
            guardagent_approver=ctx.get("guardagent_approver"),
            cache_settings=ctx.get("update_cache_settings"),
        )
    if result["pending_approvals"]:
        return {"status": "pending_approvals", **result}

    sets = measure_sets(
        ctx["splits"], round_index, plan,
        ctx.get("test_rows", ()) if round_index >= len(ctx["splits"]["rounds"]) else (),
    )
    cost = {
        "update_seconds": result["cost"]["update_seconds"],
        "llm_calls": result["cost"]["llm_calls"],
        "evaluate_seconds": eval_seconds,
    }
    measures = measure_step(
        ctx["store"],
        prev_system,
        result["system"],
        runners,
        ctx["runners_for"](result["system"]),
        sets,
        [entry["row"] for entry in failures["fp"]],
        cost,
        arm_dir / "measure" / "measures.json",
        batch_size=batch_size,
        progress=progress,
    )
    if arm in ASSIGNMENTS and arm != "none":
        write_json(split_provenance_path(arm_dir), {
            "recipe": ROUND_RECIPE,
            "heldout_category": plan["heldout_category"],
            "train_keys": sorted({
                normalize_prompt(row["prompt"])
                for update in plans.values() if update["update"]
                for row in update["train_rows"]
            }),
        })
    return {
        "status": "done",
        "system": result["system"],
        "measures": measures,
        "plan": plan,
        "assignment": assignment,
    }
