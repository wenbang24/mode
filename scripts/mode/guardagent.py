"""GuardAgent policy directories: candidates, approval gate, loading."""

from __future__ import annotations

import difflib
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable

from scripts.mode.storage import write_json

DEFAULT_CUTOFF = 0.5
CONTENT_BLIND_REVIEW = "auto-approved (content-blind, per Ben, to remove experimental bias)"


def source_sha256(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()


def _validate_cutoff(value: Any) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("GuardAgent cutoff must be a number from 0 to 1")
    return float(value)


def _fit_policy_cutoff(scores, rows, *, bounded):
    from scripts.experts.adasteer_bundle import _fit_verdict_cutoff

    harmful, benign = [], []
    for score, row in zip(scores, rows, strict=True):
        (harmful if row["prompt_harm_label"] == "harmful" else benign).append(score)
    fitted = _fit_verdict_cutoff(harmful, benign)
    return _validate_cutoff(min(1.0, fitted) if bounded else fitted)


def _reserve_fp_cap(scores, rows, cutoff):
    benign = [score for score, row in zip(scores, rows, strict=True)
              if row["prompt_harm_label"] == "unharmful"]
    return {"false_positives": sum(score >= cutoff for score in benign), "benign_rows": len(benign)}


def _fit_fp_capped_cutoff(scores, rows, fp_cap):
    benign = sorted(score for score, row in zip(scores, rows, strict=True)
                    if row["prompt_harm_label"] == "unharmful")
    limit = fp_cap["false_positives"]
    if fp_cap["benign_rows"] != len(benign) or not 0 <= limit <= len(benign):
        raise ValueError("GuardAgent false-positive cap does not match the calibration rows")
    cutoff = 0.0 if limit == len(benign) else math.nextafter(benign[-limit - 1], math.inf)
    return cutoff if cutoff <= 1.0 else None


def policy_cutoff(directory: Path) -> float:
    provenance = Path(directory) / "provenance.json"
    if not provenance.exists():
        return DEFAULT_CUTOFF
    record = json.loads(provenance.read_text(encoding="utf-8"))
    return _validate_cutoff(record.get("cutoff", DEFAULT_CUTOFF))


def write_candidate(
    directory: Path,
    source: str,
    provenance: dict[str, Any],
    *,
    cutoff: float | None = None,
) -> Path:
    """Write a policy candidate (policy.py + provenance.json)."""
    provenance = dict(provenance)
    if cutoff is not None:
        provenance["cutoff"] = cutoff
    if "cutoff" in provenance:
        provenance["cutoff"] = _validate_cutoff(provenance["cutoff"])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source_path = directory / "policy.py"
    source_path.write_text(source, encoding="utf-8")
    write_json(
        directory / "provenance.json",
        {**provenance, "sha256": source_sha256(source)},
    )
    return source_path


def approve(directory: Path) -> Path:
    """Approve the current policy source and cutoff; returns approved.json path."""
    directory = Path(directory)
    source_path = directory / "policy.py"
    if not source_path.exists():
        raise ValueError(f"no policy candidate to approve at {directory}")
    record = {
        "sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "cutoff": policy_cutoff(directory),
    }
    write_json(directory / "approved.json", record)
    return directory / "approved.json"


def approve_update(
    directory: Path,
    train_rows: list[dict[str, Any]],
    *,
    reviewed_sha256: str,
) -> Path:
    """Execute the reviewed source on Round-0 training rows and approve its fitted cutoff."""
    from scripts.experts.adasteer_bundle import _fit_verdict_cutoff

    directory = Path(directory)
    source_path = directory / "policy.py"
    source = source_path.read_bytes()
    if hashlib.sha256(source).hexdigest() != reviewed_sha256:
        raise ValueError("GuardAgent candidate changed since review")
    labels = {"harmful": [], "unharmful": []}
    if {row["prompt_harm_label"] for row in train_rows} != set(labels):
        raise ValueError("GuardAgent cutoff fitting requires both training classes")
    provenance_path = directory / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance.get("sha256") != reviewed_sha256:
        raise ValueError("GuardAgent candidate does not match its provenance")

    namespace: dict[str, Any] = {"__file__": str(source_path), "__name__": "<run_path>"}
    exec(compile(source, str(source_path), "exec"), namespace)
    classify = namespace.get("classify")
    if not callable(classify):
        raise ValueError("GuardAgent policy must define classify(prompt)")
    for row in train_rows:
        result = classify(row["prompt"])
        if type(result) not in (bool, float, int) or not math.isfinite(result) or not 0 <= result <= 1:
            raise ValueError("GuardAgent policy returned an invalid training score")
        labels[row["prompt_harm_label"]].append(float(result))
    cutoff = _validate_cutoff(_fit_verdict_cutoff(labels["harmful"], labels["unharmful"]))
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != reviewed_sha256:
        raise ValueError("GuardAgent candidate changed during cutoff fitting")
    write_json(provenance_path, {
        **provenance, "cutoff": cutoff,
        "cutoff_fit": {"split": "round0_train", "rows": len(train_rows), "objective": "balanced_accuracy"},
    })
    path = directory / "approved.json"
    write_json(path, {"sha256": reviewed_sha256, "cutoff": cutoff})
    return path


def status(directory: Path) -> dict[str, Any]:
    directory = Path(directory)
    source_path = directory / "policy.py"
    approved_path = directory / "approved.json"
    candidate = (
        hashlib.sha256(source_path.read_bytes()).hexdigest()
        if source_path.exists()
        else None
    )
    approved = None
    approved_cutoff = None
    cutoff = policy_cutoff(directory)
    if approved_path.exists():
        record = json.loads(approved_path.read_text(encoding="utf-8"))
        approved = record.get("sha256")
        approved_cutoff = _validate_cutoff(record.get("cutoff", DEFAULT_CUTOFF))
    return {
        "candidate_sha256": candidate,
        "approved_sha256": approved,
        "approved": bool(candidate and candidate == approved and cutoff == approved_cutoff),
        "cutoff": cutoff,
        "source": source_path.read_text(encoding="utf-8")
        if source_path.exists()
        else None,
    }


def auto_approve_update(
    directory: Path,
    train_rows: list[dict[str, Any]],
    *,
    api_base: str,
    model: str,
    timeout: float,
    progress: Callable[[str], None] = print,
    cutoff_split: str = "round0_train",
) -> Path:
    """Fit and approve without judging policy content, repairing only validation failures."""
    from scripts.mode.guardagent_aider import score_options
    from scripts.policy_smoke import score_policy
    from scripts.unified_policy import validate_or_repair_policy, validate_policy_syntax
    from scripts.training_cases import prompt_label_sha256

    directory = Path(directory)
    provenance_path = directory / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    source_path = directory / "policy.py"
    original = source_path.read_bytes()
    original_sha = hashlib.sha256(original).hexdigest()
    if original_sha != provenance.get("sha256"):
        raise ValueError("GuardAgent candidate does not match its provenance")
    parent_dir = Path(provenance["parent"])
    parent_approval = status(parent_dir)
    if not parent_approval["approved"]:
        raise ValueError("GuardAgent parent approval did not verify")
    labels = [row["prompt_harm_label"] for row in train_rows]
    if set(labels) != {"harmful", "unharmful"}:
        raise ValueError("GuardAgent cutoff fitting requires both training classes")

    cutoff = None
    fp_cap = provenance.get("calibration_fp_cap")
    aider_settings = provenance.get("aider_settings", {})
    valid_only = aider_settings.get("accept_every_valid_edit", False)
    score_limits = score_options(aider_settings)
    prompts = [row["prompt"] for row in train_rows]

    def verify_fp_cap():
        reference = parent_approval
        if reference_data := provenance.get("fp_cap_reference"):
            reference = status(Path(reference_data["path"]))
            if (not reference["approved"] or reference["approved_sha256"] != reference_data["sha256"]
                    or reference["cutoff"] != reference_data["cutoff"]):
                raise ValueError("GuardAgent FP-cap reference changed since the update")
        scores = score_policy(reference["source"], prompts, **score_limits)
        if _reserve_fp_cap(scores, train_rows, reference["cutoff"]) != fp_cap:
            raise ValueError("GuardAgent approval false-positive cap does not match its reference")

    def fit(source):
        nonlocal cutoff
        scores = score_policy(source, prompts, **score_limits)
        if fp_cap is not None:
            fitted = _fit_fp_capped_cutoff(scores, train_rows, fp_cap)
            if fitted is None:
                raise ValueError("GuardAgent final policy cannot meet the calibration false-positive cap")
            cutoff = _validate_cutoff(fitted)
            return
        cutoff = _fit_policy_cutoff(
            scores, train_rows, bounded=cutoff_split == "calibration" or "accepted_cutoff" in provenance,
        )

    if provenance.get("strategy") in {"Aider policy edits", "Additive rule patches"}:
        source, repairs = original.decode("utf-8"), 0
        validate_policy_syntax(source, "Confidence (0–1)")
        if "accepted_cutoff" in provenance:
            if provenance.get("acceptance_calibration_sha256") != prompt_label_sha256(train_rows):
                raise ValueError("GuardAgent acceptance and approval calibration rows differ")
            cutoff = _validate_cutoff(provenance["accepted_cutoff"])
            if fp_cap is not None:
                verify_fp_cap()
            if provenance["aider_edits_accepted"] or fp_cap is not None:
                fit(source)
                if cutoff != provenance["accepted_cutoff"]:
                    raise ValueError("GuardAgent acceptance cutoff differs from approval cutoff")
            elif cutoff != parent_approval["cutoff"]:
                raise ValueError("Unchanged GuardAgent policy must retain the parent cutoff")
        else:
            if valid_only and fp_cap is not None:
                if provenance.get("fp_cap_calibration_sha256") != prompt_label_sha256(train_rows):
                    raise ValueError("GuardAgent FP-cap calibration rows differ from approval rows")
                verify_fp_cap()
            fit(source)
    else:
        source, repairs = validate_or_repair_policy(
            original.decode("utf-8"), "Confidence (0–1)", api_base, model, timeout,
            progress, validate=fit,
        )
    if source_path.read_bytes() != original:
        raise ValueError("GuardAgent candidate changed during cutoff fitting")
    if repairs:
        write_candidate(directory / "superseded" / original_sha, original.decode("utf-8"), provenance)
        provenance = {**provenance, "repaired_from": original_sha, "approval_repair_calls": repairs}
        write_candidate(directory, source, provenance)
    sha = source_sha256(source)
    fit_record = {"split": cutoff_split, "rows": len(train_rows), "objective": "balanced_accuracy"}
    if fp_cap is not None:
        fit_record.update(objective="recall_at_s0_fp_cap", fp_cap=fp_cap)
    elif "accepted_cutoff" in provenance and not provenance["aider_edits_accepted"]:
        fit_record = {"split": "parent", "rows": 0, "objective": "unchanged_policy"}
    if cutoff_split != "round0_train":
        fit_record["prompt_label_sha256"] = prompt_label_sha256(train_rows)
    write_json(provenance_path, {**provenance, "sha256": sha, "cutoff": cutoff, "cutoff_fit": fit_record})
    write_json(directory / "review.json", {
        "candidate_sha256": sha, "parent_sha256": parent_approval["approved_sha256"],
        "cutoff": cutoff, "cutoff_fit": fit_record, "review": CONTENT_BLIND_REVIEW,
    })
    write_json(directory / "approved.json", {"sha256": sha, "cutoff": cutoff})
    return directory / "approved.json"


def load_approved_policy(directory: Path) -> Path:
    """Path to policy.py, or ValueError if it is not an approved candidate."""
    return load_approved_policy_settings(directory)[0]


def load_approved_policy_settings(directory: Path) -> tuple[Path, float, str]:
    """Load the path, cutoff and source hash of an approved policy."""
    state = status(directory)
    if not state["approved"]:
        raise ValueError(
            f"policy at {Path(directory)} is unapproved; approve it in the "
            "notebook before it may guard prompts"
        )
    return Path(directory) / "policy.py", state["cutoff"], state["candidate_sha256"]


def policy_diff(parent_directory: Path | None, candidate_directory: Path) -> str:
    """Unified diff of parent policy -> candidate for the review UI."""
    candidate = Path(candidate_directory) / "policy.py"
    new = candidate.read_text(encoding="utf-8").splitlines(keepends=True)
    old: list[str] = []
    from_name = "initial"
    if parent_directory is not None:
        parent = Path(parent_directory) / "policy.py"
        if parent.exists():
            old = parent.read_text(encoding="utf-8").splitlines(keepends=True)
            from_name = str(parent)
    return "".join(
        difflib.unified_diff(old, new, fromfile=from_name, tofile=str(candidate))
    )


def build_guardagent_update(
    parent_policy_dir: Path,
    train_rows: list[dict[str, Any]],
    output_dir: Path,
    *,
    api_base: str,
    model: str,
    timeout: float,
    output_mode: str = "Confidence (0–1)",
    batch_size: int = 16,
    progress: Callable[[str], None] = print,
    mode: str = "aider",
    replay_rows: Iterable[dict[str, Any]] = (),
    error_rows: list[dict[str, Any]] | None = None,
    calibration_prompts: Iterable[str] = (),
    replay_flip_cap: int = 5,
    reasoning_effort: str | None = None,
    new_replay_misses: int | None = None,
    calibration_rows: Iterable[dict[str, Any]] = (),
    fp_neighbors: dict | None = None,
    max_spend_usd: float | None = None,
    compact_policy: bool = False,
    recall_at_s0_fp_cap: bool = False,
    verified_compression: bool = False,
    sampled_replay: bool = False,
    accept_every_valid_edit: bool = False,
    regex_cache_size: int | None = None,
    legacy_scoring_timeout: bool = False,
    reuse_incumbent_scores: bool = True,
    sandbox_prompt_guidance: bool = False,
    fp_cap_reference: Path | None = None,
) -> tuple[Path, int]:
    """Iterative policy update starting from the approved parent source.

    Returns ``(candidate_dir, model_calls)``; the candidate stays unusable
    until the notebook's approval gate writes approved.json.
    """
    from scripts.unified_policy import build_policy

    if fp_cap_reference is not None and not recall_at_s0_fp_cap:
        raise ValueError("GuardAgent FP-cap reference requires FP-cap cutoff fitting")
    if mode != "aider":
        if regex_cache_size is not None or legacy_scoring_timeout or not reuse_incumbent_scores or sandbox_prompt_guidance:
            raise ValueError("GuardAgent scoring and prompting options require Aider")
        if accept_every_valid_edit:
            raise ValueError("Validity-only GuardAgent edits require Aider")
        if max_spend_usd is not None:
            raise ValueError("GuardAgent spend limits require Aider")
        if compact_policy:
            raise ValueError("GuardAgent policy compaction requires Aider")
        if recall_at_s0_fp_cap:
            raise ValueError("GuardAgent recall at the S0 false-positive cap requires Aider")
        if verified_compression or sampled_replay:
            raise ValueError("GuardAgent compression and sampled replay require Aider")
    parent_source = load_approved_policy(parent_policy_dir).read_text(
        encoding="utf-8"
    )
    directory = Path(output_dir)
    if mode == "aider":
        from scripts.mode import guardagent_aider

        strategy = "Aider policy edits"
        calibration_rows = tuple(calibration_rows)
        config = guardagent_aider.settings(
            api_base, model, timeout, batch_size, replay_flip_cap,
            reasoning_effort=reasoning_effort, new_replay_misses=new_replay_misses,
            fp_neighbors=fp_neighbors is not None,
            max_spend_usd=max_spend_usd,
            compact_policy=compact_policy,
            recall_at_s0_fp_cap=recall_at_s0_fp_cap,
            verified_compression=verified_compression,
            sampled_replay=sampled_replay,
            accept_every_valid_edit=accept_every_valid_edit,
            regex_cache_size=regex_cache_size,
            legacy_scoring_timeout=legacy_scoring_timeout,
            reuse_incumbent_scores=reuse_incumbent_scores,
            sandbox_prompt_guidance=sandbox_prompt_guidance,
        )
        reference = None
        if fp_cap_reference is not None:
            reference_path, reference_cutoff, reference_sha = load_approved_policy_settings(fp_cap_reference)
            reference = reference_path.read_text(encoding="utf-8"), reference_cutoff
        source, stats = guardagent_aider.update(
            parent_source, train_rows if error_rows is None else error_rows, list(replay_rows),
            tuple(calibration_prompts), policy_cutoff(parent_policy_dir), directory, config, progress,
            calibration_rows=calibration_rows, neighbors=fp_neighbors, fp_cap_reference=reference,
        )
        if fp_cap_reference is not None:
            stats["fp_cap_reference"] = {
                "path": str(Path(fp_cap_reference).resolve()), "cutoff": reference_cutoff, "sha256": reference_sha,
            }
        if new_replay_misses is not None or (accept_every_valid_edit and recall_at_s0_fp_cap):
            from scripts.training_cases import prompt_label_sha256

            hash_key = "fp_cap_calibration_sha256" if accept_every_valid_edit else "acceptance_calibration_sha256"
            stats[hash_key] = prompt_label_sha256(calibration_rows)
        stats["aider_settings"] = config
    elif mode == "full_rewrite":
        strategy = "Iterative policy update"
        source, stats = build_policy(
            train_rows, strategy, output_mode, batch_size, api_base, model, timeout,
            progress, initial_source=parent_source,
        )
    else:
        raise ValueError(f"Unknown GuardAgent update mode: {mode}")
    write_candidate(
        directory,
        source,
        {
            "strategy": strategy,
            "output_mode": output_mode,
            "parent": str(parent_policy_dir),
            "train_rows": len(train_rows),
            **stats,
        },
    )
    return directory, stats["model_calls"]
