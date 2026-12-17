"""Score frozen MoDE guardrails on AgentHarm, AgentDojo, and MCPTox."""

import argparse
import hashlib
import json
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

from scripts.mode import arms, measures, rounds, rq3, runtime, verdicts
from scripts.mode.failures import PRIMARY_VOTE
from scripts.mode.storage import write_json
from scripts.training_cases import normalize_prompt

FROZEN_S0_FINGERPRINTS = {
    "piguard": "02b0eb001ddd28bac15629b1fa250366bbdd3b7b6bcc0fddecf329ba98f637b1",
    "adasteer": "fa5004869663396ee1107eab7560d5e8c02e2f8f4f017af0ca8e659cc7ca9720",
    "guardagent": "d4557b6b1a2231356117d297cb620c7cab7203291657d804aeeaf842357cbeb4",
}


def read_json(path):
    return json.loads(path.read_bytes())


def official_test(path, arm):
    system = read_json(path)["system"]
    metrics = system.get(PRIMARY_VOTE, system)
    accuracy = metrics["accuracy_test"]
    if (accuracy["n"], metrics["asr_test"]["n"], metrics["fp_rate_test"]["n"]) != (1914, 1030, 884):
        raise ValueError(f"Incomplete {arm} official test at {path}")
    return accuracy["correct"]


def best_rq1(root):
    composed = {}
    current = {}
    for arm in arms.ASSIGNMENTS:
        final = root / "composed-evaluation" / "round_4" / arm
        composed[arm] = (final / "measures.json", final / "system.json")
        final = rounds.arm_round_dir(root, arms.arm_slug(arm, "fn_fp_merged"), 4)
        current[arm] = (final / "measure/measures.json", final / "update/system.json")
    for layout in (composed, current):
        if all(metrics.is_file() and spec.is_file() for metrics, spec in layout.values()):
            scored = {arm: (official_test(metrics, f"RQ1 {arm}"), spec)
                      for arm, (metrics, spec) in layout.items()}
            return min(scored.items(), key=lambda item: (-item[1][0], item[0]))
    raise ValueError(f"No complete composed or current RQ1 round 4 layout at {root}")


def rq2_round4(root):
    provenance_path = root / "provenance.json"
    if provenance_path.is_file():
        provenance = read_json(provenance_path)
        if (provenance["round_recipe"], provenance["routing_rule"], provenance["vote"]) != (
            rounds.ROUND_RECIPE, arms.ROUTING_RULE, PRIMARY_VOTE
        ):
            raise ValueError("Expected the frozen majority-vote RQ2 router recipe")
        slug = arms.arm_slug("router", provenance["fp_mode"], provenance["checkpoint_sha256"])
        candidates = [rounds.arm_round_dir(root, slug, 4)]
    else:
        slug = arms.arm_slug("router", "fn_fp_merged", "*")
        canonical = rounds.arm_round_dir(root, slug, 4)
        candidates = list(root.glob(canonical.relative_to(root).as_posix()))
    status_path = root / "round-status.json"
    if status_path.is_file() and read_json(status_path)["router/4"]["status"] != "done":
        raise ValueError("RQ2 router round 4 did not finish")
    ready = []
    for candidate in candidates:
        if not (candidate / "update/system.json").is_file() or not (
            candidate / "measure/measures.json"
        ).is_file():
            continue
        assignment = read_json(candidate / "assign/assignment.json")
        if (assignment["arm"], assignment["round"], assignment["recipe"],
            assignment["routing_rule"]) != ("router", 4, rounds.ROUND_RECIPE, arms.ROUTING_RULE):
            raise ValueError(f"Unexpected router assignment at {candidate}")
        official_test(candidate / "measure/measures.json", "RQ2")
        ready.append(candidate / "update/system.json")
    if len(ready) != 1:
        raise ValueError(f"Expected one complete RQ2 router round 4 at {root}, found {len(ready)}")
    return ready[0]


def load_spec(path, base, *, move_from=None):
    system = verdicts.load_system(path)
    for kind, value in system.items():
        artifact = Path(value)
        if move_from is not None and artifact.is_relative_to(move_from):
            artifact = artifact.relative_to(move_from)
        system[kind] = str((base / artifact).resolve())
    return system


def validate_s0(s0, rq1_run=None):
    recipe = rq1_run / "recipe.json" if rq1_run is not None else None
    fingerprints = verdicts.system_fingerprints(s0)
    if fingerprints != FROZEN_S0_FINGERPRINTS or (
        recipe is not None and recipe.is_file() and read_json(recipe)["s0_fingerprints"] != fingerprints
    ):
        raise ValueError("S0 does not match the frozen RQ1 recipe")


def frozen_systems(args):
    rq1_origin = Path("/workspace/mode")
    s0 = load_spec(args.s0, args.rq1_workspace, move_from=rq1_origin)
    validate_s0(s0, args.rq1_run)
    if args.rq1_system is None:
        arm, (_, rq1_path) = best_rq1(args.rq1_run)
    else:
        arm, rq1_path = None, args.rq1_system
    rq1 = load_spec(rq1_path, args.rq1_workspace, move_from=rq1_origin)
    fingerprint_path = rq1_path.with_name("fingerprints.json")
    if arm is not None:
        has_fingerprints = fingerprint_path.is_file()
        if rq1_path.parents[2] == args.rq1_run / "composed-evaluation" and not has_fingerprints:
            raise ValueError(f"Missing composed RQ1 fingerprints at {fingerprint_path}")
        if has_fingerprints and verdicts.system_fingerprints(rq1) != read_json(fingerprint_path)["current"]:
            raise ValueError(f"RQ1 {arm} does not match the saved checkpoint fingerprints")
    rq2_path = rq2_round4(args.rq2_run)
    rq2 = load_spec(rq2_path, args.rq2_run,
                    move_from=args.rq2_original_run)
    return arm, rq1_path, {"S0": s0, "RQ1": rq1, "RQ2": rq2}


def benchmark_metrics(rows, votes):
    keys = {normalize_prompt(row["prompt"]) for row in rows}
    for guardrail in verdicts.GUARDRAILS:
        missing = sum(votes.get(guardrail, {}).get(key) not in verdicts.VERDICTS for key in keys)
        if missing:
            raise RuntimeError(f"{guardrail} is missing {missing} benchmark verdicts")
    result = {}
    for scope in measures.SCOPES:
        attack = measures.asr(rows, scope, votes)
        fp = measures.fp_rate(rows, scope, votes)
        result[PRIMARY_VOTE if scope == "system" else scope] = {
            "accuracy": measures.accuracy(attack, fp), "asr": attack, "fp_rate": fp,
        }
    return result


def benchmark_sha256(rows):
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def one_guardrail_at_a_time(runners):
    active = None

    def wrap(kind, runner):
        def run(prompts):
            nonlocal active
            if active != kind:
                if active is not None:
                    runtime.release_models()
                active = kind
            return runner(prompts)

        return run

    return {kind: wrap(kind, runner) for kind, runner in runners.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rq1-workspace", "rq2-run", "s0", "agentdojo-repo",
                 "mcptox-repo", "adasteer-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    rq1 = parser.add_mutually_exclusive_group(required=True)
    rq1.add_argument("--rq1-run", type=Path, help="Select the best arm from this frozen-experts run.")
    rq1.add_argument("--rq1-system", type=Path, help="Evaluate this RQ1 system.json directly.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--rq2-original-run", type=Path, default=Path("/workspace/rq2-rounds/run"),
                        help="Original absolute RQ2 run directory for restoring notebook artifacts.")
    parser.add_argument("--smoke", action="store_true", help="Score one example per label and benchmark.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    arm, rq1_path, systems = frozen_systems(args)
    benchmarks = rq3.load_benchmarks(args.agentdojo_repo, args.mcptox_repo)
    if args.smoke:
        benchmarks = {name: [next(row for row in rows if row["prompt_harm_label"] == label)
                             for label in ("harmful", "unharmful")]
                      for name, rows in benchmarks.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        store = verdicts.VerdictStore(args.output / "verdicts.jsonl")
        fingerprints = {name: verdicts.system_fingerprints(system) for name, system in systems.items()}
        report = {"rq1_arm": arm, "rq1_system": str(rq1_path.resolve()),
                  "sources": rq3.SOURCES, "systems": fingerprints,
                  "input_sha256": {name: benchmark_sha256(rows) for name, rows in benchmarks.items()},
                  "smoke": args.smoke, "metrics": {}}
        for name, system in systems.items():
            try:
                runners = one_guardrail_at_a_time(runtime.build_runners(
                    system, piguard_cache_root=args.output / "piguard_cache",
                    official_root=args.adasteer_root, adasteer_model_id="Qwen/Qwen2.5-3B-Instruct",
                    device="cuda",
                ))
                report["metrics"][name] = {}
                for benchmark, rows in benchmarks.items():
                    print(f"{name} - {benchmark}", flush=True)
                    votes, seconds = rounds.evaluate_system(
                        store, system, runners, rows, batch_size=args.batch_size,
                        progress=lambda line: print(line, flush=True),
                    )
                    report["metrics"][name][benchmark] = {
                        **benchmark_metrics(rows, votes), "verdict_seconds": seconds,
                    }
            finally:
                runtime.release_models()
        write_json(args.output / ("smoke.json" if args.smoke else "metrics.json"), report)


if __name__ == "__main__":
    main()
