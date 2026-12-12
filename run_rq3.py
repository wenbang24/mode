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


def read_json(path):
    return json.loads(path.read_bytes())


def best_rq1(root):
    scored = {}
    for arm in arms.ASSIGNMENTS:
        final = root / arms.arm_slug(arm, "fn_fp_merged") / "round_4"
        metrics = read_json(final / "measure/measures.json")["system"][PRIMARY_VOTE]
        accuracy = metrics["accuracy_test"]
        if (accuracy["n"], metrics["asr_test"]["n"], metrics["fp_rate_test"]["n"]) != (1914, 1030, 884):
            raise ValueError(f"Incomplete RQ1 official test for {arm}")
        scored[arm] = accuracy["correct"], final / "update/system.json"
    return min(scored.items(), key=lambda item: (-item[1][0], item[0]))


def load_spec(path, base, *, move_from=None, move_to=None):
    system = verdicts.load_system(path)
    for kind, value in system.items():
        artifact = Path(value)
        if move_from is not None and artifact.is_relative_to(move_from):
            artifact = move_to / artifact.relative_to(move_from)
        system[kind] = str((base / artifact).resolve())
    return system


def frozen_systems(args):
    s0 = load_spec(args.s0, args.rq1_workspace)
    recipe = read_json(args.rq1_run / "recipe.json")
    if recipe["s0_fingerprints"] != verdicts.system_fingerprints(s0):
        raise ValueError("S0 does not match the frozen RQ1 recipe")
    arm, (_, rq1_path) = best_rq1(args.rq1_run / "arms/majority/balanced_variants")
    rq1 = load_spec(rq1_path, args.rq1_workspace,
                    move_from=Path("/workspace/mode"), move_to=args.rq1_workspace)
    provenance = read_json(args.rq2_run / "provenance.json")
    if (provenance["round_recipe"], provenance["routing_rule"], provenance["vote"]) != (
        rounds.ROUND_RECIPE, arms.ROUTING_RULE, PRIMARY_VOTE
    ):
        raise ValueError("Expected the frozen majority-vote RQ2 router recipe")
    if read_json(args.rq2_run / "round-status.json")["router/4"]["status"] != "done":
        raise ValueError("RQ2 router round 4 did not finish")
    slug = arms.arm_slug("router", provenance["fp_mode"], provenance["checkpoint_sha256"])
    rq2_path = rounds.arm_round_dir(args.rq2_run, slug, 4) / "update/system.json"
    rq2 = load_spec(rq2_path, args.rq2_run,
                    move_from=Path("/workspace/rq2-rounds/run"), move_to=args.rq2_run)
    return arm, {"S0": s0, "RQ1": rq1, "RQ2": rq2}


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rq1-workspace", "rq1-run", "rq2-run", "s0", "agentdojo-repo",
                 "mcptox-repo", "adasteer-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke", action="store_true", help="Score one example per label and benchmark.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    arm, systems = frozen_systems(args)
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
        report = {"rq1_arm": arm, "sources": rq3.SOURCES, "systems": fingerprints,
                  "input_sha256": {name: benchmark_sha256(rows) for name, rows in benchmarks.items()},
                  "smoke": args.smoke, "metrics": {}}
        for name, system in systems.items():
            try:
                runners = runtime.build_runners(
                    system, piguard_cache_root=args.output / "piguard_cache",
                    official_root=args.adasteer_root, adasteer_model_id="Qwen/Qwen2.5-3B-Instruct",
                    device="cuda",
                )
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
