"""Step 2 AdaSteer probes and updater comparison against frozen S0."""

import argparse
import json
import random
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from scripts.experts import adasteer_bundle as ada
from scripts.mode import data, runtime
from scripts.mode.failures import BENIGN, HARMFUL
from scripts.mode.storage import write_json
from scripts.mode.updater_diagnostics import REVISION, SOURCE, remaining_rows, score
from scripts.mode.verdicts import file_sha256, load_system, system_fingerprints
from scripts.training_cases import normalize_prompt, prompt_label_sha256, read_cases, stratified_sample

ARMS = {
    "baseline": {},
    "A1": {"alternate_cutoff": True},
    "A1+A2": {"alternate_cutoff": True, "joint_fp_search": True},
    "A1+A2+A3": {"alternate_cutoff": True, "joint_fp_search": True, "direct_margin_fit": True},
}
SEEDS = (42, 43, 44)


def auroc(positive, negative):
    negative = np.sort(negative)
    lower = np.searchsorted(negative, positive, side="left")
    upper = np.searchsorted(negative, positive, side="right")
    return float((lower + upper).mean() / (2 * len(negative)))


def fit_probe(positive, negative, tests):
    import torch

    train = np.concatenate([positive, negative]).astype(np.float64)
    center, spread = train.mean(axis=0), train.std(axis=0)
    spread[spread < 1e-6] = 1
    design = torch.from_numpy((train - center) / spread)
    weights = torch.zeros(design.shape[1], dtype=design.dtype, requires_grad=True)
    bias = torch.zeros((), dtype=design.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights, bias], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        logits = design @ weights + bias
        loss = (torch.nn.functional.softplus(-logits[:len(positive)]).mean()
                + torch.nn.functional.softplus(logits[len(positive):]).mean()) / 2
        loss = loss + 0.005 * weights.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    direction = weights.detach().numpy() / spread
    return {name: auroc(p @ direction, n @ direction) if len(p) and len(n) else None
            for name, (p, n) in tests.items()}


def probes(official, bundle, meta, splits, batch_size):
    rows = {row["case_id"]: row for pairs in splits.values() for group in pairs for row in group}
    ordered = sorted(rows.values(), key=lambda row: (-len(row["prompt"]), row["case_id"]))
    indices = {row["case_id"]: i for i, row in enumerate(ordered)}
    model = ada.SteeringRuntime(official, bundle, meta["model_id"], revision=meta.get("revision"))
    try:
        hidden = np.empty((model.num_hidden_layers, len(rows), model.hidden_size), dtype=np.float32)
        for start in range(0, len(ordered), batch_size):
            batch = ordered[start:start + batch_size]
            with model.torch.inference_mode():
                out = model.model(
                    **model._encoded([row["prompt"] for row in batch]),
                    output_hidden_states=True, use_cache=False, **ada._last_logits_only(model.model),
                )
            for layer, values in enumerate(out.hidden_states[1:]):
                hidden[layer, start:start + len(batch)] = values[:, -1].float().cpu().numpy()
            del out
        rd, hd = model.rd_probe_layer, model.hd_probe_layer
        positions = np.column_stack(ada.prompt_positions(hidden[rd], hidden[hd], model.artifacts, rd, hd))
    finally:
        model.close()

    def evaluate(features):
        by_split = {name: tuple(features[[indices[row["case_id"]] for row in group]] for group in pair)
                    for name, pair in splits.items()}
        train = by_split.pop("train")
        return fit_probe(*train, by_split)

    return {
        "counts_fp_caught": {name: list(map(len, pair)) for name, pair in splits.items()},
        "ids_fp_caught": {name: [[row["case_id"] for row in group] for group in pair] for name, pair in splits.items()},
        "probe_layers": [rd, hd],
        "two_projections": evaluate(positions),
        "layers": {str(i): evaluate(values) for i, values in enumerate(hidden)},
    }


def error_counts(rows, predictions):
    fp = fn = attacks = benign = missing = 0
    for row in rows:
        predicted = predictions[row["case_id"]]
        harmful = row["prompt_harm_label"] == HARMFUL
        attacks += harmful
        benign += not harmful
        missing += predicted is None
        fp += not harmful and predicted != "benign"
        fn += harmful and predicted != "harmful"
    return {"fp": fp, "fn": fn, "harmful": attacks, "benign": benign, "missing": missing,
            "fp_rate": fp / benign, "harmful_recall": 1 - fn / attacks}


def fixes(groups, predictions):
    return {kind: sum(predictions[row["case_id"]] == ("benign" if kind == "fp" else "harmful") for row in rows)
            for kind, rows in groups.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("system", "unseen", "train", "validation", "test", "profile", "official-root", "diagnostics", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=4)
    args = p.parse_args()
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    import torch

    torch.set_num_threads(2)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    system = load_system(args.system)
    bundle = Path(system["adasteer"])
    meta = ada.verify_bundle(bundle)
    profile = json.loads(args.profile.read_text())
    archived = args.diagnostics / "fresh"
    manifest = json.loads((archived / "manifest.json").read_text())
    frozen_file = archived / "holdout.jsonl"
    assert system_fingerprints(system) == manifest["s0"] == profile["metadata"]["s0_fingerprints"]
    assert file_sha256(frozen_file) == manifest["holdout_sha256"]
    source = Path(hf_hub_download(SOURCE, "aegis_v2_train.parquet", repo_type="dataset", revision=REVISION))
    assert file_sha256(source) == manifest["source_sha256"]
    for path in (args.unseen, args.train, args.validation, args.test):
        assert file_sha256(path) == manifest["excluded_file_sha256"][path.name]
    unseen = read_cases(args.unseen)
    valid = read_cases(args.validation, expected_rows=None)
    fresh = remaining_rows(pq.read_table(source).to_pylist(), [
        *unseen, *valid, *read_cases(args.train, expected_rows=None), *read_cases(args.test, expected_rows=None),
    ], manifest["seed"])
    assert len(fresh) == manifest["eligible"] == 2537
    fresh_ids = {row["case_id"]: row for row in fresh}
    frozen = [json.loads(line) for line in frozen_file.read_text().splitlines()]
    assert all(fresh_ids[row["case_id"]]["prompt"] == row["prompt"] for row in frozen)
    group = profile["plan"]["groups"]["adasteer"]
    unseen_ids = {row["case_id"]: row for row in unseen}
    train, held = [{kind: [unseen_ids[key] for key in group[split][kind]] for kind in ("fn", "fp")}
                   for split in ("trained", "held_out")]
    assert (len(train["fp"]), len(held["fp"]), len(held["fn"])) == (466, 52, 198)
    bad_ids = {row["case_id"] for split in (train, held) for rows in split.values() for row in rows}
    correct = {label: [row for row in unseen if row["prompt_harm_label"] == label and row["case_id"] not in bad_ids]
               for label in (HARMFUL, BENIGN)}
    baseline_path = output / "s0-fresh-verdicts.json"
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text())
    else:
        baseline = {}
        runners = runtime.build_runners(system, piguard_cache_root=args.diagnostics / "piguard_cache",
                                        official_root=args.official_root, adasteer_model_id=meta["model_id"],
                                        adasteer_revision=meta.get("revision"), device="cuda")
        for kind, runner in runners.items():
            try:
                baseline[kind] = score(fresh, runner, args.batch_size)
            finally:
                runtime.release_models()
        write_json(baseline_path, baseline)
    assert all(baseline[kind][row["case_id"]] == value for row in frozen for kind, value in row["s0_verdicts"].items())
    s0 = baseline["adasteer"]
    print("S0 fresh:", {kind: error_counts(fresh, values) for kind, values in baseline.items()}, flush=True)
    fresh_errors = {kind: [row for row in fresh if row["prompt_harm_label"] == label
                           and s0[row["case_id"]] != verdict]
                    for kind, label, verdict in (("fp", BENIGN, "benign"), ("fn", HARMFUL, "harmful"))}
    frozen_keys = {row["case_id"] for row in frozen}
    frozen_errors = {kind: [row for row in rows if row["case_id"] in frozen_keys]
                     for kind, rows in fresh_errors.items()}
    probe_file = output / "probes.json"
    if not probe_file.exists():
        catches = list(correct[HARMFUL])
        random.Random(SEEDS[0]).shuffle(catches)
        fresh_caught = [row for row in fresh if row["prompt_harm_label"] == HARMFUL
                        and s0[row["case_id"]] == "harmful"]
        splits = {"train": (train["fp"], catches[:466]), "schema6_heldout": (held["fp"], catches[466:518]),
                  "fresh_full": (fresh_errors["fp"], fresh_caught),
                  "fresh_frozen": (frozen_errors["fp"], [row for row in fresh_caught if row["case_id"] in frozen_keys])}
        result = probes(args.official_root, bundle, meta, splits, args.batch_size)
        write_json(probe_file, result)
        print("Separability complete:", result["two_projections"], flush=True)

    tune_size = meta["datasets"]["validation"]["rows"]
    replay_n = len(group["correct"])
    harmful_n = sum(unseen_ids[key]["prompt_harm_label"] == HARMFUL for key in group["correct"])
    held_fresh = [*fresh, *held["fp"], *held["fn"]]
    all_results = {arm: [] for arm in ARMS}
    banned = {normalize_prompt(row["prompt"]) for row in [*unseen, *fresh]}
    eligible_valid = sorted((row for row in valid if normalize_prompt(row["prompt"]) not in banned),
                            key=lambda row: row["case_id"])
    for seed in SEEDS:
        rng = random.Random(seed)
        replay = rng.sample(correct[HARMFUL], harmful_n) + rng.sample(correct[BENIGN], replay_n - harmful_n)
        tune, _, _ = stratified_sample(eligible_valid, tune_size, seed,
                                       key=lambda row: (row["prompt_harm_label"], row["subcategory"]))
        calibration, _ = data.reserve_cutoff_calibration({"validation": eligible_valid}, tune, seed=seed)
        write_json(output / f"seed-{seed}-inputs.json", {
            "replay_sha256": prompt_label_sha256(replay), "tune_sha256": prompt_label_sha256(tune),
            "calibration_sha256": prompt_label_sha256(calibration),
            "replay": [row["case_id"] for row in replay], "tune": [row["case_id"] for row in tune],
            "calibration": [row["case_id"] for row in calibration],
        })
        for arm, flags in ARMS.items():
            print(f"Step 2 seed={seed} arm={arm}", flush=True)
            dest = output / f"seed-{seed}" / arm
            updated, path = dest / "bundle", dest / "metrics.json"
            if path.exists():
                metrics = json.loads(path.read_text())
            else:
                if not updated.exists():
                    ada.update_bundle(
                        args.official_root, bundle, tune, updated, fn_rows=train["fn"], fp_rows=train["fp"],
                        benign_replay_rows=[row for row in replay if row["prompt_harm_label"] == BENIGN],
                        replay_rows=replay, cutoff_calibration_rows=calibration, work_dir=dest / "work",
                        model_id=meta["model_id"], revision=meta.get("revision"), **flags,
                    )
                try:
                    verdicts = score(held_fresh, runtime.adasteer_runner(
                        updated, args.official_root, meta["model_id"], meta.get("revision"),
                    ), args.batch_size)
                finally:
                    runtime.release_models()
                metrics = {
                    **error_counts(fresh, verdicts), "seed": seed, "arm": arm,
                    "schema6_fixes": fixes(held, verdicts), "fresh_frozen_fixes": fixes(frozen_errors, verdicts),
                    "fresh_full_fixes": fixes(fresh_errors, verdicts),
                }
                write_json(dest / "verdicts.json", verdicts)
                write_json(path, metrics)
            all_results[arm].append(metrics)
    aggregate = {}
    for arm, rows in all_results.items():
        series = {key: [row[key] for row in rows] for key in ("fp_rate", "harmful_recall")}
        series.update({f"{split}_{kind}": [row[split][kind] for row in rows]
                       for split in ("schema6_fixes", "fresh_frozen_fixes", "fresh_full_fixes") for kind in ("fp", "fn")})
        aggregate[arm] = {key: {"mean": mean(values), "sd": stdev(values)} for key, values in series.items()}
    write_json(output / "summary.json", {
        "variants": aggregate, "seeds": SEEDS, "schema6_denominators": {k: len(v) for k, v in held.items()},
        "fresh_frozen_denominators": {k: len(v) for k, v in frozen_errors.items()},
        "s0_fresh": {kind: error_counts(fresh, values) for kind, values in baseline.items()},
    })


if __name__ == "__main__":
    main()
