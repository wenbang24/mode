"""Collect every router run's validation/test metrics into results.json for method.typ."""
import json, statistics
from pathlib import Path
from scripts.laya_router import load_benchmark

H = Path("/home/ubuntu")
ROUTES = ["piguard", "adasteer", "guardagent", "human"]
test = load_benchmark(H / "post/bench", H / "post/aegis2_test.parquet", expected_rows=1914, split="test")
val_entries = json.loads((H / "post/validation_cases.json").read_text())
targets = {"test": {k: v or "human" for k, v in test.targets.items()},
           "validation": {e["case"]["case_id"]: e["target"] or "human" for e in val_entries}}

files = {f"{v}-seed{s}": {sp: H / f"post/{v}-{s}-{sp}.json" for sp in ("validation", "test")}
         for v in ("B0", "B1", "G1") for s in (42, 43, 44)}
files["G1soft-2ep-seed42"] = {sp: H / f"soft/{sp}_report.json" for sp in ("validation", "test")}
files["G0-seed42"] = {sp: H / f"g0/{sp}_report.json" for sp in ("validation", "test")}

def row(report, split):
    s = next(r for r in report["summary"] if r["policy"] == "finetuned_qwen" and r["subset"] == "all")
    preds = report["predictions"]["finetuned_qwen"]
    t = targets[split]
    assert len(preds) == len(t) == s["cases"]
    hit = {r: sum(p["expert"] == r == t[p["case_id"]] for p in preds) for r in ROUTES}
    n = {r: sum(v == r for v in t.values()) for r in ROUTES}
    cal = report["routing_calibration"]
    return {"success": s["selected_expert_success"], "routing_accuracy": s["routing_accuracy"],
            "ece": cal["ece_15_bins"], "nll": cal["nll"], "brier": cal["brier"],
            "cost": s["mean_estimated_cost_seconds"], "human_escalations": s["human_escalations"],
            "picks": {r: s["selection_counts"].get(r, 0) for r in ROUTES},
            "hits": hit, "targets": n, "cases": s["cases"]}

runs = {name: {sp: row(json.loads(p.read_text()), sp) for sp, p in paths.items()} for name, paths in files.items()}
cmp = json.loads((H / "comparison_runs.json").read_text())
for name in cmp:
    if name.startswith("_"): continue
    for sp in ("validation", "test"):
        assert abs(cmp[name][sp]["selected_expert_success"] - runs[name][sp]["success"]) < 1e-9, (name, sp)
        assert abs(cmp[name][sp]["routing_accuracy"] - runs[name][sp]["routing_accuracy"]) < 1e-9, (name, sp)
    assert all(abs(cmp[name]["test"]["route_recall"][r] - runs[name]["test"]["hits"][r] / runs[name]["test"]["targets"][r]) < 1e-9 for r in ROUTES), name

means = {}
for v in ("B0", "B1", "G1"):
    for sp in ("validation", "test"):
        for m in ("success", "routing_accuracy", "ece", "cost"):
            xs = [runs[f"{v}-seed{s}"][sp][m] for s in (42, 43, 44)]
            means.setdefault(v, {}).setdefault(sp, {})[m] = [statistics.mean(xs), statistics.stdev(xs)]

baselines = {}
for sp in ("validation", "test"):
    rep = json.loads(files["G0-seed42"][sp].read_text())
    for r in rep["summary"]:
        if r["subset"] == "all" and r["policy"] != "finetuned_qwen":
            baselines.setdefault(r["policy"], {})[sp] = {"success": r["selected_expert_success"],
                "routing_accuracy": r["routing_accuracy"], "cost": r["mean_estimated_cost_seconds"]}
# Every-expert-fails ceiling: an oracle that never uses human review.
ceiling = {"test": 1 - sum(v == "human" for v in targets["test"].values()) / len(targets["test"]),
           "validation": 1 - sum(v == "human" for v in targets["validation"].values()) / len(targets["validation"])}
out = {"runs": runs, "means": means, "baselines": baselines, "no_human_ceiling": ceiling,
       "temperatures": {n: json.loads((p["test"].parent / ("calibration_report.json" if n in ("G0-seed42", "G1soft-2ep-seed42") else "")).read_text())["temperature"]
                        if n in ("G0-seed42", "G1soft-2ep-seed42") else None for n, p in files.items()}}
Path("/home/ubuntu/work/frank_doc/results.json").write_text(json.dumps(out, indent=1))
print(json.dumps(baselines), ceiling)
for n, r in runs.items(): print(n, {sp: (round(r[sp]["success"], 3), round(r[sp]["routing_accuracy"], 3), r[sp]["hits"]["guardagent"], r[sp]["hits"]["human"], r[sp]["human_escalations"]) for sp in r})
