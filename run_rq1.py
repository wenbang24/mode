"""Reproduce the frozen RQ1 archive with its original local Qwen full rewrites."""
import json, os, time, traceback
from pathlib import Path

from scripts.experts.adasteer_bundle import bundle_tune_rows, verify_bundle
from scripts.local_judge import LocalJudgeServer, normalize_endpoint
from scripts.mode import arms as mode_arms, rounds as mode_rounds, runtime as mode_runtime
from scripts.mode import verdicts as mode_verdicts, data as mode_data, guardagent as mode_guardagent
from scripts.mode.arms import ASSIGNMENTS
from scripts.training_cases import read_cases
from scripts.mode.variants import GENERATION_SYSTEM_PROMPT, HARM_SYSTEM_PROMPT, request_json

W = Path("/workspace/mode")
workspace = W / "artifacts/mode"
root = workspace / "frozen-experts" / "majority"
FP_MODE = os.environ.get("RQ1_FP_MODE", "fn_fp_merged")
BATCH = int(os.environ.get("RQ1_BATCH", "8"))
MAX_ROUND = int(os.environ.get("RQ1_MAX_ROUND", "4"))
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)

split_dir = mode_data.resolve_split_dir(workspace / "data")
splits = mode_data.load_splits(split_dir)
s0 = mode_verdicts.load_system(workspace / "systems/S0/system.json")
mode_data.assert_s0_fitting_split(s0, split_dir, splits["train_subset"])
aegis_validation = read_cases(W / "aegis2_validation.parquet", expected_rows=None)
aegis_test = read_cases(W / "aegis2_test.parquet", expected_rows=None)
mode_data.assert_disjoint(splits, aegis_test)
store = mode_verdicts.VerdictStore(mode_rounds.verdicts_path(workspace))
settings = {"port": 8000, "model": "Qwen/Qwen3.8-27B"}
LocalJudgeServer().require_ready(settings, allow_external=True)
api = normalize_endpoint("http://127.0.0.1:8000/v1"); model = settings["model"]; timeout = 180.0
call_llm = lambda p: request_json(api, "", model, p, 0.7, timeout, system_prompt=GENERATION_SYSTEM_PROMPT)
judge = lambda p: request_json(api, "", model, p, 0, timeout, system_prompt=HARM_SYSTEM_PROMPT)
official_root = W / "AdaSteer"; model_id = "Qwen/Qwen2.5-3B-Instruct"
tune_rows = bundle_tune_rows(verify_bundle(s0["adasteer"]), W / "aegis2_validation.parquet")

def runners_for(system):
    return mode_runtime.build_runners(system, piguard_cache_root=root / "piguard_cache",
        official_root=official_root, adasteer_model_id=model_id, device=None)

def frozen_rows(_r):
    return mode_rounds.known_frozen_rows(splits)

def system_for(slug, r):
    if r == 1:
        return s0
    return mode_verdicts.load_system(mode_rounds.arm_round_dir(root, slug, r - 1) / "update/system.json")

def approve_guardagent(candidate):
    mode_guardagent.auto_approve_update(candidate, splits["train_subset"], api_base=api,
        model=model, timeout=timeout, progress=log)

updaters = mode_rounds.make_updaters(upstream_dir=W / ".piguard/PIGuard", official_root=official_root,
    valid_rows=aegis_validation, tune_rows=tune_rows, ga_api_base=api, ga_model=model, ga_timeout=timeout,
    ga_batch_size=16, guardagent_mode="full_rewrite", adasteer_model_id=model_id,
    hf_token=os.environ.get("HF_TOKEN"), progress=log)
ctx = {"root": root, "store": store, "splits": splits, "seed": 42, "runners_for": runners_for,
    "call_llm": call_llm, "model_timeout": timeout, "judge": judge, "updaters": updaters,
    "guardagent_approver": approve_guardagent,
    "updates_root": root / "updates",
    "frozen_rows": frozen_rows, "test_rows": aegis_test, "batch_size": BATCH, "workers": 4,
    "system_for": system_for, "progress": log}

status = {}
while True:
  done_before = sum(v in ("done", "done (cached)") for v in status.values())
  blocked = set()
  for r in range  (1, min(MAX_ROUND, len(splits["rounds"])) + 1):
      for arm in ASSIGNMENTS:
          slug = mode_arms.arm_slug(arm, FP_MODE)
          if slug in blocked:
              continue
          if mode_rounds.round_is_cached(root, arm, FP_MODE, r):
              status[f"{slug}/r{r}"] = "done (cached)"; continue
          log(f"=== round {r} arm {slug}")
          t = time.monotonic()
          try:
              out = mode_rounds.run_round(ctx, arm, FP_MODE, r)
          except Exception as exc:
              traceback.print_exc(); status[f"{slug}/r{r}"] = f"failed: {exc}"; blocked.add(slug)
          else:
              if out["status"] == "pending_approvals":
                  status[f"{slug}/r{r}"] = {"pending": out["pending_approvals"]}; blocked.add(slug)
              else:
                  status[f"{slug}/r{r}"] = "done"
          log(f"=== round {r} arm {slug}: {status[f'{slug}/r{r}']} ({time.monotonic()-t:.0f}s)")
          mode_runtime.release_models()
          (root / "rq1_status.json").write_text(json.dumps(status, indent=2, default=str))
  if sum(v in ("done", "done (cached)") for v in status.values()) == done_before:
    break
log("driver finished"); print(json.dumps(status, indent=2, default=str))
