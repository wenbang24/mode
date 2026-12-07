# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "marimo==0.24.0",
#     "accelerate>=1.2,<2",
#     "fsspec>=2024.6",
#     "gdrive-fsspec",
#     "pyarrow>=18",
#     "torch>=2.7",
#     "peft>=0.17,<0.19",
#     "transformers==4.46.3",
# ]
# ///

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def title(mo):
    mo.md(r"""
    # MoDE update rounds (RQ1 and RQ2)

    Runs the 4-round guardrail-update experiment for the selected arms and
    `fp_mode`:

    - P, A, and G each update only their named guardrail. All three guardrails
      still vote, with unnamed guardrails fixed at Round 0.
    - PA, PG, AG, and PAG run any required singleton arms first, then combine
      their same-round checkpoints without training again. None keeps all
      three guardrails at Round 0.
    - Under `fn_fp_merged`, a false positive goes to the named guardrail only if
      it blocked the prompt (`fn_only` ignores false positives).
    - For RQ2, supply the trained router checkpoint. Random matches the router's
      per-round assignment budget; all-on updates all three on its own misses.
      The no-update control stays frozen, while FP-only handles false blocks
      and requires `fn_fp_merged`.

    Every step is resumable and shared across arms through the verdict store
    and content-addressed update cache in `artifacts/mode/`. GuardAgent
    updates pause at an approval gate — approve the diff, then re-run.
    """)
    return


@app.cell
def imports():
    import json
    import os
    from pathlib import Path

    import marimo as mo

    from scripts.mode import storage as mode_storage
    from scripts.experts.adasteer_bundle import bundle_tune_rows, verify_bundle
    from scripts.local_judge import (
        LocalJudgeServer,
        normalize_endpoint,
        positive_timeout,
        server_panel,
    )
    from scripts.mode import arms as mode_arms
    from scripts.mode.arms import ASSIGNMENTS
    from scripts.mode import data as mode_data
    from scripts.mode import guardagent as mode_guardagent
    from scripts.mode import measures as mode_measures
    from scripts.mode import rounds as mode_rounds
    from scripts.mode import runtime as mode_runtime
    from scripts.mode import verdicts as mode_verdicts
    from scripts.training_cases import read_cases
    from scripts.mode.variants import (
        GENERATION_SYSTEM_PROMPT,
        HARM_SYSTEM_PROMPT,
        request_json,
    )

    WORKSPACE = Path(__file__).resolve().parent
    local_server = LocalJudgeServer()
    return (
        ASSIGNMENTS,
        GENERATION_SYSTEM_PROMPT,
        HARM_SYSTEM_PROMPT,
        WORKSPACE,
        Path,
        bundle_tune_rows,
        json,
        local_server,
        mo,
        mode_arms,
        mode_data,
        mode_guardagent,
        mode_measures,
        mode_rounds,
        mode_runtime,
        mode_verdicts,
        normalize_endpoint,
        os,
        positive_timeout,
        read_cases,
        request_json,
        server_panel,
        mode_storage,
        verify_bundle,
    )


@app.cell(hide_code=True)
def drive_filesystem(mo, mode_storage):
    fs = mode_storage.drive_filesystem()
    mo.output.clear_console()
    return (fs,)


@app.cell
def server_controls(local_server, mo, server_panel):
    server_settings, server_view, get_server_status = server_panel(
        mo, local_server, model="Qwen/Qwen3.8-27B"
    )
    timeout_control = mo.ui.number(
        start=1, value=180, step=1, label="Model request timeout (seconds)"
    )
    mo.vstack([
        mo.md("## Local model server\nAn existing loopback server serving the selected model can also be used."),
        server_view,
        timeout_control,
    ])
    return get_server_status, server_settings, timeout_control


@app.cell
def controls(ASSIGNMENTS, WORKSPACE, mo, mode_arms):
    splits_control = mo.ui.text(
        value=str(WORKSPACE / "artifacts/mode/data"),
        label="Split directory or its parent root",
        full_width=True,
    )
    s0_control = mo.ui.text(
        value=str(WORKSPACE / "artifacts/mode/systems/S0"),
        label="S0 system directory (system.json inside)",
        full_width=True,
    )
    arms_control = mo.ui.multiselect(
        options=list(mode_arms.ARMS),
        value=list(ASSIGNMENTS),
        label="Arms",
    )
    router_checkpoint_control = mo.ui.text(
        label="RQ2 router checkpoint (required for router and random)",
        full_width=True,
    )
    fp_mode_control = mo.ui.dropdown(
        options=["fn_only", "fn_fp_merged"],
        value="fn_only",
        label="FP training mode",
    )
    upstream_control = mo.ui.text(
        value=str(WORKSPACE / ".piguard/PIGuard"),
        label="Patched PIGuard upstream checkout",
        full_width=True,
    )
    adasteer_control = mo.ui.text(
        value=str(WORKSPACE / "AdaSteer"),
        label="Official AdaSteer checkout",
        full_width=True,
    )
    model_id_control = mo.ui.text(
        value="Qwen/Qwen2.5-3B-Instruct", label="AdaSteer model", full_width=True
    )
    validation_control = mo.ui.text(
        value=str(WORKSPACE / "aegis2_validation.parquet"),
        label="Aegis validation Parquet (PIGuard update validation / tune rows)",
        full_width=True,
    )
    test_control = mo.ui.text(
        value=str(WORKSPACE / "aegis2_test.parquet"),
        label="Aegis test Parquet (round-4 measures only)",
        full_width=True,
    )
    device_control = mo.ui.dropdown(
        options=["auto", "cuda", "cpu"], value="auto", label="Device"
    )
    batch_control = mo.ui.number(
        start=1, value=32, step=1, label="Verdict batch size"
    )
    workers_control = mo.ui.number(
        start=1, value=4, step=1, label="LLM generation workers"
    )
    ga_batch_control = mo.ui.number(
        start=4, value=16, step=1, label="GuardAgent update batch size"
    )
    drive_control = mo.ui.checkbox(value=False, label="Upload finished artifacts to Drive")
    mo.vstack(
        [
            mo.md("## Inputs"),
            splits_control,
            s0_control,
            mo.hstack([fp_mode_control, device_control, batch_control]),
            arms_control,
            router_checkpoint_control,
            upstream_control,
            adasteer_control,
            model_id_control,
            validation_control,
            test_control,
            mo.hstack([workers_control, ga_batch_control]),
            drive_control,
        ]
    )
    return (
        adasteer_control,
        arms_control,
        batch_control,
        device_control,
        drive_control,
        fp_mode_control,
        ga_batch_control,
        model_id_control,
        router_checkpoint_control,
        s0_control,
        splits_control,
        test_control,
        upstream_control,
        validation_control,
        workers_control,
    )


@app.cell
def experiment(
    Path,
    mode_data,
    mode_verdicts,
    read_cases,
    s0_control,
    splits_control,
    test_control,
    validation_control,
):
    _split_root = Path(splits_control.value).expanduser().resolve()
    if not (_split_root / "manifest.json").is_file():
        _candidates = sorted(_split_root.glob("*/manifest.json"))
        if len(_candidates) != 1:
            raise ValueError(
                f"expected exactly one split directory under {_split_root}, "
                f"found {len(_candidates)}"
            )
        _split_root = _candidates[0].parent
    splits = mode_data.load_splits(_split_root)
    s0_dir = Path(s0_control.value).expanduser().resolve()
    s0 = mode_verdicts.load_system(s0_dir / "system.json")
    aegis_validation = read_cases(
        Path(validation_control.value).expanduser().resolve(), expected_rows=None
    )
    aegis_test = read_cases(
        Path(test_control.value).expanduser().resolve(), expected_rows=None
    )
    return aegis_test, aegis_validation, s0, s0_dir, splits


@app.cell
def verdict_store(WORKSPACE, mode_rounds, mode_verdicts):
    workspace = WORKSPACE / "artifacts/mode"
    root = workspace / "frozen-experts" / "majority"
    root.mkdir(parents=True, exist_ok=True)
    store = mode_verdicts.VerdictStore(mode_rounds.verdicts_path(workspace))
    return root, store


@app.cell
def run_controls(mo):
    run_button = mo.ui.run_button(label="Run selected arms (rounds 1–4)")
    mo.vstack([mo.md("## Run"), run_button])
    return (run_button,)


@app.cell
def run_arms(
    GENERATION_SYSTEM_PROMPT,
    HARM_SYSTEM_PROMPT,
    Path,
    aegis_test,
    aegis_validation,
    adasteer_control,
    arms_control,
    batch_control,
    bundle_tune_rows,
    device_control,
    fp_mode_control,
    ga_batch_control,
    json,
    local_server,
    mode_arms,
    mode_rounds,
    mode_runtime,
    mode_verdicts,
    model_id_control,
    mo,
    normalize_endpoint,
    os,
    positive_timeout,
    request_json,
    root,
    router_checkpoint_control,
    run_button,
    s0,
    server_settings,
    splits,
    store,
    timeout_control,
    upstream_control,
    validation_control,
    verify_bundle,
    workers_control,
):
    results = []
    pending = []
    if run_button.value:
        _settings = server_settings.value
        try:
            local_server.require_ready(_settings, allow_external=True)
        except Exception as exc:
            _view = mo.callout(
                f"Local model server is not ready: {exc}", kind="danger"
            )
        else:
            _api_base = normalize_endpoint(
                f"http://127.0.0.1:{int(_settings['port'])}/v1"
            )
            _model = _settings["model"].strip()
            _timeout = positive_timeout(timeout_control.value)

            def call_llm(prompt):
                return request_json(
                    _api_base,
                    "",
                    _model,
                    prompt,
                    0.7,
                    _timeout,
                    system_prompt=GENERATION_SYSTEM_PROMPT,
                )

            def judge(prompt):
                return request_json(
                    _api_base,
                    "",
                    _model,
                    prompt,
                    0,
                    _timeout,
                    system_prompt=HARM_SYSTEM_PROMPT,
                )

            fp_mode = fp_mode_control.value
            device = None if device_control.value == "auto" else device_control.value
            piguard_cache = root / "piguard_cache"
            official_root = Path(adasteer_control.value).expanduser().resolve()
            model_id = model_id_control.value.strip() or "Qwen/Qwen2.5-3B-Instruct"
            adasteer_meta = verify_bundle(s0["adasteer"])
            tune_rows = bundle_tune_rows(
                adasteer_meta,
                Path(validation_control.value).expanduser().resolve(),
            )

            def runners_for(system):
                return mode_runtime.build_runners(
                    system,
                    piguard_cache_root=piguard_cache,
                    official_root=official_root,
                    adasteer_model_id=model_id,
                    device=device,
                )

            def frozen_rows(_round_index):
                rows = mode_rounds.known_frozen_rows(splits)
                for path in (root / "shared").glob("*/*/variants_*.jsonl"):
                    for line in path.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            rows.append({"prompt": json.loads(line).get("prompt", "")})
                for path in (root / "shared").glob("*/*/variants.json"):
                    kept = json.loads(path.read_text(encoding="utf-8")).get("kept", {})
                    rows.extend(row for value in kept.values() for row in value)
                return rows

            def system_for(_slug, _round_index):
                if _round_index == 1:
                    return s0
                path = (
                    mode_rounds.arm_round_dir(root, _slug, _round_index - 1)
                    / "update/system.json"
                )
                return mode_verdicts.load_system(path)

            updaters = mode_rounds.make_updaters(
                upstream_dir=Path(upstream_control.value).expanduser().resolve(),
                official_root=official_root,
                valid_rows=aegis_validation,
                tune_rows=tune_rows,
                ga_api_base=_api_base,
                ga_model=_model,
                ga_timeout=_timeout,
                ga_batch_size=int(ga_batch_control.value),
                adasteer_model_id=model_id,
                hf_token=os.environ.get("HF_TOKEN"),
                progress=lambda message: print(message, flush=True),
            )
            ctx = {
                "root": root,
                "store": store,
                "splits": splits,
                "seed": 42,
                "runners_for": runners_for,
                "call_llm": call_llm,
                "judge": judge,
                "updaters": updaters,
                "updates_root": root / "updates",
                "frozen_rows": frozen_rows,
                "test_rows": aegis_test,
                "batch_size": int(batch_control.value),
                "workers": int(workers_control.value),
                "system_for": system_for,
                "progress": lambda message: print(message, flush=True),
            }
            _schedule = dict.fromkeys(
                dependency
                for selected in arms_control.value
                for dependency in (*mode_arms.round_requirements(selected), selected)
            )
            for arm in _schedule:
                mode_arms.validate_arm(arm, fp_mode)
            _router_sha256 = None
            if "router" in _schedule:
                _checkpoint = Path(router_checkpoint_control.value).expanduser().resolve()
                if not (_checkpoint / "config.json").is_file():
                    raise ValueError("Select a trained RQ2 router checkpoint")
                _router_sha256 = mode_rounds.router_checkpoint_sha256(_checkpoint)
                ctx["router_sha256"] = _router_sha256
                ctx["router"] = mode_runtime.LazyRouter(
                    _checkpoint, device or "auto", checkpoint_sha256=_router_sha256
                )

                def router_pairs(round_index):
                    _assignment = mode_rounds.arm_round_dir(
                        root, mode_arms.arm_slug("router", fp_mode, _router_sha256), round_index
                    ) / "assign/assignment.json"
                    return json.loads(_assignment.read_bytes())["pairs"]

                ctx["router_pairs"] = router_pairs
            for arm in _schedule:
                _slug = mode_arms.arm_slug(arm, fp_mode, _router_sha256)
                _requirements = [
                    mode_arms.arm_slug(letter, fp_mode)
                    for letter in mode_arms.singleton_requirements(arm)
                ]
                for _round_index in range(1, len(splits["rounds"]) + 1):
                    if mode_rounds.round_is_cached(root, arm, fp_mode, _round_index, _router_sha256):
                        results.append({"arm": _slug, "round": _round_index, "status": "done (cached)"})
                        continue
                    _missing = [
                        dep for dep in _requirements
                        if not (mode_rounds.arm_round_dir(root, dep, _round_index)
                                / "update/system.json").is_file()
                    ]
                    if arm == "random" and not mode_rounds.round_is_cached(
                        root, "router", fp_mode, _round_index, _router_sha256
                    ):
                        _missing.append(mode_arms.arm_slug("router", fp_mode, _router_sha256))
                    if _missing:
                        results.append({"arm": _slug, "round": _round_index,
                                        "status": f"waiting for {', '.join(_missing)}"})
                        break
                    try:
                        outcome = mode_rounds.run_round(ctx, arm, fp_mode, _round_index)
                    except TimeoutError:
                        raise
                    except Exception as exc:
                        results.append(
                            {"arm": _slug, "round": _round_index, "status": f"failed: {exc}"}
                        )
                        break
                    if outcome["status"] == "pending_approvals":
                        pending.extend(outcome["pending_approvals"])
                        results.append(
                            {
                                "arm": _slug,
                                "round": _round_index,
                                "status": "paused for GuardAgent approval",
                            }
                        )
                        break
                    results.append(
                        {"arm": _slug, "round": _round_index, "status": "done"}
                    )
    return pending, results


@app.cell
def run_status(mo, results, run_button):
    if run_button.value and results:
        _view = mo.vstack(
            [
                mo.md("## Arm progress"),
                mo.ui.table(results),
            ]
        )
    else:
        _view = mo.callout(
            "Press **Run selected arms** to start the experiment.", kind="neutral"
        )
    _view
    return


@app.cell
def approval_gate(Path, json, mode_guardagent, mo, pending, splits):
    waiting = [
        directory
        for directory in dict.fromkeys(pending)
        if not mode_guardagent.status(Path(directory))["approved"]
    ]
    if not waiting:
        _view = mo.callout(
            "No GuardAgent candidates are awaiting approval.", kind="neutral"
        )
    else:
        blocks = []
        for directory in waiting:
            directory = Path(directory)
            reviewed_sha256 = mode_guardagent.status(directory)["candidate_sha256"]
            provenance = directory / "provenance.json"
            parent = None
            if provenance.exists():
                parent_text = json.loads(
                    provenance.read_text(encoding="utf-8")
                ).get("parent")
                parent = Path(parent_text) if parent_text else None
            blocks.append(
                mo.vstack(
                    [
                        mo.md(f"### Candidate `{directory}`"),
                        mo.ui.code_editor(
                            mode_guardagent.policy_diff(parent, directory),
                            language="python",
                            disabled=True,
                        ),
                        mo.ui.button(
                            label=f"Approve and fit cutoff: {directory.name}",
                            on_click=lambda _button, directory=directory, reviewed_sha256=reviewed_sha256: mode_guardagent.approve_update(
                                directory, splits["train_subset"], reviewed_sha256=reviewed_sha256,
                            ),
                        ),
                    ]
                )
            )
        _view = mo.vstack(
            [
                mo.md("## GuardAgent approval gate"),
                *blocks,
                mo.md("Re-run the arm after approving to continue."),
            ]
        )
    _view
    return


@app.cell
def comparison(Path, json, mode_arms, mode_measures, mo, root):
    rows = []
    measures_by_slug = {}
    for measures_path in sorted(root.glob("arms/*/round_*/measure/measures.json")):
        _slug = measures_path.parts[-4]
        _round_index = int(measures_path.parts[-3].removeprefix("round_"))
        measures = json.loads(measures_path.read_text(encoding="utf-8"))
        measures_by_slug[f"{_slug}-{_round_index}"] = measures["system"]
        row = {"arm": _slug, "round": _round_index}
        for name, value in measures["system"].items():
            if isinstance(value, dict) and "value" in value:
                row[name] = value["value"]
        rows.append(row)
    if not rows:
        _view = mo.callout("No measures yet.", kind="neutral")
    else:
        complement = mode_measures.complementarity_rows(measures_by_slug)
        _view = mo.vstack(
            [
                mo.md("## Per-round system measures"),
                mo.ui.table(rows),
                mo.md("## Complementarity (held-out variants, multi − best single)"),
                mo.ui.table(complement) if complement else mo.md("No matched-pool complementarity scores yet."),
            ]
        )
    _view
    return


@app.cell
def upload(drive_control, fs, mo, root, mode_storage):
    _view = None
    if drive_control.value:
        mode_storage.finish_step(root, {"artifact_root": str(root)}, fs, "MoDE/rq1/frozen-experts/majority")
        _view = mo.callout("Artifact root uploaded to Drive.", kind="success")
    _view
    return


if __name__ == "__main__":
    app.run()
