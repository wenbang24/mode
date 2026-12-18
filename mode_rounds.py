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
    - By default (`fn_fp_merged`), a false positive goes only to updating
      guardrails that blocked the prompt. The explicit `fn_only` option ignores
      false positives.
    - For RQ2, supply the trained router checkpoint. The router assigns misses
      and false blocks; random matches each per-round budget separately.
      All-on uses every guardrail for misses and every blocker for false blocks.
      The no-update control stays frozen, while FP-only handles false blocks
      and requires `fn_fp_merged`.

    Every step is resumable and shared across arms through the verdict store
    and content-addressed update cache in `artifacts/mode/`. GuardAgent
    updates are approved automatically after technical validation and cutoff fitting.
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
        value="fn_fp_merged",
        label="FP training mode",
    )
    adasteer_cutoff_control = mo.ui.checkbox(
        value=True, label="Refit AdaSteer cutoff each round (forced-choice bundles only)"
    )
    adasteer_hd_refit_control = mo.ui.checkbox(
        value=False, label="Refit AdaSteer harmfulness direction (forced-choice bundles only)"
    )
    updater_preset_control = mo.ui.dropdown(
        options=["legacy", "two_sided_recalibrated"], value="legacy", label="RQ2 updater preset"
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
    ga_flip_cap_control = mo.ui.number(
        start=0, value=5, step=1, label="GuardAgent replay flip cap (Aider only)"
    )
    ga_mode_control = mo.ui.dropdown(
        options={"Aider edits": "aider", "Full rewrite (archive reproduction)": "full_rewrite"},
        value="Aider edits", label="GuardAgent updater",
    )
    hd_tolerance_control = mo.ui.number(
        start=0, stop=100, value=1, step=0.1, label="AdaSteer harmful refusal tolerance (percentage points)"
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
            adasteer_cutoff_control,
            adasteer_hd_refit_control,
            updater_preset_control,
            upstream_control,
            adasteer_control,
            model_id_control,
            validation_control,
            test_control,
            mo.hstack([workers_control, ga_batch_control]),
            ga_mode_control,
            ga_flip_cap_control,
            hd_tolerance_control,
            drive_control,
        ]
    )
    return (
        adasteer_control,
        adasteer_cutoff_control,
        adasteer_hd_refit_control,
        arms_control,
        batch_control,
        device_control,
        drive_control,
        fp_mode_control,
        ga_batch_control,
        ga_flip_cap_control,
        ga_mode_control,
        hd_tolerance_control,
        model_id_control,
        router_checkpoint_control,
        s0_control,
        splits_control,
        test_control,
        upstream_control,
        updater_preset_control,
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
    _split_root = mode_data.resolve_split_dir(Path(splits_control.value).expanduser().resolve())
    splits = mode_data.load_splits(_split_root)
    s0_dir = Path(s0_control.value).expanduser().resolve()
    s0 = mode_verdicts.load_system(s0_dir / "system.json")
    mode_data.assert_s0_fitting_split(s0, _split_root, splits["train_subset"])
    aegis_validation = read_cases(
        Path(validation_control.value).expanduser().resolve(), expected_rows=None
    )
    aegis_test = read_cases(
        Path(test_control.value).expanduser().resolve(), expected_rows=None
    )
    mode_data.assert_disjoint(splits, aegis_test)
    return aegis_test, aegis_validation, s0, s0_dir, splits


@app.cell
def verdict_store(
    Path, WORKSPACE, adasteer_cutoff_control, adasteer_hd_refit_control, ga_flip_cap_control,
    ga_mode_control, hd_tolerance_control, json, mode_rounds, mode_verdicts, s0_control,
    updater_preset_control,
):
    workspace = WORKSPACE / "artifacts/mode"
    root = workspace / "frozen-experts" / "majority"
    try:
        system_path = Path(s0_control.value).expanduser().resolve() / "system.json"
        system = json.loads(system_path.read_text(encoding="utf-8"))
        bundle_path = Path(system["adasteer"]).expanduser().resolve() / "bundle.json"
        metadata = json.loads(bundle_path.read_text(encoding="utf-8"))
        forced_choice = metadata["verdict_mode"] != "generate"
    except (OSError, ValueError, TypeError, KeyError):
        forced_choice = True
    if updater_preset_control.value == "two_sided_recalibrated":
        hd = f"{hd_tolerance_control.value:g}" if forced_choice and adasteer_hd_refit_control.value else "off"
        if not forced_choice:
            hd = "off-no-adasteer-cutoff"
        root = root / f"two-sided-recalibrated-v2-hd-{hd}"
    elif forced_choice and adasteer_hd_refit_control.value:
        root = root / f"adasteer-cutoff-v1-hd-{hd_tolerance_control.value:g}"
    elif forced_choice and adasteer_cutoff_control.value:
        root = root / "adasteer-cutoff-v1"
    if ga_mode_control.value == "aider":
        root = root / f"aider-v1-flips-{int(ga_flip_cap_control.value)}"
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
    adasteer_cutoff_control,
    adasteer_hd_refit_control,
    arms_control,
    batch_control,
    bundle_tune_rows,
    device_control,
    fp_mode_control,
    ga_batch_control,
    ga_flip_cap_control,
    ga_mode_control,
    hd_tolerance_control,
    json,
    local_server,
    mode_arms,
    mode_data,
    mode_guardagent,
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
    updater_preset_control,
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
            _calibration_rows = None
            _update_cache_settings = None
            _round_splits = splits
            _valid_rows = aegis_validation
            _two_sided = updater_preset_control.value == "two_sided_recalibrated"
            _forced_choice = adasteer_meta.get("verdict_mode") == "forced_choice"
            _hd_refit = _forced_choice and adasteer_hd_refit_control.value
            _adasteer_recalibrate = _forced_choice and (
                adasteer_cutoff_control.value or _two_sided or _hd_refit
            )
            if _adasteer_recalibrate or _two_sided:
                from scripts.training_cases import normalize_prompt, prompt_label_sha256

                _calibration_rows, _evaluation_rows = mode_data.reserve_cutoff_calibration(
                    splits, tune_rows,
                )
                _calibration_keys = {normalize_prompt(row["prompt"]) for row in _calibration_rows}
                _valid_rows = [
                    row for row in aegis_validation
                    if normalize_prompt(row["prompt"]) not in _calibration_keys
                ]
                _round_splits = {**splits, "validation_pool": _evaluation_rows}
                _calibration_key = "adasteer_cutoff_calibration" if _adasteer_recalibrate else "cutoff_calibration"
                _update_cache_settings = {
                    _calibration_key: prompt_label_sha256(_calibration_rows),
                    **({"packet_neighbors": 2, "packet_encoder_revision": mode_rounds.replay_mod.PACKET_ENCODER_REVISION}
                       if _two_sided else {}),
                    **({"piguard_l2_sp": 1.0} if _two_sided else {}),
                    **({"adasteer_hd_refit": True, "adasteer_harmful_tolerance": hd_tolerance_control.value / 100}
                       if _hd_refit else {}),
                }

            def runners_for(system):
                return mode_runtime.build_runners(
                    system,
                    piguard_cache_root=piguard_cache,
                    official_root=official_root,
                    adasteer_model_id=model_id,
                    device=device,
                )

            def frozen_rows(_round_index):
                return mode_rounds.known_frozen_rows(
                    splits, aegis_test if _calibration_rows is not None else (),
                )

            def system_for(_slug, _round_index):
                if _round_index == 1:
                    return s0
                path = (
                    mode_rounds.arm_round_dir(root, _slug, _round_index - 1)
                    / "update/system.json"
                )
                return mode_verdicts.load_system(path)

            def approve_guardagent(candidate):
                mode_guardagent.auto_approve_update(
                    candidate, _calibration_rows if _two_sided else splits["train_subset"],
                    cutoff_split="calibration" if _two_sided else "round0_train",
                    api_base=_api_base, model=_model,
                    timeout=_timeout, progress=lambda message: print(message, flush=True),
                )

            updaters = mode_rounds.make_updaters(
                upstream_dir=Path(upstream_control.value).expanduser().resolve(),
                official_root=official_root,
                valid_rows=_valid_rows,
                tune_rows=tune_rows,
                adasteer_cutoff_calibration_rows=_calibration_rows if _adasteer_recalibrate else None,
                adasteer_hd_refit=_hd_refit,
                adasteer_harmful_tolerance=hd_tolerance_control.value / 100 if _hd_refit else 0.01,
                piguard_cutoff_calibration_rows=_calibration_rows if _two_sided else None,
                piguard_l2_sp=1.0 if _two_sided else 0.0,
                guardagent_mode=ga_mode_control.value,
                guardagent_replay_flip_cap=int(ga_flip_cap_control.value),
                guardagent_calibration_rows=_calibration_rows if _two_sided else splits["train_subset"],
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
                "splits": _round_splits,
                "seed": 42,
                "runners_for": runners_for,
                "call_llm": call_llm,
                "model_timeout": _timeout,
                "judge": judge,
                "updaters": updaters,
                "update_cache_settings": _update_cache_settings,
                "packet_neighbors": 2 if _two_sided else 0,
                "adasteer_hd_refit": _hd_refit,
                "packet_encoder": mode_rounds.replay_mod.PacketEncoder() if _two_sided else None,
                "guardagent_approver": approve_guardagent,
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
                if ctx["router"].stateful:
                    ctx["router_calibration_rows"] = (
                        _calibration_rows if _calibration_rows is not None
                        else mode_data.reserve_cutoff_calibration(splits, tune_rows)[0]
                    )

                def router_budget(round_index):
                    _assignment = mode_rounds.arm_round_dir(
                        root, mode_arms.arm_slug("router", fp_mode, _router_sha256), round_index
                    ) / "assign/assignment.json"
                    return json.loads(_assignment.read_bytes())

                ctx["router_pairs"] = lambda round_index: router_budget(round_index)["pairs"]
                ctx["router_fp_pairs"] = lambda round_index: router_budget(round_index)["fp_pairs"]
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
def comparison(json, mode_rounds, mo, root):
    rows = []
    arm_root = root / "arms" / mode_rounds.ROUND_RECIPE
    for measures_path in sorted(arm_root.glob("*/round_*/measure/measures.json")):
        _slug = measures_path.parts[-4]
        _round_index = int(measures_path.parts[-3].removeprefix("round_"))
        measures = json.loads(measures_path.read_text(encoding="utf-8"))
        row = {"arm": _slug, "round": _round_index}
        for name, value in measures["system"].items():
            if isinstance(value, dict) and "value" in value:
                row[name] = value["value"]
        rows.append(row)
    if not rows:
        _view = mo.callout("No measures yet.", kind="neutral")
    else:
        _view = mo.vstack([mo.md("## Per-round system measures"), mo.ui.table(rows)])
    _view
    return


@app.cell
def upload(drive_control, fs, mo, root, mode_storage):
    _view = None
    if drive_control.value:
        _remote = "MoDE/rq1/frozen-experts/majority"
        _remote += "".join(
            "/" + part for part in root.parts[-2:]
            if part.startswith(("two-sided-recalibrated-", "adasteer-cutoff-v1", "aider-v1-flips-"))
        )
        mode_storage.finish_step(root, {"artifact_root": str(root)}, fs, _remote)
        _view = mo.callout("Artifact root uploaded to Drive.", kind="success")
    _view
    return


if __name__ == "__main__":
    app.run()
