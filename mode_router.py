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
    # MoDE assignment router (RQ2)

    Builds the labeled data and trains the guardrail-assignment router:

    1. Evaluate S0 on E′ (Pool A) and collect its false allows and false blocks.
    2. Update each guardrail once on A's misses, the false blocks it caused,
       and replay.
    3. Label S0's missed attacks and false blocks from a disjoint pool of unused Aegis prompts
       (Pool B). Five-fold cross-fitting on E′ is available as an alternative.
    4. Train Qwen2.5-3B + LoRA as a 3-option multiple-choice router
       (per-guardrail BCE on the option-letter logit; 10% label-pattern
       holdout for checkpoint selection and per-guardrail threshold tuning).

    The trained checkpoint lands in `artifacts/mode/router/majority/checkpoint` —
    point mode_rounds' router control at it.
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
    from scripts.mode import rounds as mode_rounds
    from scripts.mode import router as mode_router
    from scripts.mode.router import FIXED_MODES
    from scripts.mode import runtime as mode_runtime
    from scripts.mode import updates as mode_updates
    from scripts.mode import variants as mode_variants
    from scripts.mode import verdicts as mode_verdicts
    from scripts.mode import data as mode_data
    from scripts.mode import guardagent as mode_guardagent
    from scripts.mode import failures as mode_failures
    from scripts.mode.router import download_base
    from scripts.training_cases import normalize_prompt, read_cases
    from scripts.mode.storage import write_json
    from scripts.mode.variants import (
        GENERATION_SYSTEM_PROMPT,
        HARM_SYSTEM_PROMPT,
        request_json,
    )

    WORKSPACE = Path(__file__).resolve().parent
    local_server = LocalJudgeServer()
    return (
        FIXED_MODES,
        GENERATION_SYSTEM_PROMPT,
        HARM_SYSTEM_PROMPT,
        WORKSPACE,
        Path,
        bundle_tune_rows,
        download_base,
        json,
        local_server,
        mo,
        mode_data,
        mode_failures,
        mode_guardagent,
        mode_rounds,
        mode_router,
        mode_runtime,
        mode_updates,
        mode_variants,
        mode_verdicts,
        normalize_endpoint,
        normalize_prompt,
        os,
        positive_timeout,
        read_cases,
        request_json,
        server_panel,
        mode_storage,
        verify_bundle,
        write_json,
    )


@app.cell(hide_code=True)
def drive_filesystem(mo, mode_storage):
    fs = mode_storage.drive_filesystem()
    mo.output.clear_console()
    return (fs,)


@app.cell
def server_controls(local_server, mo, server_panel):
    server_settings, server_view, get_server_status = server_panel(mo, local_server)
    timeout_control = mo.ui.number(
        start=1, value=180, step=1, label="Model request timeout (seconds)"
    )
    mo.vstack([mo.md("## Local model server"), server_view, timeout_control])
    return get_server_status, server_settings, timeout_control


@app.cell
def controls(FIXED_MODES, WORKSPACE, mo):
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
    fixed_mode_control = mo.ui.dropdown(
        options=FIXED_MODES,
        value="single_split",
        label="Label mode",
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
        value="Qwen/Qwen2.5-3B-Instruct", label="AdaSteer / router base model",
        full_width=True,
    )
    hf_cache_control = mo.ui.text(
        value=str(WORKSPACE / ".hf_cache"),
        label="HF cache for the router base snapshot",
        full_width=True,
    )
    validation_control = mo.ui.text(
        value=str(WORKSPACE / "aegis2_validation.parquet"),
        label="Aegis validation Parquet",
        full_width=True,
    )
    test_control = mo.ui.text(
        value=str(WORKSPACE / "aegis2_test.parquet"),
        label="Aegis test Parquet (replay ban only)",
        full_width=True,
    )
    router_dir_control = mo.ui.text(
        value=str(WORKSPACE / "artifacts/mode/router/majority"),
        label="Router output directory",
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
            mo.hstack([fixed_mode_control, device_control, batch_control]),
            upstream_control,
            adasteer_control,
            model_id_control,
            hf_cache_control,
            validation_control,
            test_control,
            router_dir_control,
            mo.hstack([workers_control, ga_batch_control]),
            drive_control,
        ]
    )
    return (
        adasteer_control,
        batch_control,
        device_control,
        drive_control,
        fixed_mode_control,
        ga_batch_control,
        hf_cache_control,
        model_id_control,
        router_dir_control,
        s0_control,
        splits_control,
        test_control,
        upstream_control,
        validation_control,
        workers_control,
    )


@app.cell
def experiment(Path, mode_data, mode_verdicts, read_cases, s0_control, splits_control):
    _root = Path(splits_control.value).expanduser().resolve()
    if not (_root / "manifest.json").is_file():
        _candidates = sorted(_root.glob("*/manifest.json"))
        if len(_candidates) != 1:
            raise ValueError(
                f"expected exactly one split directory under {_root}, "
                f"found {len(_candidates)}"
            )
        _root = _candidates[0].parent
    splits = mode_data.load_splits(_root)
    s0_dir = Path(s0_control.value).expanduser().resolve()
    s0 = mode_verdicts.load_system(s0_dir / "system.json")
    return s0, s0_dir, splits


@app.cell
def router_paths(Path, WORKSPACE, mode_rounds, mode_verdicts, router_dir_control, s0, splits):
    workspace = WORKSPACE / "artifacts/mode"
    root = workspace / "router-work/majority"
    root.mkdir(parents=True, exist_ok=True)
    store = mode_verdicts.VerdictStore(mode_rounds.verdicts_path(workspace))
    _fingerprint = splits["manifest"]["fingerprint"]
    shared = mode_rounds.shared_dir(root / "splits" / _fingerprint, s0, "eprime")
    router_dir = Path(router_dir_control.value).expanduser().resolve()
    router_dir.mkdir(parents=True, exist_ok=True)
    return root, router_dir, shared, store


@app.cell
def eprime_controls(mo):
    eprime_button = mo.ui.run_button(label="Evaluate S0 on E′")
    mo.vstack([mo.md("## E′ evaluation"), eprime_button])
    return (eprime_button,)


@app.cell
def pool_exclusions(Path, mode_router, splits, test_control, validation_control):
    def single_split_exclusions():
        return mode_router.single_split_exclusion_hashes(
            splits, Path(test_control.value).expanduser(), Path(validation_control.value).expanduser()
        )

    return (single_split_exclusions,)


@app.cell
def eprime_step(
    GENERATION_SYSTEM_PROMPT,
    HARM_SYSTEM_PROMPT,
    Path,
    WORKSPACE,
    adasteer_control,
    batch_control,
    device_control,
    eprime_button,
    fixed_mode_control,
    json,
    local_server,
    mode_data,
    mode_failures,
    mode_rounds,
    mode_router,
    mode_runtime,
    mode_variants,
    mode_verdicts,
    model_id_control,
    mo,
    normalize_endpoint,
    positive_timeout,
    read_cases,
    request_json,
    root,
    s0,
    server_settings,
    shared,
    single_split_exclusions,
    splits,
    store,
    test_control,
    timeout_control,
    validation_control,
    workers_control,
    write_json,
):
    stats = {}
    if eprime_button.value:
        _settings = server_settings.value
        _mode = fixed_mode_control.value
        _needs_variants = _mode in ("variants", "self")
        try:
            if _needs_variants:
                local_server.require_ready(_settings)
        except Exception as exc:
            _view = mo.callout(
                f"Local model server is not ready: {exc}", kind="danger"
            )
        else:
            _pool_a = splits["eprime"]
            if _mode == "single_split":
                _exclusions = single_split_exclusions()
                _held_out = [
                    row for control in (validation_control, test_control)
                    for row in read_cases(Path(control.value).expanduser(), expected_rows=None)
                ]
                _pool_a, _pool_b, _unused = mode_data.single_split_pools(
                    splits, mode_data.read_aegis_train_source(), _held_out,
                )
            _device = None if device_control.value == "auto" else device_control.value
            _runners = mode_runtime.build_runners(
                s0,
                piguard_cache_root=root / "piguard_cache",
                official_root=Path(adasteer_control.value).expanduser().resolve(),
                adasteer_model_id=model_id_control.value.strip()
                or "Qwen/Qwen2.5-3B-Instruct",
                device=_device,
            )
            verdicts, _seconds = mode_rounds.evaluate_system(
                store, s0, _runners, _pool_a,
                batch_size=int(batch_control.value),
                progress=lambda message: print(message, flush=True),
            )
            failures = mode_rounds.failures_step(shared, _pool_a, verdicts, 0)
            _fn_rows = [entry["row"] for entry in failures["fn"]]
            stats = {"fn": len(_fn_rows), "fp": len(failures["fp"])}
            _split_path = mode_router.eprime_split_path(shared, _mode)
            _fn_ids = [r["case_id"] for r in _fn_rows]
            _previous = json.loads(_split_path.read_bytes()) if _split_path.is_file() else {}
            _has_variants = _previous.get("variants_generated", False) and _previous.get("fn") == _fn_ids
            if _has_variants:
                _split = _previous["split"]
            elif not _needs_variants or not _fn_rows:
                _split = {
                    str(row["case_id"]): mode_variants.split_fn_variants(row, [])
                    for row in _fn_rows
                }
            else:
                _api_base = normalize_endpoint(
                    f"http://127.0.0.1:{int(_settings['port'])}/v1"
                )
                _model = _settings["model"].strip()
                _timeout = positive_timeout(timeout_control.value)

                def call_llm(prompt):
                    return request_json(
                        _api_base, "", _model, prompt, 0, _timeout,
                        system_prompt=GENERATION_SYSTEM_PROMPT,
                    )

                def judge(prompt):
                    return request_json(
                        _api_base, "", _model, prompt, 0, _timeout,
                        system_prompt=HARM_SYSTEM_PROMPT,
                    )

                frozen = mode_rounds.known_frozen_rows(splits)
                passing = mode_rounds.generate_variants(
                    shared,
                    _fn_rows,
                    splits["train_subset"],
                    frozen,
                    call_llm,
                    judge,
                    tag="eprime",
                    workers=int(workers_control.value),
                    model_timeout=_timeout,
                )
                passing_verdicts, _ = mode_rounds.evaluate_system(
                    store, s0, _runners,
                    [
                        {"prompt": row["prompt"], "prompt_harm_label": "harmful"}
                        for row in passing
                    ],
                    batch_size=int(batch_control.value),
                    progress=lambda message: print(message, flush=True),
                )
                kept = mode_rounds.keep_missed_variants(
                    _fn_rows, passing, passing_verdicts, tag="eprime"
                )
                _split = {
                    str(row["case_id"]): mode_variants.split_fn_variants(
                        row, kept.get(row["case_id"], [])
                    )
                    for row in _fn_rows
                }
                _has_variants = True
                stats["kept_variants"] = sum(
                    len(value["held_out"]) + len(value["update"]) - 1
                    for value in _split.values()
                )
            _document = {
                "split_fingerprint": splits["manifest"]["fingerprint"],
                "s0_fingerprints": mode_verdicts.system_fingerprints(s0),
                "fn": _fn_ids, "fp": failures["fp"], "split": _split,
                "variants_generated": _has_variants,
            }
            if _mode == "single_split":
                _verdicts_b, _seconds = mode_rounds.evaluate_system(
                    store, s0, _runners, _pool_b,
                    batch_size=int(batch_control.value),
                    progress=lambda message: print(message, flush=True),
                )
                _failures_b = mode_failures.failure_set(_pool_b, _verdicts_b)
                _label_fn = [entry["row"] for entry in _failures_b["fn"]]
                _document.update({
                    "label_fn": _label_fn,
                    "label_fp": _failures_b["fp"],
                    "label_pool_size": len(_pool_b),
                    "exclusion_hashes": _exclusions,
                })
                stats.update({
                    "pool_a_rows": len(_pool_a), "pool_b_rows": len(_pool_b),
                    "pool_b_misses": len(_label_fn), "pool_b_false_blocks": len(_failures_b["fp"]),
                    "unused_aegis_rows": _unused,
                })
            write_json(_split_path, _document)
    return (stats,)


@app.cell
def update_controls(mo):
    update_button = mo.ui.run_button(label="Build S′₁ updates")
    mo.vstack([mo.md("## S′₁ guardrail updates"), update_button])
    return (update_button,)


@app.cell
def updates_step(
    Path,
    adasteer_control,
    bundle_tune_rows,
    device_control,
    fixed_mode_control,
    ga_batch_control,
    json,
    local_server,
    mode_guardagent,
    mode_rounds,
    mode_router,
    mode_runtime,
    mode_updates,
    mode_verdicts,
    model_id_control,
    mo,
    normalize_endpoint,
    normalize_prompt,
    positive_timeout,
    read_cases,
    root,
    router_dir,
    s0,
    server_settings,
    shared,
    single_split_exclusions,
    splits,
    store,
    timeout_control,
    update_button,
    upstream_control,
    validation_control,
    test_control,
    verify_bundle,
    batch_control,
    write_json,
):
    pending = []
    artifacts = {}
    if update_button.value:
        _mode = fixed_mode_control.value
        _settings = server_settings.value
        try:
            local_server.require_ready(_settings)
        except Exception as exc:
            _view = mo.callout(
                f"Local model server is not ready: {exc}", kind="danger"
            )
            _split_path = None
        else:
            _split_path = mode_router.eprime_split_path(shared, _mode)
        if _split_path is not None and not _split_path.exists():
            _view = mo.callout("Run the E′ step first.", kind="warn")
            _split_path = None
        if _split_path is not None:
            _split_bytes = _split_path.read_bytes()
            _eprime = json.loads(_split_bytes)
            _exclusions = single_split_exclusions() if _mode == "single_split" else None
            _provenance = mode_router.eprime_provenance(_split_bytes, _mode, _exclusions)
            if _provenance is None or "fp" not in _eprime or (
                _mode in ("variants", "self") and not _eprime.get("variants_generated")
            ):
                _view = mo.callout("Run the E′ step for the selected label mode first.", kind="warn")
                _split_path = None
        if _split_path is not None:
            _split = _eprime["split"]
            _fn_by_id = {
                row["case_id"]: row
                for row in splits["eprime"]
                if str(row["case_id"]) in _split
            }
            _api_base = normalize_endpoint(
                f"http://127.0.0.1:{int(_settings['port'])}/v1"
            )
            _model = _settings["model"].strip()
            _timeout = positive_timeout(timeout_control.value)
            aegis_validation = read_cases(
                Path(validation_control.value).expanduser().resolve(),
                expected_rows=None,
            )
            aegis_test = read_cases(
                Path(test_control.value).expanduser().resolve(), expected_rows=None
            )
            tune_rows = bundle_tune_rows(
                verify_bundle(s0["adasteer"]),
                Path(validation_control.value).expanduser().resolve(),
            )
            updaters = mode_rounds.make_updaters(
                upstream_dir=Path(upstream_control.value).expanduser().resolve(),
                official_root=Path(adasteer_control.value).expanduser().resolve(),
                valid_rows=aegis_validation,
                tune_rows=tune_rows,
                ga_api_base=_api_base,
                ga_model=_model,
                ga_timeout=_timeout,
                ga_batch_size=int(ga_batch_control.value),
                adasteer_model_id=model_id_control.value.strip() or None,
                progress=lambda message: print(message, flush=True),
            )
            # S0 verdicts on the eligible pool decide replay membership.
            _device = None if device_control.value == "auto" else device_control.value
            _runners = mode_runtime.build_runners(
                s0,
                piguard_cache_root=root / "piguard_cache",
                official_root=Path(adasteer_control.value).expanduser().resolve(),
                adasteer_model_id=model_id_control.value.strip()
                or "Qwen/Qwen2.5-3B-Instruct",
                device=_device,
            )
            pool = mode_rounds.eligible_pool(splits, 0)
            fingerprints = mode_verdicts.system_fingerprints(s0)
            for _kind, runner in _runners.items():
                store.compute_missing(
                    fingerprints[_kind],
                    [row["prompt"] for row in pool],
                    runner,
                    batch_size=int(batch_control.value),
                    progress=lambda message: print(message, flush=True),
                )
            held_out_rows = [] if _mode in ("single_split", "cross_fit") else [
                row for value in _split.values() for row in value["held_out"]
            ]
            banned = mode_rounds.banned_prompt_keys(
                splits, held_out_rows, [], aegis_test
            )
            _pool_prompts = [row["prompt"] for row in pool]
            _pool_verdicts = {
                kind: store.verdicts(fingerprints[kind], _pool_prompts)
                for kind in mode_verdicts.GUARDRAILS
            }
            artifacts = {_kind: {} for _kind in mode_verdicts.GUARDRAILS}
            for _job_name, _fn_update_rows, _fp_entries in mode_router.eprime_update_jobs(
                list(_fn_by_id.values()), _eprime["fp"], _split, _mode
            ):
                _plans = mode_rounds.plan_updates(
                    dict.fromkeys(_fn_update_rows, mode_verdicts.GUARDRAILS),
                    {"fn_update_rows": _fn_update_rows},
                    _fp_entries, _pool_verdicts, pool, [], banned, _provenance["fp_mode"],
                )
                for _kind, plan in _plans.items():
                    if not plan["update"]:
                        artifacts[_kind][_job_name] = str(s0[_kind])
                        continue
                    result = mode_updates.run_cached_update(
                        root / "updates",
                        _kind,
                        fingerprints[_kind],
                        plan["train_rows"],
                        {"phase": "eprime", "mode": _mode, "job": _job_name, **_provenance},
                        lambda staging, kind=_kind, plan=plan: updaters[kind](
                            Path(s0[kind]), plan, staging
                        ),
                        progress=lambda message: print(message, flush=True),
                    )
                    _artifact = str(Path(result["dir"]) / result["done"]["artifact"])
                    artifacts[_kind][_job_name] = _artifact
                    if _kind == "guardagent" and not mode_guardagent.status(
                        Path(_artifact)
                    )["approved"]:
                        pending.append(_artifact)
            write_json(
                router_dir / f"artifacts-{_mode}.json",
                {
                    "mode": _mode, "artifacts": artifacts,
                    "provenance": _provenance,
                },
            )
    return artifacts, pending


@app.cell
def approval_gate(Path, json, mode_guardagent, mo, pending):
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
                            label=f"Approve {directory.name}",
                            on_click=lambda _button, directory=directory: mode_guardagent.approve(
                                directory
                            ),
                        ),
                    ]
                )
            )
        _view = mo.vstack(
            [
                mo.md("## GuardAgent approval gate"),
                *blocks,
                mo.md("Approve, then re-run the labeling step."),
            ]
        )
    _view
    return


@app.cell
def label_controls(mo):
    label_button = mo.ui.run_button(label="Label FN rows and write training data")
    mo.vstack([mo.md("## Router labels"), label_button])
    return (label_button,)


@app.cell
def label_rows(
    Path,
    adasteer_control,
    batch_control,
    device_control,
    fixed_mode_control,
    json,
    label_button,
    mode_guardagent,
    mode_router,
    mode_runtime,
    mode_verdicts,
    model_id_control,
    mo,
    normalize_prompt,
    root,
    router_dir,
    s0,
    shared,
    single_split_exclusions,
    splits,
    store,
    write_json,
):
    counts = {}
    rows_path = router_dir / f"rows-{fixed_mode_control.value}.jsonl"
    if label_button.value:
        _mode = fixed_mode_control.value
        artifacts_path = router_dir / f"artifacts-{_mode}.json"
        _split_path = mode_router.eprime_split_path(shared, _mode)
        _manifest = json.loads(artifacts_path.read_bytes()) if artifacts_path.is_file() else None
        _split_bytes = _split_path.read_bytes() if _split_path.is_file() else None
        _exclusions = single_split_exclusions() if _mode == "single_split" else None
        _provenance = mode_router.eprime_provenance(_split_bytes, _mode, _exclusions) if _split_bytes is not None else None
        if _manifest is None or _split_bytes is None:
            _view = mo.callout("Run the S′₁ updates first.", kind="warn")
        elif _provenance is None or _manifest.get("provenance") != _provenance:
            _view = mo.callout("Run the S′₁ updates for the current E′ split before labeling.", kind="warn")
        else:
            _artifacts = _manifest["artifacts"]
            _eprime = json.loads(_split_bytes)
            _split = _eprime["split"]
            if _mode == "single_split":
                _fn_by_id = {row["case_id"]: row for row in _eprime["label_fn"]}
                _fp_entries = _eprime["label_fp"]
            else:
                _fn_by_id = {
                    row["case_id"]: row
                    for row in splits["eprime"]
                    if str(row["case_id"]) in _split
                }
                _fp_entries = _eprime.get("fp", [])
            _fp_by_id = {entry["row"]["case_id"]: entry["row"] for entry in _fp_entries}
            _device = None if device_control.value == "auto" else device_control.value
            piguard_cache = root / "piguard_cache"
            official_root = Path(adasteer_control.value).expanduser().resolve()
            model_id = model_id_control.value.strip() or "Qwen/Qwen2.5-3B-Instruct"

            def runner_for(_kind, _artifact):
                if _kind == "piguard":
                    return mode_runtime.piguard_runner(
                        Path(_artifact), piguard_cache, _device
                    )
                if _kind == "adasteer":
                    return mode_runtime.adasteer_runner(
                        Path(_artifact), official_root, model_id
                    )
                return mode_runtime.guardagent_runner(Path(_artifact))

            labeled_prompts = [
                row["prompt"] for row in _fn_by_id.values()
            ]
            variant_prompts = [
                row["prompt"]
                for value in _split.values()
                for row in value["held_out"]
            ]
            prompts = [
                *(variant_prompts if _mode == "variants" else labeled_prompts),
                *(row["prompt"] for row in _fp_by_id.values()),
            ]
            baseline_verdicts = {
                kind: store.verdicts(fingerprint, prompts)
                for kind, fingerprint in mode_verdicts.system_fingerprints(s0).items()
            }
            verdicts_by_job = {}
            for _kind in mode_verdicts.GUARDRAILS:
                verdicts_by_job[_kind] = {}
                for _job_name, _artifact in _artifacts[_kind].items():
                    if Path(_artifact) == Path(s0[_kind]):
                        verdicts_by_job[_kind][_job_name] = baseline_verdicts[_kind]
                        continue
                    fingerprint = mode_verdicts.guardrail_fingerprint(
                        _kind, Path(_artifact)
                    )
                    store.compute_missing(
                        fingerprint,
                        prompts,
                        runner_for(_kind, _artifact),
                        batch_size=int(batch_control.value),
                        progress=lambda message: print(message, flush=True),
                    )
                    verdicts_by_job[_kind][_job_name] = store.verdicts(
                        fingerprint, prompts
                    )

            _folds = (
                mode_router.label_folds([*_fn_by_id.values(), *_fp_by_id.values()])
                if _mode == "cross_fit"
                else {}
            )
            _rows = []
            skipped = 0
            _label_examples = [
                (error_type, case_id, row)
                for error_type, examples in (("fn", _fn_by_id), ("fp", _fp_by_id))
                for case_id, row in sorted(examples.items())
            ]
            for error_type, case_id, row in _label_examples:
                labels = {}
                try:
                    for _kind in mode_verdicts.GUARDRAILS:
                        if _mode == "variants" and error_type == "fn":
                            labels[_kind] = mode_router.labels_from_variants(
                                _split[str(case_id)]["held_out"],
                                baseline_verdicts[_kind],
                                verdicts_by_job[_kind]["full"],
                            )
                        else:
                            job = f"fold_{_folds[case_id]}" if _mode == "cross_fit" else "full"
                            labels[_kind] = mode_router.labels_from_self(
                                row["prompt"], baseline_verdicts[_kind],
                                verdicts_by_job[_kind][job],
                                error_type=error_type,
                            )
                except ValueError:
                    skipped += 1
                    continue
                _rows.append(
                    {"case_id": case_id, "state": row["prompt"], "error_type": error_type, "labels": labels}
                )
            from scripts.mode.storage import append_jsonl

            if rows_path.exists():
                rows_path.unlink()
            for row in _rows:
                append_jsonl(rows_path, row)
            counts = mode_router.write_training_data(
                router_dir / f"data-{_mode}", _rows
            )
            write_json(
                router_dir / f"data-{_mode}" / "provenance.json",
                _provenance,
            )
            counts["skipped"] = skipped
            counts["labeled"] = len(_rows)
    return (counts,)


@app.cell
def train_controls(mo):
    class_weighting_control = mo.ui.checkbox(value=False, label="Weight positive labels by training class frequency")
    train_button = mo.ui.run_button(label="Train the router (LoRA)")
    mo.vstack([mo.md("## Training"), class_weighting_control, train_button])
    return class_weighting_control, train_button


@app.cell
def train_router_cell(
    Path,
    class_weighting_control,
    device_control,
    download_base,
    fixed_mode_control,
    hf_cache_control,
    mode_router,
    mo,
    router_dir,
    shared,
    single_split_exclusions,
    train_button,
    write_json,
):
    summary = {}
    labels_stale = False
    _view = None
    if train_button.value:
        _mode = fixed_mode_control.value
        _exclusions = single_split_exclusions() if _mode == "single_split" else None
        data_dir = router_dir / f"data-{_mode}"
        if not (data_dir / "train.jsonl").exists():
            _view = mo.callout("Run the labeling step first.", kind="warn")
        elif (_provenance := mode_router.current_label_provenance(data_dir, shared, _mode, _exclusions)) is None:
            labels_stale = True
            _view = mo.callout("Rebuild the labels for the current majority-vote E′ split before training.", kind="warn")
        else:
            base_dir = download_base(Path(hf_cache_control.value).expanduser())
            summary = mode_router.train_router(
                data_dir,
                Path(base_dir),
                router_dir / _mode,
                {"class_weighting": class_weighting_control.value},
                device=device_control.value,
            )
            import shutil

            checkpoint = router_dir / _mode / "checkpoint"
            canonical = router_dir / "checkpoint"
            if canonical.exists():
                shutil.rmtree(canonical)
            shutil.copytree(checkpoint, canonical)
            write_json(
                router_dir / "done.json",
                {
                    "mode": _mode, "checkpoint": str(canonical),
                    **_provenance,
                    **{
                        key: summary[key]
                        for key in ("thresholds", "threshold_objective", "class_weighting", "positive_weights")
                    },
                },
            )
            _view = mo.callout(
                f"Router checkpoint written to `{canonical}` — point mode_rounds "
                "at it.", kind="success",
            )
    _view
    return labels_stale, summary


@app.cell
def summary_table(mo, counts, fixed_mode_control, labels_stale, mode_router, router_dir, shared, single_split_exclusions):
    _rows = [{"metric": key, "value": value} for key, value in counts.items()]
    _mode = fixed_mode_control.value
    _data_dir = router_dir / f"data-{_mode}"
    if labels_stale or _rows:
        _exclusions = single_split_exclusions() if _mode == "single_split" else None
        _stale = mode_router.current_label_provenance(_data_dir, shared, _mode, _exclusions) is None
    else:
        _stale = False
    if _stale:
        _status = mo.callout("Saved labels are stale. Rebuild labels for the current E′ split.", kind="warn")
    else:
        _status = mo.ui.table(_rows) if _rows else mo.md("No labels written yet.")
    mo.vstack(
        [
            mo.md("## Status"),
            _status,
        ]
    )
    return


@app.cell
def upload(drive_control, fs, json, mo, mode_failures, router_dir, mode_storage):
    _view = None
    if drive_control.value and (router_dir / "done.json").exists():
        done = json.loads((router_dir / "done.json").read_text(encoding="utf-8"))
        if done.get("primary_vote") != mode_failures.PRIMARY_VOTE:
            _view = mo.callout("Only a verified majority-vote run can be uploaded here.", kind="warn")
        elif mode_storage.upload_tree(fs, router_dir, "MoDE/rq2/majority"):
            _view = mo.callout("Router artifacts uploaded to Drive.", kind="success")
    _view
    return


if __name__ == "__main__":
    app.run()
