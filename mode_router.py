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

    1. Score all 10,000 Aegis Unseen prompts with S0.
    2. Update each guardrail using its own mistakes and a balanced sample of its correct
       predictions. Hold out about 10% of its mistakes to check for memorization.
    3. Keep only majority-vote errors for the router. Mask guardrails that were already right.
    4. Train Qwen2.5-3B + LoRA. Use separate router validation prompts for checkpoint
       selection and per-guardrail threshold tuning.

    Point mode_rounds at the checkpoint in the selected router output directory.
    """)
    return


@app.cell
def imports():
    import json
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
    from scripts.mode import router_labels
    from scripts.mode import runtime as mode_runtime
    from scripts.mode import verdicts as mode_verdicts
    from scripts.mode import data as mode_data
    from scripts.mode import guardagent as mode_guardagent
    from scripts.mode import failures as mode_failures
    from scripts.mode.router import download_base
    from scripts.training_cases import read_cases
    from scripts.mode.storage import write_json

    WORKSPACE = Path(__file__).resolve().parent
    local_server = LocalJudgeServer()
    return (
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
        router_labels,
        mode_runtime,
        mode_verdicts,
        normalize_endpoint,
        positive_timeout,
        read_cases,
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
def controls(WORKSPACE, mo):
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
        label="Official Aegis test Parquet (overlap check only)",
        full_width=True,
    )
    router_dir_control = mo.ui.text(
        value=str(WORKSPACE / "artifacts/mode/router/guardrail-mistakes-v1"),
        label="Router output directory",
        full_width=True,
    )
    stateful_router_control = mo.ui.checkbox(value=False, label="Stateful RQ2 router (schema 6)")
    device_control = mo.ui.dropdown(
        options=["auto", "cuda", "cpu"], value="auto", label="Device"
    )
    batch_control = mo.ui.number(
        start=1, value=32, step=1, label="Verdict batch size"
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
            mo.hstack([device_control, batch_control]),
            upstream_control,
            adasteer_control,
            model_id_control,
            hf_cache_control,
            validation_control,
            test_control,
            router_dir_control,
            stateful_router_control,
            ga_batch_control,
            drive_control,
        ]
    )
    return (
        adasteer_control,
        batch_control,
        device_control,
        drive_control,
        ga_batch_control,
        hf_cache_control,
        model_id_control,
        router_dir_control,
        stateful_router_control,
        s0_control,
        splits_control,
        test_control,
        upstream_control,
        validation_control,
    )


@app.cell
def experiment(Path, mode_data, mode_verdicts, read_cases, s0_control, splits_control, test_control):
    _root = mode_data.resolve_split_dir(Path(splits_control.value).expanduser().resolve())
    splits = mode_data.load_splits(_root)
    _test_rows = read_cases(Path(test_control.value).expanduser(), expected_rows=None)
    mode_data.assert_disjoint(splits, _test_rows)
    s0 = mode_verdicts.load_system(Path(s0_control.value).expanduser() / "system.json")
    mode_data.assert_s0_fitting_split(s0, _root, splits["train_subset"])
    return s0, splits


@app.cell
def router_paths(Path, WORKSPACE, mode_rounds, mode_verdicts, router_dir_control, s0, splits, stateful_router_control):
    workspace = WORKSPACE / "artifacts/mode"
    root = workspace / "router-work/majority"
    root.mkdir(parents=True, exist_ok=True)
    store = mode_verdicts.VerdictStore(mode_rounds.verdicts_path(workspace))
    _fingerprint = splits["manifest"]["fingerprint"]
    shared = mode_rounds.shared_dir(root / "splits" / _fingerprint, s0, "router-labels")
    router_dir = Path(router_dir_control.value).expanduser().resolve()
    if stateful_router_control.value:
        shared = shared / "stateful"
        router_dir = router_dir / "stateful"
    router_dir.mkdir(parents=True, exist_ok=True)
    return root, router_dir, shared, store


@app.cell
def profile_inputs(mode_verdicts, router_labels, s0, shared, splits, stateful_router_control):
    metadata = router_labels.profile_metadata(
        splits["manifest"]["fingerprint"], mode_verdicts.system_fingerprints(s0),
        stateful=stateful_router_control.value,
    )
    profile_path = shared / "profile.json"
    rows_by_id = {row["case_id"]: row for row in splits["router_e"]}
    return metadata, profile_path, rows_by_id


@app.cell
def profile_controls(mo):
    profile_button = mo.ui.run_button(label="1 · Score E and plan guardrail updates")
    mo.vstack([mo.md("## Score Aegis Unseen"), profile_button])
    return (profile_button,)


@app.cell
def scoring_inputs(Path, adasteer_control, device_control, mode_runtime, model_id_control, root):
    official_root = Path(adasteer_control.value).expanduser()
    model_id = model_id_control.value.strip() or "Qwen/Qwen2.5-3B-Instruct"
    device = None if device_control.value == "auto" else device_control.value

    def runners_for(system):
        return mode_runtime.build_runners(
            system, piguard_cache_root=root / "piguard_cache",
            official_root=official_root, adasteer_model_id=model_id, device=device,
        )

    return device, model_id, official_root, runners_for


@app.cell
def profile_e(
    Path, batch_control, bundle_tune_rows, metadata, mo, mode_data, mode_failures,
    mode_rounds, mode_runtime, mode_verdicts, profile_button, profile_path, router_labels,
    rows_by_id, runners_for, s0, splits, stateful_router_control, store,
    validation_control, verify_bundle, write_json,
):
    _view = None
    if profile_button.value:
        _runners = runners_for(s0)
        _verdicts, _ = mode_rounds.evaluate_system(
            store, s0, _runners, list(rows_by_id.values()),
            batch_size=int(batch_control.value), progress=print,
        )
        _plan = router_labels.plan_labeling(
            list(rows_by_id.values()), _verdicts, seed=splits["manifest"]["settings"]["seed"]
        )
        if stateful_router_control.value:
            _errors = mode_failures.failure_set(rows_by_id.values(), _verdicts)
            _tune = bundle_tune_rows(
                verify_bundle(s0["adasteer"]), Path(validation_control.value).expanduser(),
            )
            _calibration, _ = mode_data.reserve_cutoff_calibration(splits, _tune)
            _plan["router_states"] = mode_runtime.build_router_states(
                _runners, [*_errors["fn"], *_errors["fp"]], _calibration,
                checkpoint=mode_verdicts.system_fingerprint(s0), round_index=0,
                batch_size=int(batch_control.value),
            )
        write_json(profile_path, {"metadata": metadata, "plan": _plan})
        _view = mo.callout(
            f"Planned updates from {len(rows_by_id) - _plan['excluded_baseline']:,} scored prompts. "
            f"Excluded {_plan['excluded_baseline']:,} with missing verdicts.",
            kind="success",
        )
    _view
    return


@app.cell
def update_controls(mo):
    update_button = mo.ui.run_button(label="2 · Update guardrails")
    mo.vstack([mo.md("## Guardrail updates"), update_button])
    return (update_button,)


@app.cell
def update_guardrails(
    Path, bundle_tune_rows, ga_batch_control, json, local_server, metadata, mo,
    mode_guardagent, mode_rounds, mode_verdicts, model_id, normalize_endpoint, official_root,
    positive_timeout, profile_path, root, router_dir, router_labels, rows_by_id, s0,
    server_settings, shared, splits, timeout_control, update_button,
    upstream_control, validation_control, verify_bundle,
):
    _view = None
    if update_button.value:
        _plan, _provenance = router_labels.load_profile(profile_path, metadata)
        _settings = server_settings.value
        _plans = router_labels.update_plans(_plan, rows_by_id)
        if _plans["guardagent"]["update"]:
            local_server.require_ready(_settings)
        _api_base = normalize_endpoint(f"http://127.0.0.1:{int(_settings['port'])}/v1")
        _model = _settings["model"].strip()
        _timeout = positive_timeout(timeout_control.value)
        _tune_rows = bundle_tune_rows(
            verify_bundle(s0["adasteer"]), Path(validation_control.value).expanduser()
        )
        _updaters = mode_rounds.make_updaters(
            upstream_dir=Path(upstream_control.value).expanduser(),
            official_root=official_root, valid_rows=splits["validation"], tune_rows=_tune_rows,
            ga_api_base=_api_base, ga_model=_model, ga_timeout=_timeout,
            ga_batch_size=int(ga_batch_control.value), adasteer_model_id=model_id, progress=print,
            guardagent_calibration_rows=splits["train_subset"],
        )
        def _approve(candidate):
            mode_guardagent.auto_approve_update(
                candidate, splits["train_subset"], api_base=_api_base,
                model=_model, timeout=_timeout, progress=print,
            )
        _work = shared / _provenance["profile_sha256"]
        _system_path = _work / "update/system.json"
        try:
            _previous = mode_verdicts.system_fingerprints(mode_verdicts.load_system(_system_path))
        except (OSError, ValueError):
            _previous = None
        _result = mode_rounds.updates_step(
            _work, s0, _plans, root / "updates", _updaters,
            fp_mode="fn_fp_merged", guardagent_approver=_approve,
            cache_settings=_provenance,
        )
        _invalidated = False
        if _result["system_path"] is not None and mode_verdicts.system_fingerprints(_result["system"]) != _previous:
            for _marker_path in (router_dir / "data/provenance.json", router_dir / "done.json"):
                try:
                    _marker = json.loads(_marker_path.read_bytes())
                except (FileNotFoundError, ValueError):
                    continue
                if isinstance(_marker, dict) and _marker.get("profile_sha256") == _provenance["profile_sha256"]:
                    _marker_path.unlink(missing_ok=True)
                    _invalidated = True
        _view = mo.callout(
            "Guardrail updates saved. Rebuild router labels before training."
            if _invalidated else "Guardrail updates saved.", kind="success",
        )
    _view
    return


@app.cell
def label_controls(mo):
    label_button = mo.ui.run_button(label="3 · Label errors and check memorization")
    mo.vstack([mo.md("## Router labels"), label_button])
    return (label_button,)


@app.cell
def label_rows(
    batch_control, label_button, metadata, mo, mode_router, mode_verdicts, profile_path,
    router_dir, router_labels, rows_by_id, runners_for, shared, splits, store, write_json,
):
    _view = None
    if label_button.value:
        _plan, _provenance = router_labels.load_profile(profile_path, metadata)
        _system = mode_verdicts.load_system(shared / _provenance["profile_sha256"] / "update/system.json")
        _fingerprints = mode_verdicts.system_fingerprints(_system)
        _runners = runners_for(_system)
        _verdicts = {}
        for _kind, _groups in _plan["groups"].items():
            _prompts = [
                rows_by_id[case_id]["prompt"]
                for cohort in ("trained", "held_out")
                for ids in _groups[cohort].values()
                for case_id in ids
            ]
            store.compute_missing(
                _fingerprints[_kind], _prompts, _runners[_kind],
                batch_size=int(batch_control.value), progress=print,
            )
            _verdicts[_kind] = store.verdicts(_fingerprints[_kind], _prompts)
        _rows, _rates = router_labels.label_examples(
            _plan, rows_by_id, _verdicts, router_states=_plan.get("router_states"),
        )
        _data = router_dir / "data"
        _counts = mode_router.write_training_data(_data, _rows, seed=splits["manifest"]["settings"]["seed"])
        write_json(_data / "provenance.json", {
            **_provenance, "label_dataset_sha256": router_labels.label_dataset_hashes(_data),
        })
        write_json(router_dir / "labeling_summary.json", {
            **_counts, "attempted": len(rows_by_id), "labeled": len(_rows), "memorization_check": _rates,
            "excluded_baseline": _plan.get("excluded_baseline", 0),
            "excluded_router_examples": sum(map(len, _plan["ensemble_errors"].values())) - len(_rows),
            "correct_sample_shortfalls": {kind: group["correct_shortfall"] for kind, group in _plan["groups"].items()},
        })
        _view = mo.vstack([mo.md(f"Labeled {len(_rows):,} ensemble mistakes."), mo.ui.table(_rates)])
    _view
    return


@app.cell
def train_controls(mo):
    class_weighting_control = mo.ui.checkbox(value=False, label="Use class weighting")
    train_button = mo.ui.run_button(label="4 · Train the router (LoRA)")
    mo.vstack([mo.md("## Training"), class_weighting_control, train_button])
    return class_weighting_control, train_button


@app.cell
def train_router_cell(
    Path, class_weighting_control, device_control, download_base, hf_cache_control, metadata,
    mode_router, mo, profile_path, router_dir, router_labels, train_button, write_json,
):
    _view = None
    if train_button.value:
        _data = router_dir / "data"
        _provenance = router_labels.current_label_provenance(_data, profile_path, metadata)
        if _provenance is None:
            _view = mo.callout("Rebuild the labels for this split and S0 before training.", kind="warn")
        else:
            _base = download_base(Path(hf_cache_control.value).expanduser())
            (router_dir / "done.json").unlink(missing_ok=True)
            _summary = mode_router.train_router(
                _data, Path(_base), router_dir, {
                    "class_weighting": class_weighting_control.value,
                    "stateful": metadata["router_schema_version"] == mode_router.SCHEMA_VERSION,
                },
                device=device_control.value,
            )
            _checkpoint = router_dir / "checkpoint"
            write_json(router_dir / "done.json", {
                **_provenance, "checkpoint": str(_checkpoint),
                **{key: _summary[key] for key in (
                    "thresholds", "threshold_objective", "class_weighting", "positive_weights"
                )},
            })
            _view = mo.callout(f"Router checkpoint written to `{_checkpoint}`.", kind="success")
    _view
    return


@app.cell
def upload(drive_control, fs, json, mo, mode_failures, router_dir, mode_storage, router_labels):
    _view = None
    if drive_control.value and (router_dir / "done.json").exists():
        done = json.loads((router_dir / "done.json").read_text(encoding="utf-8"))
        if done.get("primary_vote") != mode_failures.PRIMARY_VOTE or done.get("label_recipe") != router_labels.LABEL_RECIPE:
            _view = mo.callout("Only a verified majority-vote run can be uploaded here.", kind="warn")
        elif not router_labels.completed_label_dataset(router_dir, done):
            _view = mo.callout("Train on the current labels before uploading results.", kind="warn")
        elif mode_storage.upload_tree(
            fs, router_dir, "MoDE/rq2/guardrail-mistakes-v1" + ("/stateful" if router_dir.name == "stateful" else ""),
            exclude_top_level=() if router_dir.name == "stateful" else ("stateful",),
        ):
            _view = mo.callout("Router artifacts uploaded to Drive.", kind="success")
    _view
    return


if __name__ == "__main__":
    app.run()
