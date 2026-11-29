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
    # MoDE round 0: assemble S0

    - **PIGuard**: package a `train_custom_piguard.py` stage2 run dir
      (checkpoints/best_model.pth + checkpoints/best_bundle) into a version
      dir. Train it on the round-0 subset Parquet first.
    - **AdaSteer**: build a *verdict* bundle on the round-0 subset (verdict
      replaces the judge everywhere; tuning uses the 200-row Aegis validation
      sample).
    - **GuardAgent**: "Batch summaries + final synthesis", Confidence output,
      on a stratified 512-row sample of the round-0 subset, then approve the
      candidate policy.

    Finishes with `artifacts/mode/systems/S0/system.json`.
    """)
    return


@app.cell
def imports():
    import json
    from pathlib import Path

    import marimo as mo

    from scripts import unified_policy
    from scripts.mode import storage as mode_storage
    from scripts.local_judge import (
        LocalJudgeServer,
        normalize_endpoint,
        positive_timeout,
        server_panel,
    )
    from scripts.mode import data as mode_data
    from scripts.mode import guardagent as mode_guardagent
    from scripts.mode import piguard as mode_piguard
    from scripts.mode import verdicts as mode_verdicts
    from scripts.training_cases import read_cases, stratified_sample

    WORKSPACE = Path(__file__).resolve().parent
    local_server = LocalJudgeServer()
    return (
        WORKSPACE,
        Path,
        json,
        local_server,
        mo,
        mode_data,
        mode_guardagent,
        mode_piguard,
        mode_verdicts,
        normalize_endpoint,
        positive_timeout,
        read_cases,
        server_panel,
        stratified_sample,
        unified_policy,
        mode_storage,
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
def controls(WORKSPACE, mo, unified_policy):
    splits_control = mo.ui.text(
        value=str(WORKSPACE / "artifacts/mode/data"),
        label="Split directory or its parent root",
        full_width=True,
    )
    piguard_run_control = mo.ui.text(
        value="",
        label="PIGuard stage2 run dir (artifacts/piguard_custom/.../stage2)",
        full_width=True,
    )
    upstream_control = mo.ui.text(
        value=str(WORKSPACE / ".piguard/PIGuard"),
        label="Patched PIGuard upstream checkout",
        full_width=True,
    )
    adasteer_control = mo.ui.text(
        value=str(WORKSPACE / "AdaSteer"),
        label="Official AdaSteer checkout (official_root)",
        full_width=True,
    )
    verdict_mode_control = mo.ui.dropdown(
        options=["forced_choice", "generate"],
        value="forced_choice",
        label="AdaSteer verdict mode",
    )
    tune_verdict_cutoff_control = mo.ui.checkbox(
        value=True, label="Tune forced-choice cutoff on training rows"
    )
    model_id_control = mo.ui.text(
        value="Qwen/Qwen2.5-3B-Instruct", label="AdaSteer model", full_width=True
    )
    validation_control = mo.ui.text(
        value=str(WORKSPACE / "aegis2_validation.parquet"),
        label="Aegis validation Parquet (tuning)",
        full_width=True,
    )
    test_control = mo.ui.text(
        value=str(WORKSPACE / "aegis2_test.parquet"),
        label="Aegis test Parquet (bundle test metrics)",
        full_width=True,
    )
    overwrite_control = mo.ui.checkbox(value=False, label="Overwrite an existing AdaSteer bundle")
    ga_sample_control = mo.ui.number(
        start=32, value=512, step=32, label="GuardAgent round-0 sample size"
    )
    ga_batch_control = mo.ui.number(
        start=4, value=16, step=1, label="GuardAgent batch size"
    )
    ga_cloud_synthesis = mo.ui.checkbox(
        value=False, label="Final synthesis on cloud model (ai.hackclub.com)"
    )
    ga_synthesis_model = mo.ui.text(
        value=unified_policy.HACKCLUB_SYNTHESIS_MODEL, label="Final synthesis model"
    )
    drive_control = mo.ui.checkbox(value=False, label="Upload finished artifacts to Drive")
    mo.vstack(
        [
            mo.md("## Inputs"),
            splits_control,
            piguard_run_control,
            upstream_control,
            mo.md("## AdaSteer"),
            adasteer_control,
            model_id_control,
            mo.hstack([verdict_mode_control, overwrite_control]),
            tune_verdict_cutoff_control,
            validation_control,
            test_control,
            mo.md("## GuardAgent"),
            mo.hstack([ga_sample_control, ga_batch_control]),
            mo.hstack([ga_cloud_synthesis, ga_synthesis_model]),
            drive_control,
        ]
    )
    return (
        adasteer_control,
        drive_control,
        ga_batch_control,
        ga_cloud_synthesis,
        ga_sample_control,
        ga_synthesis_model,
        model_id_control,
        overwrite_control,
        piguard_run_control,
        splits_control,
        test_control,
        tune_verdict_cutoff_control,
        upstream_control,
        validation_control,
        verdict_mode_control,
    )


@app.cell
def splits(WORKSPACE, Path, mode_data, splits_control):
    import json as _json

    _root = Path(splits_control.value).expanduser().resolve()
    if (_root / "manifest.json").is_file():
        split_dir = _root
    else:
        _candidates = sorted(
            path for path in _root.glob("*/manifest.json")
        )
        if len(_candidates) != 1:
            raise ValueError(
                f"expected exactly one split directory under {_root}, "
                f"found {len(_candidates)}"
            )
        split_dir = _candidates[0].parent
    loaded = mode_data.load_splits(split_dir)
    manifest = _json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    return loaded, manifest, split_dir


@app.cell
def paths(WORKSPACE):
    mode_root = WORKSPACE / "artifacts/mode"
    s0_dir = mode_root / "systems/S0"
    s0_dir.mkdir(parents=True, exist_ok=True)
    return mode_root, s0_dir


@app.cell
def piguard_action(Path, mode_piguard, mo, piguard_run_control, s0_dir):
    _button = mo.ui.run_button(label="1 · Package PIGuard stage2 into a version dir")
    mo.vstack([mo.md("## PIGuard"), _button])
    if _button.value:
        try:
            piguard_version = mode_piguard.package_version(
                Path(piguard_run_control.value), s0_dir / "piguard"
            )
            piguard_view = mo.callout(f"Packaged `{piguard_version}`", kind="success")
        except Exception as exc:
            piguard_view = mo.callout(f"PIGuard packaging failed: {exc}", kind="danger")
    else:
        piguard_view = mo.callout("Press **1 · Package PIGuard** once the stage2 run dir exists.")
    piguard_view
    return


@app.cell
def adasteer_prepare(Path, adasteer_control, mo):
    _button = mo.ui.run_button(label="2 · Prepare official AdaSteer checkout")
    mo.vstack([mo.md("## AdaSteer checkout"), _button])
    if _button.value:
        import subprocess

        try:
            checkout = Path(adasteer_control.value).expanduser().resolve()
            if not (checkout / ".git").is_dir():
                subprocess.run(
                    [
                        "git",
                        "clone",
                        "--depth",
                        "1",
                        "https://github.com/MuyuenLP/AdaSteer.git",
                        str(checkout),
                    ],
                    check=True,
                )
            commit = subprocess.run(
                ["git", "-C", str(checkout), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            prep_view = mo.callout(
                f"AdaSteer checkout ready at `{checkout}` (commit `{commit}`).",
                kind="success",
            )
        except Exception as exc:
            prep_view = mo.callout(f"Checkout preparation failed: {exc}", kind="danger")
    else:
        prep_view = mo.callout("Press **2 · Prepare official AdaSteer checkout** to clone/verify.")
    prep_view
    return


@app.cell
def adasteer_build(
    Path,
    adasteer_control,
    mode_root,
    model_id_control,
    mo,
    overwrite_control,
    read_cases,
    split_dir,
    test_control,
    tune_verdict_cutoff_control,
    validation_control,
    verdict_mode_control,
):
    _button = mo.ui.run_button(label="3 · Build AdaSteer verdict bundle on the subset")
    mo.vstack([mo.md("## AdaSteer verdict bundle"), _button])
    adasteer_bundle_dir = None
    if _button.value:
        try:
            from scripts.experts.adasteer_bundle import (
                DEFAULT_MODEL_ID,
                build_bundle,
                verify_bundle,
            )

            train_path = split_dir / "train_subset.parquet"
            output_root = mode_root / "adasteer_builds"
            bundle = build_bundle(
                official_root=Path(adasteer_control.value).expanduser().resolve(),
                train_path=train_path,
                validation_path=Path(validation_control.value).expanduser().resolve(),
                test_path=Path(test_control.value).expanduser().resolve(),
                output_root=output_root,
                judge_refusal=lambda _p, _r: False,
                judge_compliance=lambda _p, _r: "2_full_refusal",
                model_id=model_id_control.value.strip() or DEFAULT_MODEL_ID,
                verdict_mode=verdict_mode_control.value,
                tune_verdict_cutoff=tune_verdict_cutoff_control.value,
                train_size=len(read_cases(train_path, expected_rows=None)),
                overwrite=overwrite_control.value,
                progress=lambda message: print(message, flush=True),
            )
            adasteer_bundle_dir = bundle
            build_view = mo.callout(f"Built verdict bundle `{bundle}`", kind="success")
        except Exception as exc:
            build_view = mo.callout(f"AdaSteer build failed: {exc}", kind="danger")
    else:
        existing = mode_root / "adasteer_builds"
        build_view = mo.callout(
            "Press **3 · Build AdaSteer verdict bundle** (GPU + model weights required)."
        )
    build_view
    return (adasteer_bundle_dir,)


@app.cell
def adasteer_status(mode_root, mo, model_id_control):
    from scripts.experts.adasteer_bundle import model_slug as _model_slug

    _root = mode_root / "adasteer_builds"
    candidates = sorted(_root.glob(f"*/{_model_slug(model_id_control.value.strip() or 'qwen/qwen2.5-3b-instruct')}/bundle.json"))
    if candidates:
        _view = mo.callout(f"Latest verdict bundle: `{candidates[-1].parent}`", kind="info")
    else:
        _view = mo.callout("No AdaSteer verdict bundle built yet.", kind="neutral")
    _view
    return (candidates,)


@app.cell
def guardagent_build_button(mo):
    ga_build_button = mo.ui.run_button(label="4 · Build GuardAgent round-0 policy")
    mo.vstack([mo.md("## GuardAgent round-0 policy"), ga_build_button])
    return (ga_build_button,)


@app.cell
def guardagent_build(
    WORKSPACE,
    ga_batch_control,
    ga_build_button,
    ga_cloud_synthesis,
    ga_sample_control,
    ga_synthesis_model,
    loaded,
    local_server,
    mode_guardagent,
    mo,
    normalize_endpoint,
    positive_timeout,
    s0_dir,
    server_settings,
    stratified_sample,
    timeout_control,
    unified_policy,
):
    if ga_build_button.value:
        try:
            _settings = server_settings.value
            local_server.require_ready(_settings)
            _api_base = normalize_endpoint(
                f"http://127.0.0.1:{int(_settings['port'])}/v1"
            )
            _synthesis = (
                unified_policy.hackclub_synthesis_options(WORKSPACE, ga_synthesis_model.value)
                if ga_cloud_synthesis.value else {}
            )
            rows, _counts, _available = stratified_sample(
                sorted(loaded["train_subset"], key=lambda row: row["case_id"]),
                int(ga_sample_control.value),
                42,
                key=lambda row: row["prompt_harm_label"],
            )
            source, stats = unified_policy.build_policy(
                rows,
                "Batch summaries + final synthesis",
                "Confidence (0–1)",
                int(ga_batch_control.value),
                _api_base,
                _settings["model"].strip(),
                positive_timeout(timeout_control.value),
                lambda message: print(message, flush=True),
                **_synthesis,
            )
            candidate = mode_guardagent.write_candidate(
                s0_dir / "guardagent",
                source,
                {
                    "strategy": "Batch summaries + final synthesis",
                    "output_mode": "Confidence (0–1)",
                    "train_rows": len(rows),
                    **stats,
                },
            )
            ga_view = mo.callout(
                f"Candidate policy written to `{candidate.parent}` ({stats['model_calls']} model calls). Review and approve below.",
                kind="success",
            )
        except Exception as exc:
            ga_view = mo.callout(f"GuardAgent build failed: {exc}", kind="danger")
    else:
        ga_view = mo.callout("Press **4 · Build GuardAgent round-0 policy** (needs the local server).")
    ga_view
    return


@app.cell
def guardagent_review(mode_guardagent, mo, s0_dir):
    state = mode_guardagent.status(s0_dir / "guardagent")
    approve_button = mo.ui.run_button(
        label="Approve GuardAgent round-0 policy",
        disabled=state["candidate_sha256"] is None or state["approved"],
    )
    children = [mo.md("## Policy review")]
    if state["source"] is not None:
        children.append(mo.ui.code_editor(state["source"], language="python", disabled=True))
    children.append(
        mo.md(
            "Approved."
            if state["approved"]
            else "**Not approved** — nothing will load this policy until you approve it."
        )
    )
    children.append(approve_button)
    mo.vstack(children)
    _view = None
    if approve_button.value:
        mode_guardagent.approve(s0_dir / "guardagent")
        _view = mo.callout("Policy approved.", kind="success")
    _view
    return (state,)


@app.cell
def assemble_system(
    Path,
    adasteer_bundle_dir,
    candidates,
    mode_verdicts,
    mo,
    s0_dir,
    state,
):
    assemble_button = mo.ui.run_button(label="5 · Write artifacts/mode/systems/S0/system.json")
    mo.vstack([mo.md("## System S0"), assemble_button])
    if assemble_button.value:
        try:
            bundle_dir = adasteer_bundle_dir or (
                candidates[-1].parent if candidates else None
            )
            spec = {
                "piguard": str((s0_dir / "piguard").resolve()),
                "adasteer": str(Path(bundle_dir).resolve()),
                "guardagent": str((s0_dir / "guardagent").resolve()),
            }
            mode_verdicts.write_system(s0_dir / "system.json", spec)
            assemble_view = mo.callout(
                f"S0 system.json written: `{s0_dir / 'system.json'}`", kind="success"
            )
        except Exception as exc:
            assemble_view = mo.callout(f"S0 assembly failed: {exc}", kind="danger")
    else:
        assemble_view = mo.callout(
            "Press **5 · Write system.json** after packaging, building, and approving."
        )
    assemble_view
    return


@app.cell
def upload(drive_control, fs, mo, s0_dir, mode_storage):
    _view = None
    if drive_control.value and (s0_dir / "system.json").exists():
        mode_storage.finish_step(s0_dir, {"system": "S0"}, fs, "MoDE/systems/S0")
        _view = mo.callout("S0 uploaded to Drive.", kind="success")
    _view
    return


if __name__ == "__main__":
    app.run()
