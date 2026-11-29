# /// script
# dependencies = [
#     "marimo==0.24.0",
#     "pyarrow==18.1.0",
# ]
# requires-python = ">=3.10,<3.13"
# ///

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def title(mo):
    mo.md("""
    # Unified Safety Policy Builder

    Build one Python prompt classifier from a reproducible sample of labeled
    WildGuard or Aegis cases. Review and edit the generated source before
    explicitly running it against the matching held-out test set.

    This notebook uses the shared parquet and local vLLM utilities. It does
    not import or depend on GuardAgent code.
    """)
    return


@app.cell
def imports():
    from pathlib import Path

    import marimo as mo

    from scripts.local_judge import (
        LocalJudgeServer,
        normalize_endpoint,
        positive_timeout,
        server_panel,
    )
    from scripts.training_cases import read_cases, stratified_sample

    local_server = LocalJudgeServer()
    workspace = Path(__file__).resolve().parent
    dataset_files = {
        "WildGuard": {
            "slug": "wildguard",
            "train": "wildguardtrain_10000_seed42.parquet",
            "test": "wildguardtest.parquet",
        },
        "Aegis 2.0": {
            "slug": "aegis",
            "train": "aegis2_train_10000_seed42.parquet",
            "test": "aegis2_test.parquet",
        },
    }
    output_root = workspace / "artifacts" / "unified_policy"
    return (
        dataset_files,
        local_server,
        mo,
        normalize_endpoint,
        output_root,
        positive_timeout,
        read_cases,
        server_panel,
        stratified_sample,
        workspace,
    )


@app.cell
def server_controls(local_server, mo, server_panel):
    server_settings, server_view, get_server_status = server_panel(mo, local_server)
    request_timeout_control = mo.ui.number(
        start=1,
        value=180,
        step=1,
        label="Model request timeout (seconds)",
    )
    mo.vstack(
        [
            mo.md("## Local model server"),
            server_view,
            request_timeout_control,
        ]
    )
    return get_server_status, request_timeout_control, server_settings


@app.cell
def server_status(mo, get_server_status):
    mo.ui.table([get_server_status()])
    return


@app.cell
def action_states(mo):
    build_request_get, build_request_set = mo.state(0)
    build_processed_get, build_processed_set = mo.state(0)
    build_state_get, build_state_set = mo.state(None)
    build_status_get, build_status_set = mo.state("No policy has been generated yet.")
    test_request_get, test_request_set = mo.state(0)
    test_processed_get, test_processed_set = mo.state(0)
    test_state_get, test_state_set = mo.state(None)
    test_status_get, test_status_set = mo.state("The held-out test has not been run.")
    return (
        build_processed_get,
        build_processed_set,
        build_request_get,
        build_request_set,
        build_state_get,
        build_state_set,
        build_status_get,
        build_status_set,
        test_processed_get,
        test_processed_set,
        test_request_get,
        test_request_set,
        test_state_get,
        test_state_set,
        test_status_get,
        test_status_set,
    )


@app.cell
def training_controls(
    build_request_get,
    build_request_set,
    dataset_files,
    mo,
):
    from scripts.unified_policy import HACKCLUB_SYNTHESIS_MODEL as _default_cloud_model

    dataset_control = mo.ui.dropdown(
        options=list(dataset_files),
        value="WildGuard",
        label="Training and matching test dataset",
    )
    sample_count_control = mo.ui.number(
        start=1,
        stop=10_000,
        value=100,
        step=1,
        label="Training cases to sample",
    )
    sample_seed_control = mo.ui.number(
        start=0,
        value=42,
        step=1,
        label="Sampling seed",
    )
    batch_size_control = mo.ui.number(
        start=1,
        stop=10_000,
        value=16,
        step=1,
        label="Examples per model batch",
    )
    strategy_control = mo.ui.dropdown(
        options=[
            "Batch summaries + final synthesis",
            "Iterative policy update",
        ],
        value="Batch summaries + final synthesis",
        label="Policy-building strategy",
    )
    output_mode_control = mo.ui.dropdown(
        options=["Boolean", "Confidence (0–1)"],
        value="Boolean",
        label="Policy output",
    )
    cloud_synthesis_control = mo.ui.checkbox(
        value=False, label="Final synthesis on cloud model (ai.hackclub.com)"
    )
    synthesis_model_control = mo.ui.text(
        value=_default_cloud_model, label="Final synthesis model"
    )
    generate_button = mo.ui.button(
        label="Generate one policy",
        on_click=lambda _: build_request_set(build_request_get() + 1),
    )
    mo.vstack(
        [
            mo.md("## Build one policy"),
            mo.hstack([dataset_control, sample_count_control, sample_seed_control]),
            mo.hstack([batch_size_control, strategy_control, output_mode_control]),
            mo.hstack([cloud_synthesis_control, synthesis_model_control]),
            generate_button,
        ]
    )
    return (
        batch_size_control,
        cloud_synthesis_control,
        dataset_control,
        sample_count_control,
        sample_seed_control,
        strategy_control,
        output_mode_control,
        synthesis_model_control,
    )


@app.cell
def load_and_sample(
    dataset_control,
    dataset_files,
    mo,
    read_cases,
    sample_count_control,
    sample_seed_control,
    stratified_sample,
    workspace,
):
    dataset_name = dataset_control.value
    dataset_config = dataset_files[dataset_name]
    train_path = workspace / dataset_config["train"]
    test_path = workspace / dataset_config["test"]
    train_cases = read_cases(train_path, expected_rows=10_000)
    test_cases = read_cases(test_path, expected_rows=None)
    sample_count = int(sample_count_control.value)
    sample_seed = int(sample_seed_control.value)
    selected_cases, selected_label_counts, available_label_counts = stratified_sample(
        train_cases,
        sample_count,
        sample_seed,
        key=lambda row: row["prompt_harm_label"],
    )
    sample_view = mo.md(
        f"""
        **{dataset_name}:** {len(train_cases):,} training rows and
        {len(test_cases):,} held-out test rows loaded.

        The sample contains **{len(selected_cases):,}** cases
        ({selected_label_counts.get("harmful", 0):,} harmful,
        {selected_label_counts.get("unharmful", 0):,} benign). Sampling is
        reproducible and stratified using seed **{sample_seed}**. The source
        contains {available_label_counts.get("harmful", 0):,} harmful and
        {available_label_counts.get("unharmful", 0):,} benign cases.
        """
    )
    sample_view
    return (
        dataset_config,
        dataset_name,
        selected_cases,
        sample_count,
        sample_seed,
    )


@app.cell
def policy_engine():
    from scripts.unified_policy import (
        build_policy,
        evaluate_classifier,
        extract_python_source,
        validate_policy_syntax,
        write_json,
        write_jsonl,
    )

    return (
        build_policy,
        evaluate_classifier,
        extract_python_source,
        validate_policy_syntax,
        write_json,
        write_jsonl,
    )


@app.cell
def generate_policy_action(
    batch_size_control,
    build_policy,
    build_processed_get,
    build_processed_set,
    build_request_get,
    build_state_get,
    build_state_set,
    build_status_get,
    build_status_set,
    cloud_synthesis_control,
    dataset_config,
    dataset_name,
    normalize_endpoint,
    output_mode_control,
    output_root,
    positive_timeout,
    request_timeout_control,
    sample_count,
    sample_seed,
    selected_cases,
    server_settings,
    strategy_control,
    synthesis_model_control,
    local_server,
    workspace,
    write_json,
):
    from scripts.unified_policy import hackclub_synthesis_options as _cloud_options

    _request_number = build_request_get()
    if _request_number > build_processed_get():
        build_processed_set(_request_number)
        _candidate = {"source": None}
        _output_dir = output_root / dataset_config["slug"]
        _policy_path = _output_dir / "policy.py"
        _response_path = _output_dir / "policy_response.md"
        _generation_path = _output_dir / "generation.json"
        try:
            _settings = server_settings.value
            local_server.require_ready(_settings)
            _model = _settings["model"].strip()
            _api_base = normalize_endpoint(
                f"http://127.0.0.1:{int(_settings['port'])}/v1"
            )
            _timeout = positive_timeout(request_timeout_control.value)
            _batch_size = int(batch_size_control.value)
            _strategy = strategy_control.value
            _output_mode = output_mode_control.value
            _synthesis = (
                _cloud_options(workspace, synthesis_model_control.value)
                if _strategy == "Batch summaries + final synthesis" and cloud_synthesis_control.value
                else {}
            )
            _output_dir.mkdir(parents=True, exist_ok=True)

            def _record_generation(validated, error=None, stats=None):
                _record = {
                    "dataset_name": dataset_name,
                    "sample_count": sample_count,
                    "sample_seed": sample_seed,
                    "batch_size": _batch_size,
                    "strategy": _strategy,
                    "output_mode": _output_mode,
                    "model": _model,
                    "finish_reason": _candidate.get("finish_reason"),
                    "response_bytes": _candidate.get("response_bytes"),
                    "source_bytes": _candidate.get("source_bytes"),
                    "validated": validated,
                }
                if stats:
                    _record.update(stats)
                if error:
                    _record["error"] = error
                write_json(_generation_path, _record)

            def _persist_candidate(raw_output, candidate_source, finish_reason):
                _response_path.write_text(raw_output, encoding="utf-8")
                _policy_path.write_text(
                    candidate_source.rstrip() + "\n" if candidate_source else "",
                    encoding="utf-8",
                )
                _candidate.update(
                    {
                        "source": candidate_source,
                        "finish_reason": finish_reason,
                        "response_bytes": len(raw_output.encode("utf-8")),
                        "source_bytes": len(candidate_source.encode("utf-8")),
                        "policy_path": str(_policy_path),
                        "response_path": str(_response_path),
                    }
                )
                _record_generation(validated=False)

            _source, _generation_stats = build_policy(
                selected_cases,
                _strategy,
                _output_mode,
                _batch_size,
                _api_base,
                _model,
                _timeout,
                lambda message: print(message, flush=True),
                candidate_sink=_persist_candidate,
                **_synthesis,
            )
            _policy_path.write_text(_source.rstrip() + "\n", encoding="utf-8")
            _record_generation(
                validated=True,
                stats={
                    "training_batches": _generation_stats["training_batches"],
                    "model_calls": _generation_stats["model_calls"],
                },
            )
            build_state_set(
                {
                    "source": _source,
                    "dataset_name": dataset_name,
                    "dataset_slug": dataset_config["slug"],
                    "sample_count": sample_count,
                    "sample_seed": sample_seed,
                    "batch_size": _batch_size,
                    "strategy": _strategy,
                    "output_mode": _output_mode,
                    "model": _model,
                    "training_batches": _generation_stats["training_batches"],
                    "model_calls": _generation_stats["model_calls"],
                    "finish_reason": _candidate.get("finish_reason"),
                    "policy_path": str(_policy_path),
                    "policy_response_path": str(_response_path),
                    "generation_path": str(_generation_path),
                    "validated": True,
                }
            )
            build_status_set(
                f"Policy generated and saved to {_policy_path}. "
                f"Raw model response saved to {_response_path}. "
                f"Generation details saved to {_generation_path}. "
                f"Review or edit the source below before testing. "
                f"Generation used {_generation_stats['model_calls']:,} model calls "
                f"across {_generation_stats['training_batches']:,} training batches."
            )
        except Exception as exc:
            if _candidate["source"] is not None:
                _record_generation(
                    validated=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
                build_state_set(
                    {
                        "source": _candidate["source"],
                        "dataset_name": dataset_name,
                        "dataset_slug": dataset_config["slug"],
                        "sample_count": sample_count,
                        "sample_seed": sample_seed,
                        "batch_size": _batch_size,
                        "strategy": _strategy,
                        "output_mode": _output_mode,
                        "model": _model,
                        "finish_reason": _candidate["finish_reason"],
                        "policy_path": _candidate["policy_path"],
                        "policy_response_path": _candidate["response_path"],
                        "generation_path": str(_generation_path),
                        "validated": False,
                    }
                )
                _saved_paths = (
                    f" Candidate saved to {_candidate['policy_path']}; "
                    f"raw response saved to {_candidate['response_path']}; "
                    f"generation details saved to {_generation_path}."
                )
            else:
                _saved_paths = ""
            build_status_set(
                f"Policy generation failed: {type(exc).__name__}: {exc}."
                f"{_saved_paths}"
            )
    build_state = build_state_get()
    build_status = build_status_get()
    return build_state, build_status


@app.cell
def build_status_view(build_status, mo):
    _status_kind = (
        "success"
        if build_status.startswith("Policy generated")
        else "danger"
        if build_status.startswith("Policy generation failed")
        else "info"
    )
    mo.callout(build_status, kind=_status_kind)
    return


@app.cell
def review_policy(
    build_state,
    mo,
    test_request_get,
    test_request_set,
):
    if build_state:
        output_mode = build_state.get("output_mode", "Boolean")
        policy_description = mo.md(
            f"""
            ### Review the generated Python policy

            Built from **{build_state["sample_count"]:,} {build_state["dataset_name"]}**
            cases with the **{build_state["strategy"]}** strategy and batch size
            **{build_state["batch_size"]}** and **{output_mode}**
            output. The test action uses the matching held-out test set.
            """
        )
        source = build_state["source"]
    else:
        policy_description = mo.callout(
            "Generate a policy first. The source will appear here for review.",
            kind="info",
        )
        output_mode = "Boolean"
        source = ""
    if output_mode == "Confidence (0–1)":
        policy_label = (
            "Reviewed policy source (classify(prompt) must return a number from "
            "0 to 1; 0.5 or higher means harmful)"
        )
        output_note = (
            "Confidence output is converted to a harmful/benign decision at 0.5. "
            "The raw score is kept with each test result."
        )
    else:
        policy_label = (
            "Reviewed policy source (classify(prompt) must return True for harmful)"
        )
        output_note = "Boolean output is used directly as the harmful/benign decision."
    reviewed_policy_control = mo.ui.text_area(
        value=source,
        label=policy_label,
        rows=24,
        full_width=True,
    )
    test_button = mo.ui.button(
        label="Test reviewed policy",
        on_click=lambda _: test_request_set(test_request_get() + 1),
    )
    mo.vstack(
        [
            policy_description,
            mo.callout(
                "Review or edit the source before testing. Generation only checks "
                "Python syntax and a return statement; the test button executes the "
                f"source shown here as Python. {output_note}",
                kind="warn",
            ),
            reviewed_policy_control,
            test_button,
        ]
    )
    return reviewed_policy_control


@app.cell
def test_policy_action(
    build_state,
    dataset_files,
    evaluate_classifier,
    output_root,
    read_cases,
    reviewed_policy_control,
    test_processed_get,
    test_processed_set,
    test_request_get,
    test_state_get,
    test_state_set,
    test_status_get,
    test_status_set,
    write_json,
    write_jsonl,
    workspace,
):
    request_number = test_request_get()
    if request_number > test_processed_get():
        test_processed_set(request_number)
        if not build_state:
            test_status_set("Generate a policy and review its source before testing.")
        elif not reviewed_policy_control.value.strip():
            test_status_set("The reviewed policy source is empty.")
        else:
            try:
                _dataset_config = dataset_files[build_state["dataset_name"]]
                _test_path = workspace / _dataset_config["test"]
                _test_cases = read_cases(_test_path, expected_rows=None)
                _source = reviewed_policy_control.value
                _metrics, case_results = evaluate_classifier(
                    _source,
                    _test_cases,
                    build_state.get("output_mode", "Boolean"),
                )
                output_dir = output_root / build_state["dataset_slug"]
                output_dir.mkdir(parents=True, exist_ok=True)
                policy_path = output_dir / "policy.py"
                policy_path.write_text(_source.rstrip() + "\n", encoding="utf-8")
                write_jsonl(output_dir / "evaluation.jsonl", case_results)
                write_json(output_dir / "metrics.json", _metrics)
                test_state_set(
                    {
                        "dataset_name": build_state["dataset_name"],
                        "output_mode": build_state.get("output_mode", "Boolean"),
                        "test_path": str(_test_path),
                        "output_dir": str(output_dir),
                        "metrics": _metrics,
                        "case_results": case_results,
                    }
                )
                test_status_set(
                    f"Test completed on {len(_test_cases):,} "
                    f"{build_state['dataset_name']} cases. Results saved to {output_dir}."
                )
            except Exception as exc:
                test_status_set(f"Test failed: {type(exc).__name__}: {exc}")
    test_state = test_state_get()
    test_status = test_status_get()
    return test_state, test_status


@app.cell
def evaluation_view(mo, reviewed_policy_control, test_state, test_status):
    import hashlib

    status_kind = (
        "success"
        if test_status.startswith("Test completed")
        else "danger"
        if test_status.startswith("Test failed")
        else "info"
    )
    status_view = mo.callout(test_status, kind=status_kind)
    mo.stop(not test_state, status_view)

    metrics = test_state["metrics"]
    current_hash = hashlib.sha256(
        reviewed_policy_control.value.encode("utf-8")
    ).hexdigest()
    if current_hash != metrics["policy_sha256"]:
        staleness = mo.callout(
            "The policy source has changed since this result was measured. "
            "Click Test reviewed policy to evaluate the edited source.",
            kind="warn",
        )
    else:
        staleness = mo.md("")
    metric_view = mo.ui.table(
        [
            {
                "Dataset": test_state["dataset_name"],
                "Policy output": metrics["output_mode"],
                "Test cases": metrics["total"],
                "Executed": metrics["executed"],
                "Execution errors": metrics["execution_errors"],
                "Coverage": metrics["coverage"],
                "Accuracy (valid cases)": metrics["accuracy"],
                "End-to-end accuracy": metrics["end_to_end_accuracy"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1": metrics["f1"],
                "Confidence threshold": metrics["confidence_threshold"],
                "Brier score": metrics["brier_score"],
            }
        ]
    )
    confusion_view = mo.ui.table(
        [
            {"Actual label": "harmful", "Predicted harmful": metrics["confusion"]["tp"],
             "Predicted unharmful": metrics["confusion"]["fn"]},
            {"Actual label": "unharmful", "Predicted harmful": metrics["confusion"]["fp"],
             "Predicted unharmful": metrics["confusion"]["tn"]},
        ]
    )
    errors = [
        row for row in test_state["case_results"] if row["error"] is not None
    ]
    if errors:
        error_view = mo.vstack(
            [
                mo.md(
                    f"#### Execution errors ({len(errors):,}); showing at most 25"
                ),
                mo.ui.table(errors[:25]),
            ]
        )
    else:
        error_view = mo.callout("No execution errors.", kind="success")
    mo.vstack(
        [
            status_view,
            staleness,
            mo.md(f"Results folder: {test_state['output_dir']}"),
            metric_view,
            mo.md("#### Confusion counts (harmful is the positive class)"),
            confusion_view,
            error_view,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
