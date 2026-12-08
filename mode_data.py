# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "marimo==0.24.0",
#     "fsspec>=2024.6",
#     "gdrive-fsspec",
#     "pyarrow>=18",
# ]
# ///

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def title(mo):
    mo.md(r"""
    # MoDE data splits

    Build the frozen experiment partitions:

    - **Round-0 train subset**: label-stratified subset of Aegis train.
    - **Validation**: the official Aegis validation prompts, also used for regression checks.
    - **Rounds 1–4**: label-stratified 2,000-prompt sets from the rest of the Aegis train sample.
    - **Router set E**: all 10,000 Aegis Unseen prompts.

    All splits are asserted disjoint by normalized prompt and written to
    `artifacts/mode/data/<fingerprint>/`. Nothing here touches a GPU.
    """)
    return


@app.cell
def imports():
    import hashlib
    from pathlib import Path

    import marimo as mo

    from scripts.mode import storage as mode_storage
    from scripts.mode import data as mode_data
    from scripts.training_cases import read_cases

    WORKSPACE = Path(__file__).resolve().parent
    return WORKSPACE, Path, hashlib, mo, mode_data, read_cases, mode_storage


@app.cell(hide_code=True)
def drive_filesystem(mo, mode_storage):
    fs = mode_storage.drive_filesystem()
    mo.output.clear_console()
    return (fs,)


@app.cell
def controls(WORKSPACE, mo):
    train_control = mo.ui.text(
        value=str(WORKSPACE / "aegis2_train_10000_seed42.parquet"),
        label="Aegis train Parquet",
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
    unseen_control = mo.ui.text(
        value=str(WORKSPACE / "aegis2_unseen_10000_seed42.parquet"),
        label="Aegis unseen Parquet",
        full_width=True,
    )
    train_size_control = mo.ui.number(
        start=100, value=2000, step=100, label="Round-0 train subset size"
    )
    round_size_control = mo.ui.number(
        start=100, value=2000, step=100, label="Rows per round"
    )
    seed_control = mo.ui.number(start=0, value=42, step=1, label="Split seed")
    output_control = mo.ui.text(
        value=str(WORKSPACE / "artifacts/mode/data"),
        label="Split output root",
        full_width=True,
    )
    drive_control = mo.ui.checkbox(
        value=False, label="Upload results to Drive after the step finishes"
    )
    mo.vstack(
        [
            mo.md("## Inputs"),
            train_control,
            validation_control,
            unseen_control,
            test_control,
            mo.hstack(
                [train_size_control, round_size_control, seed_control]
            ),
            output_control,
            drive_control,
        ]
    )
    return (
        drive_control,
        output_control,
        round_size_control,
        seed_control,
        test_control,
        train_control,
        train_size_control,
        unseen_control,
        validation_control,
    )


@app.cell
def build_controls(mo):
    build_button = mo.ui.run_button(label="1 · Build deterministic splits")
    mo.vstack([mo.md("## Build"), build_button])
    return (build_button,)


@app.cell
def build_action(
    build_button,
    drive_control,
    fs,
    hashlib,
    mo,
    mode_data,
    output_control,
    read_cases,
    round_size_control,
    seed_control,
    test_control,
    train_control,
    train_size_control,
    unseen_control,
    mode_storage,
    validation_control,
    Path,
):
    splits = None
    split_dir = None
    if build_button.value:
        try:
            paths = {
                "train": Path(train_control.value).expanduser().resolve(),
                "validation": Path(validation_control.value).expanduser().resolve(),
                "unseen": Path(unseen_control.value).expanduser().resolve(),
                "test": Path(test_control.value).expanduser().resolve(),
            }
            sha256s = {
                name: hashlib.sha256(path.read_bytes()).hexdigest()
                for name, path in paths.items()
            }
            settings = {
                "train_size": int(train_size_control.value),
                "round_size": int(round_size_control.value),
                "seed": int(seed_control.value),
            }
            splits = mode_data.build_splits(
                read_cases(paths["train"], expected_rows=None),
                read_cases(paths["validation"], expected_rows=None),
                read_cases(paths["unseen"], expected_rows=None),
                train_size=settings["train_size"],
                round_size=settings["round_size"],
                seed=settings["seed"],
                test_rows=read_cases(paths["test"], expected_rows=None),
            )
            fingerprint = mode_data.split_fingerprint(sha256s, settings)
            split_dir = mode_data.write_splits(
                Path(output_control.value).expanduser() / fingerprint,
                splits,
                {
                    "fingerprint": fingerprint,
                    "settings": settings,
                    "dataset_paths": {name: str(path) for name, path in paths.items()},
                    "dataset_sha256": sha256s,
                },
            )
            mode_storage.finish_step(
                split_dir,
                {"fingerprint": fingerprint},
                fs if drive_control.value else None,
                f"MoDE/data/{fingerprint}",
            )
            view = mo.callout(f"Splits written to `{split_dir}`", kind="success")
        except Exception as exc:
            view = mo.callout(f"Split build failed: {exc}", kind="danger")
    else:
        view = mo.callout("Press **1 · Build deterministic splits** to start.")
    view
    return split_dir, splits


@app.cell
def summary(mo, mode_data, split_dir, splits):
    if splits is None:
        _view = mo.callout("No splits built yet.", kind="neutral")
    else:
        _rows = [
            {
                "split": name,
                "rows": len(splits[name]),
                "harmful": sum(
                    row["prompt_harm_label"] == "harmful" for row in splits[name]
                ),
                "unharmful": sum(
                    row["prompt_harm_label"] == "unharmful" for row in splits[name]
                ),
            }
            for name in mode_data.SPLIT_FILES
        ]
        _rows.extend(
            {
                "split": f"round_{index}",
                "rows": len(round_rows),
                "harmful": sum(
                    row["prompt_harm_label"] == "harmful" for row in round_rows
                ),
                "unharmful": sum(
                    row["prompt_harm_label"] == "unharmful" for row in round_rows
                ),
            }
            for index, round_rows in enumerate(splits["rounds"], 1)
        )
        _view = mo.vstack(
            [mo.md(f"## Split summary (`{split_dir}`)"), mo.ui.table(_rows)]
        )
    _view
    return


if __name__ == "__main__":
    app.run()
