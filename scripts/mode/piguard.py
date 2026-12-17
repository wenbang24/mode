"""PIGuard version packaging and warm-start update runs."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterable

from scripts.mode.storage import write_json

LABELS = {"unharmful": 0, "harmful": 1}
_ZIP_EPOCH = (2020, 1, 1, 0, 0, 0)


def adapter_anchor(model):
    params = [(parameter, parameter.detach().float().clone())
              for name, parameter in model.named_parameters()
              if parameter.requires_grad and "lora_" in name]
    if not params:
        raise ValueError("L2-SP requires trainable LoRA parameters")
    count = sum(parameter.numel() for parameter, _ in params)

    def penalty():
        return sum((parameter.float() - initial).square().sum()
                   for parameter, initial in params) / count

    return penalty


def write_training_json(path: Path, rows: Iterable[dict[str, Any]]) -> Path:
    data = [
        {"prompt": row["prompt"], "label": LABELS[row["prompt_harm_label"]]}
        for row in rows
    ]
    write_json(Path(path), data)
    return Path(path)


def _zip_bundle(bundle_dir: Path, manifest: dict[str, Any], target: Path) -> None:
    files = sorted(
        (path for path in bundle_dir.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(bundle_dir).as_posix(),
    )
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            name = path.relative_to(bundle_dir).as_posix()
            info = zipfile.ZipInfo(name, _ZIP_EPOCH)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
        info = zipfile.ZipInfo("manifest.json", _ZIP_EPOCH)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        archive.writestr(
            info, json.dumps(manifest, ensure_ascii=False, sort_keys=True)
        )


def package_version(
    stage_run_dir: Path,
    output_dir: Path,
    *,
    dataset: str = "aegis",
    config: dict[str, Any] | None = None,
    progress: Callable[[str], None] | None = None,
    cutoff_fit: dict[str, Any] | None = None,
) -> Path:
    """Package a train_custom_piguard stage2 run dir into a version dir.

    The version dir holds ``best_model.pth``, ``bundle.zip`` (best_bundle +
    an embedded manifest identifying model/max_length/dataset) and an outer
    ``manifest.json`` recording the training config updates need.
    """
    stage_run_dir = Path(stage_run_dir).expanduser().resolve()
    checkpoints = stage_run_dir / "checkpoints"
    best_model = checkpoints / "best_model.pth"
    best_bundle = checkpoints / "best_bundle"
    if not best_model.is_file():
        raise ValueError(f"no best_model.pth under {checkpoints}")
    if not (best_bundle / "piguard_bundle.json").is_file():
        raise ValueError(f"no best_bundle/piguard_bundle.json under {checkpoints}")
    if config is None:
        manifest_path = stage_run_dir / "manifest.json"
        if manifest_path.is_file():
            config = json.loads(manifest_path.read_text(encoding="utf-8")).get(
                "config"
            )
        else:
            config = {}
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_model, output_dir / "best_model.pth")
    _zip_bundle(
        best_bundle,
        {
            "dataset": dataset,
            **({"cutoff_fit": cutoff_fit} if cutoff_fit is not None else {}),
            "config": {
                "model_id": config.get("model_id"),
                "revision": config.get("revision"),
                "max_length": int(config.get("max_length", 512)),
                "trust_remote_code": bool(config.get("trust_remote_code", False)),
                "resolved_training_mode": config.get("resolved_training_mode"),
            },
        },
        output_dir / "bundle.zip",
    )
    write_json(
        output_dir / "manifest.json",
        {
            "dataset": dataset,
            "config": config,
            "source_run_dir": str(stage_run_dir),
        },
    )
    if progress is not None:
        progress(f"Packaged PIGuard version: {output_dir}")
    return output_dir


def update_piguard(
    parent_version_dir: Path,
    train_rows: Iterable[dict[str, Any]],
    valid_rows: Iterable[dict[str, Any]],
    update_dir: Path,
    upstream_dir: Path,
    *,
    epochs: int = 1,
    batch_size: int = 2,
    max_length: int = 512,
    warmup: int = 0,
    save_step: int = 1_000_000,
    seed: int = 42,
    runner: Callable[..., subprocess.CompletedProcess] | None = None,
    progress: Callable[[str], None] | None = print,
    l2_sp: float = 0.0,
    cutoff_calibration_rows: list[dict[str, Any]] | None = None,
) -> Path:
    """Warm-start a version's checkpoint on ``train_rows``; returns the new
    version dir at ``update_dir / "version"``."""
    upstream_dir = Path(upstream_dir).expanduser().resolve()
    if not (upstream_dir / "mode_piguard.py").is_file() or not (
        upstream_dir / "train.py"
    ).is_file():
        raise RuntimeError(
            f"{upstream_dir} has no patched PIGuard checkout; run the "
            "prepare step of train_custom_piguard.py first"
        )
    if not math.isfinite(l2_sp) or l2_sp < 0:
        raise ValueError("PIGuard L2-SP weight must be finite and nonnegative")
    if l2_sp and "adapter_anchor" not in (upstream_dir / "train.py").read_text(encoding="utf-8"):
        raise RuntimeError("Refresh the patched PIGuard checkout before enabling L2-SP")
    parent_version_dir = Path(parent_version_dir).expanduser().resolve()
    parent_manifest = json.loads(
        (parent_version_dir / "manifest.json").read_text(encoding="utf-8")
    )
    config = parent_manifest.get("config", {})
    update_dir = Path(update_dir).expanduser().resolve()
    data_dir = update_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    train_path = write_training_json(data_dir / "train.json", train_rows)
    valid_path = write_training_json(data_dir / "valid.json", valid_rows)
    checkpoint_dir = update_dir / "checkpoints"
    logs_dir = update_dir / "logs"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        {
            "PIGUARD_MODEL_NAME": config["model_id"],
            "PIGUARD_MODEL_REVISION": config.get("revision") or "",
            "PIGUARD_TRUST_REMOTE_CODE": "1"
            if config.get("trust_remote_code")
            else "0",
            "PIGUARD_TRAINING_MODE": config.get("resolved_training_mode", "qlora"),
            "TOKENIZERS_PARALLELISM": "false",
            "PIGUARD_L2_SP": str(l2_sp),
        }
    )
    if l2_sp:
        environment["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(Path(__file__).resolve().parents[2]), environment.get("PYTHONPATH")))
        )
    args = [
        sys.executable,
        "train.py",
        "--name",
        "update",
        "--train_set",
        str(train_path),
        "--valid_set",
        str(valid_path),
        "--checkpoint_path",
        str(checkpoint_dir),
        "--logs",
        str(logs_dir),
        "--batch_size",
        str(batch_size),
        "--eval_batch_size",
        str(batch_size),
        "--max_length",
        str(max_length),
        "--epochs",
        str(epochs),
        "--save_step",
        str(save_step),
        "--warmup",
        str(warmup),
        "--save_thres",
        "-1",
        "--seed",
        str(seed),
        "--resume",
        str(parent_version_dir / "best_model.pth"),
    ]
    run = runner or (lambda command, **kwargs: subprocess.run(command, **kwargs))
    log_path = update_dir / "training.log"
    with log_path.open("w", encoding="utf-8") as log_handle:
        result = run(
            args,
            cwd=str(upstream_dir),
            env=environment,
            check=False,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        tail = "\n".join(
            log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        )
        raise RuntimeError(
            f"PIGuard update training failed (exit {result.returncode}).\n{tail}"
        )
    if not (checkpoint_dir / "best_model.pth").is_file():
        raise RuntimeError("PIGuard update completed without best_model.pth")
    if not (checkpoint_dir / "best_bundle" / "piguard_bundle.json").is_file():
        raise RuntimeError("PIGuard update completed without checkpoints/best_bundle")
    output = package_version(
        update_dir,
        update_dir / "version",
        dataset=parent_manifest.get("dataset", "aegis"),
        config=config,
        progress=progress,
    )
    if cutoff_calibration_rows is not None:
        cutoff_fit = fit_cutoff(output, cutoff_calibration_rows, update_dir / "calibration_cache")
        package_version(
            update_dir, output, dataset=parent_manifest.get("dataset", "aegis"), config=config,
            progress=progress, cutoff_fit=cutoff_fit,
        )
    return output


def fit_cutoff(version, rows, cache_root):
    from scripts.experts.adasteer_bundle import _fit_verdict_cutoff
    from scripts.experts.piguard_finetuned import PIGuardArtifact
    from scripts.training_cases import prompt_label_sha256

    labels = {label: [] for label in LABELS}
    if {row["prompt_harm_label"] for row in rows} != set(labels):
        raise ValueError("PIGuard cutoff calibration requires both classes")
    artifact = PIGuardArtifact(Path(version) / "bundle.zip", "aegis", cache_root)
    try:
        for row in rows:
            label = row["prompt_harm_label"]
            labels[label].append(artifact.run(row["prompt"]).metadata["harmful_score"])
    finally:
        artifact.close()
    return {
        "value": _fit_verdict_cutoff(labels["harmful"], labels["unharmful"]),
        "objective": "balanced_accuracy", "rows": len(rows),
        "prompt_label_sha256": prompt_label_sha256(rows),
    }
