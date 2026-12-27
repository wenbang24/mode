"""Headless Aider entry point with a fixed edit scope and a trusted test command."""

import json
import os
import runpy
import sys
from pathlib import Path

AIDER_OUTPUT_LIMIT = 3


def check(smoke_path, replay_path, score_limits=None):
    policy = Path("policy.py")
    try:
        if policy.is_symlink():
            raise ValueError
        prompts, original, cutoff, cap = json.loads(Path(replay_path).read_text())
        score = runpy.run_path(smoke_path)["score_policy"]
        scores = score(policy.read_text(), prompts, **(score_limits or {}))
    except (OSError, ValueError) as exc:
        failure = str(exc).removeprefix("Policy smoke execution failed: builtins.ValueError: ")
        if failure.startswith(("Smoke execution does not support ", "Smoke execution does not permit ")):
            print(failure)
        print("Policy failed smoke or returned invalid scores.")
        return 1
    if cap is not None and sum(a != (value >= cutoff) for a, value in zip(original, scores, strict=True)) > cap:
        print("Policy exceeded the replay verdict flip cap.")
        return 1
    print("Policy checks passed.")
    return 0


def edit(args):
    from aider.coders.base_coder import Coder
    from aider.coders.editblock_coder import EditBlockCoder
    from aider.io import InputOutput
    from aider.main import main
    from aider.models import Model, ModelInfoManager

    dry_run = EditBlockCoder.apply_edits_dry_run

    def scoped_edits(coder, edits):
        if any(path != "policy.py" for path, *_ in edits):
            raise ValueError("Only policy.py may be edited.")
        return dry_run(coder, edits)

    EditBlockCoder.apply_edits_dry_run = scoped_edits
    Coder.check_for_file_mentions = lambda *_: None
    InputOutput.offer_url = lambda *_args, **_kwargs: None
    ModelInfoManager._update_cache = lambda *_: None
    Coder.max_reflections = 1
    send = Model.send_completion
    finish_reason = None
    usage_path = os.environ.get("MODE_AIDER_USAGE_JOURNAL")
    if usage_path:
        append_usage = runpy.run_path(str(Path(__file__).with_name("storage.py")))["append_jsonl"]

    def count_usage(model, *args, **kwargs):
        nonlocal finish_reason
        if usage_path:
            append_usage(Path(usage_path), {"event": "request"})
        try:
            result = send(model, *args, **kwargs)
        except Exception as exc:
            if usage_path:
                append_usage(Path(usage_path), {
                    "event": "error", "type": type(exc).__name__,
                    "status": getattr(exc, "status_code", None),
                })
                raise SystemExit(1) from None
            raise
        response = result[1]
        usage = getattr(response, "usage", None)
        if usage_path:
            cost = getattr(usage, "cost", None)
            append_usage(Path(usage_path), {
                "event": "response", "id": getattr(response, "id", None),
                "cost_usd": str(cost) if cost is not None else None,
                "input_tokens": getattr(usage, "prompt_tokens", None),
                "output_tokens": getattr(usage, "completion_tokens", None),
            })
        choices = response.choices
        finish_reason = choices[0].finish_reason if choices else None
        print("GuardAgent model response", flush=True)
        if usage is not None:
            print(f"GuardAgent model usage: {usage.prompt_tokens} input, {usage.completion_tokens} output")
        return result

    Model.send_completion = count_usage
    status = main(args)
    return AIDER_OUTPUT_LIMIT if finish_reason == "length" else status


if __name__ == "__main__":
    sys.exit(edit(sys.argv[1:]))
