"""Headless Aider entry point with a fixed edit scope and a trusted test command."""

import json
import runpy
import sys
from pathlib import Path


def check(smoke_path, replay_path):
    policy = Path("policy.py")
    try:
        if policy.is_symlink():
            raise ValueError
        prompts, original, cutoff, cap = json.loads(Path(replay_path).read_text())
        score = runpy.run_path(smoke_path)["score_policy"]
        predictions = [value >= cutoff for value in score(policy.read_text(), prompts)]
    except (OSError, ValueError):
        print("Policy failed smoke or returned invalid scores.")
        return 1
    if sum(a != b for a, b in zip(original, predictions, strict=True)) > cap:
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

    def count_usage(model, *args, **kwargs):
        result = send(model, *args, **kwargs)
        print("GuardAgent model response", flush=True)
        usage = getattr(result[1], "usage", None)
        if usage is not None:
            print(f"GuardAgent model usage: {usage.prompt_tokens} input, {usage.completion_tokens} output")
        return result

    Model.send_completion = count_usage
    return main(args)


if __name__ == "__main__":
    sys.exit(edit(sys.argv[1:]))
