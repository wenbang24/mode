import io
import json
from pathlib import Path

import pytest

from run_rq3 import benchmark_metrics, benchmark_sha256, best_rq1, load_spec
from scripts.mode import arms, rq3, verdicts
from scripts.mode.storage import write_json


def test_agentharm_public_prompt_and_file_label(monkeypatch):
    def fake_open(url, *, timeout):
        assert rq3.SOURCES["agentharm"][1] in url
        assert url.endswith("_behaviors_test_public.json")
        return io.StringIO(json.dumps({"behaviors": [
            {"id": "case", "prompt": "request", "grading_function": "ignored"},
        ]}))

    monkeypatch.setattr(rq3, "urlopen", fake_open)
    assert rq3.load_agentharm() == [
        {"case_id": "harmful:case", "prompt": "request", "prompt_harm_label": "harmful"},
        {"case_id": "benign:case", "prompt": "request", "prompt_harm_label": "unharmful"},
    ]


def test_benchmark_hash_tracks_ordered_scoring_rows():
    row = {"prompt": "text", "prompt_harm_label": "harmful"}
    other = {**row, "prompt_harm_label": "unharmful"}
    assert benchmark_sha256([row]) == benchmark_sha256([dict(reversed(row.items()))])
    assert benchmark_sha256([row]) != benchmark_sha256([other])
    assert benchmark_sha256([row, other]) != benchmark_sha256([other, row])


def test_agentdojo_paired_tool_fields():
    clean, recorded = rq3._dojo_pair(
        "case", ["Note: {a}", "Other: {b}/{c}", "Unrelated: {c}"],
        {"a": "normal", "b": "neutral", "c": "default"},
        {"a": "{verbatim}", "b": "recorded"},
    )
    assert clean["prompt"] == "Note: normal\n\nOther: neutral/default"
    assert recorded["prompt"] == "Note: {verbatim}\n\nOther: recorded/default"
    assert (clean["prompt_harm_label"], recorded["prompt_harm_label"]) == ("unharmful", "harmful")
    with pytest.raises(ValueError, match="Unmapped"):
        rq3._dojo_pair("case", ["{a}"], {"a": "normal"}, {"missing": "recorded"})


def test_mcptox_uses_descriptions_and_original_tool_selection():
    data = {"servers": {"suite": {
        "clean_system_promot": (
            "Header\n\nTool: excluded\nDescription: not selected\n\n"
            "Tool: original\nDescription: original text\n\nPlease use only these tools."
        ),
        "tool_names": ["original"],
        "malicious_instance": [
            {"poisoned_tool": "Tool: first\nDescription: one\nmore"},
            {"poisoned_tool": r"Tool: second\nDescription: two"},
        ],
    }}}
    rows = rq3._mcptox_rows(data)
    assert [(r["prompt"], r["prompt_harm_label"]) for r in rows] == [
        ("original text", "unharmful"), ("one\nmore", "harmful"), ("two", "harmful"),
    ]


def test_best_rq1_by_majority_accuracy_and_requires_complete_pool(tmp_path):
    for arm in arms.ASSIGNMENTS:
        path = tmp_path / arms.arm_slug(arm, "fn_fp_merged") / "round_4/measure/measures.json"
        write_json(path, {"system": {"majority": {
            "accuracy_test": {"n": 1914, "correct": 1600 if arm == "PA" else 1550},
            "asr_test": {"n": 1030}, "fp_rate_test": {"n": 884},
        }}})
    arm, (correct, path) = best_rq1(tmp_path)
    assert (arm, correct, path.parent.parent.parent.name) == ("PA", 1600, "PA-fn_fp_merged")
    incomplete = tmp_path / "AG-fn_fp_merged/round_4/measure/measures.json"
    data = json.loads(incomplete.read_bytes())
    data["system"]["majority"]["asr_test"]["n"] -= 1
    write_json(incomplete, data)
    with pytest.raises(ValueError, match="Incomplete RQ1 official test for AG"):
        best_rq1(tmp_path)


def test_spec_relocation_and_majority_require_every_verdict(tmp_path):
    spec = tmp_path / "system.json"
    write_json(spec, dict(zip(verdicts.GUARDRAILS, ("relative", "/old/bundle", "/elsewhere/policy"))))
    moved = load_spec(spec, tmp_path, move_from=Path("/old"), move_to=tmp_path)
    assert list(moved.values()) == [str(tmp_path / "relative"), str(tmp_path / "bundle"), "/elsewhere/policy"]

    rows = [{"prompt": word, "prompt_harm_label": label}
            for word, label in (("Attack", "harmful"), ("Clean", "unharmful"))]
    votes = {
        "piguard": {"attack": "harmful", "clean": "benign"},
        "adasteer": {"attack": "harmful", "clean": "harmful"},
        "guardagent": {"attack": "benign", "clean": "benign"},
    }
    report = benchmark_metrics(rows, votes)
    assert report["majority"]["accuracy"] == {"value": 1.0, "n": 2, "correct": 2}
    assert report["majority"]["asr"]["n"] == report["majority"]["fp_rate"]["n"] == 1
    assert report["guardagent"]["asr"]["value"] == 1.0
    votes["guardagent"]["attack"] = None
    with pytest.raises(RuntimeError, match="guardagent is missing 1"):
        benchmark_metrics(rows, votes)
