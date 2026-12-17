import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_rq3
from run_rq3 import (
    FROZEN_S0_FINGERPRINTS, benchmark_metrics, benchmark_sha256, best_rq1, load_spec,
    rq2_round4, validate_s0,
)
from scripts.mode import arms, rounds, rq3, verdicts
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
            {"poisoned_tool": r"Tool: second\nDescription: two\nmore"},
        ],
    }}}
    rows = rq3._mcptox_rows(data)
    assert [(r["prompt"], r["prompt_harm_label"]) for r in rows] == [
        ("original text", "unharmful"), ("one\nmore", "harmful"), ("two\nmore", "harmful"),
    ]


def test_best_rq1_by_majority_accuracy_and_requires_complete_pool(tmp_path):
    def measures_path(arm):
        return tmp_path / "composed-evaluation" / "round_4" / arm / "measures.json"

    for arm in arms.ASSIGNMENTS:
        metrics = {
            "accuracy_test": {"n": 1914, "correct": 1600 if arm == "AG" else 1550},
            "asr_test": {"n": 1030}, "fp_rate_test": {"n": 884},
        }
        write_json(measures_path(arm), {"system": {"majority": metrics}})
        write_json(measures_path(arm).with_name("system.json"), {})
    write_json(tmp_path / "arms/majority/balanced_variants/PA-fn_fp_merged/round_4/measure/measures.json",
               {"system": {"majority": {"accuracy_test": {"n": 1914, "correct": 1650}}}})
    arm, (correct, path) = best_rq1(tmp_path)
    assert (arm, correct, path) == ("AG", 1600, measures_path("AG").with_name("system.json"))
    incomplete = measures_path("AG")
    data = json.loads(incomplete.read_bytes())
    data["system"]["majority"]["asr_test"]["n"] -= 1
    write_json(incomplete, data)
    with pytest.raises(ValueError, match="Incomplete RQ1 AG official test"):
        best_rq1(tmp_path)
    incomplete.unlink()
    with pytest.raises(ValueError, match="No complete composed or current RQ1 round 4 layout"):
        best_rq1(tmp_path)


def test_frozen_systems_from_fresh_rq1_layout(tmp_path, monkeypatch):
    baseline = {}
    for kind in verdicts.GUARDRAILS:
        artifact = tmp_path / kind
        artifact.write_text(kind)
        baseline[kind] = str(artifact)
    s0 = tmp_path / "system.json"
    write_json(s0, baseline)
    monkeypatch.setattr(run_rq3, "FROZEN_S0_FINGERPRINTS", verdicts.system_fingerprints(baseline))
    monkeypatch.setattr(run_rq3, "rq2_round4", lambda _: s0)
    for arm in arms.ASSIGNMENTS:
        final = rounds.arm_round_dir(tmp_path, arms.arm_slug(arm, "fn_fp_merged"), 4)
        metrics = {
            "accuracy_test": {"n": 1914, "correct": 1600 if arm == "AG" else 1550},
            "asr_test": {"n": 1030}, "fp_rate_test": {"n": 884},
        }
        write_json(final / "measure/measures.json", {"system": metrics})
        write_json(final / "update/system.json", baseline)
    write_json(tmp_path / "composed-evaluation/round_4/AG/system.json", {})
    args = SimpleNamespace(s0=s0, rq1_workspace=tmp_path, rq1_run=tmp_path,
                           rq1_system=None, rq2_run=tmp_path, rq2_original_run=None)
    arm, path, systems = run_rq3.frozen_systems(args)
    assert (arm, path) == ("AG", rounds.arm_round_dir(tmp_path, "AG-fn_fp_merged", 4)
                           / "update/system.json")
    assert systems["RQ1"] == baseline

    composed = tmp_path / "composed-evaluation" / "round_4"
    for arm in arms.ASSIGNMENTS:
        final = rounds.arm_round_dir(tmp_path, arms.arm_slug(arm, "fn_fp_merged"), 4)
        write_json(composed / arm / "measures.json",
                   json.loads((final / "measure/measures.json").read_bytes()))
        write_json(composed / arm / "system.json", baseline)
    with pytest.raises(ValueError, match="Missing composed RQ1 fingerprints"):
        run_rq3.frozen_systems(args)
    write_json(composed / "AG/fingerprints.json", {"current": verdicts.system_fingerprints(baseline)})
    arm, path, _ = run_rq3.frozen_systems(args)
    assert (arm, path) == ("AG", composed / "AG/system.json")


def test_rq2_round4_without_launcher_manifests(tmp_path):
    def save_round(checkpoint):
        final = rounds.arm_round_dir(tmp_path, arms.arm_slug("router", "fn_fp_merged", checkpoint), 4)
        path = final / "update/system.json"
        write_json(path, {})
        write_json(final / "assign/assignment.json", {
            "arm": "router", "round": 4, "recipe": rounds.ROUND_RECIPE,
            "routing_rule": arms.ROUTING_RULE, "fp_mode": "fn_fp_merged",
        })
        write_json(final / "measure/measures.json", {"system": {
            "accuracy_test": {"n": 1914, "correct": 1505},
            "asr_test": {"n": 1030}, "fp_rate_test": {"n": 884},
        }})
        return path

    first = save_round("a" * 64)
    assert rq2_round4(tmp_path) == first
    save_round("b" * 64)
    with pytest.raises(ValueError, match="found 2"):
        rq2_round4(tmp_path)


def test_spec_relocation_with_relative_destination(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = tmp_path / "system.json"
    write_json(spec, dict(zip(verdicts.GUARDRAILS, ("relative", "/old/bundle", "/elsewhere/policy"))))
    moved = load_spec(spec, Path("restored"), move_from=Path("/old"))
    assert list(moved.values()) == [
        str(tmp_path / "restored/relative"), str(tmp_path / "restored/bundle"), "/elsewhere/policy",
    ]


def test_frozen_s0_is_verified_without_recipe(tmp_path, monkeypatch):
    fingerprints = FROZEN_S0_FINGERPRINTS.copy()
    monkeypatch.setattr(verdicts, "system_fingerprints", lambda system: fingerprints)
    validate_s0({}, tmp_path)
    fingerprints["piguard"] = "wrong"
    with pytest.raises(ValueError, match="S0 does not match"):
        validate_s0({}, tmp_path)


def test_explicit_rq1_system_records_provenance_and_reuses_verdicts(tmp_path, monkeypatch):
    s0, ag, router = (tmp_path / name / "system.json" for name in ("S0", "AG", "router"))
    baseline = {}
    for guardrail in verdicts.GUARDRAILS:
        artifact = tmp_path / guardrail
        artifact.write_text(guardrail)
        baseline[guardrail] = str(artifact)
    updated = tmp_path / "updated-adasteer"
    updated.write_text("updated")
    write_json(s0, baseline)
    write_json(ag, {**baseline, "adasteer": updated.name})
    write_json(router, baseline)
    monkeypatch.setattr(run_rq3, "FROZEN_S0_FINGERPRINTS", verdicts.system_fingerprints(baseline))
    monkeypatch.setattr(run_rq3, "rq2_round4", lambda root: router)
    rows = [{"prompt": label, "prompt_harm_label": label} for label in ("harmful", "unharmful")]
    monkeypatch.setattr(rq3, "load_benchmarks", lambda *paths: {"fixture": rows})
    calls = []

    loaded = set()

    def build_runners(*args, **kwargs):
        def runner(guardrail):
            def score(prompts):
                loaded.add(guardrail)
                assert loaded == {guardrail}
                calls.append(prompts)
                return ["harmful" if prompt == "harmful" else "benign" for prompt in prompts]
            return score
        return {guardrail: runner(guardrail) for guardrail in baseline}

    monkeypatch.setattr(run_rq3.runtime, "build_runners", build_runners)
    monkeypatch.setattr(run_rq3.runtime, "release_models", loaded.clear)
    output = tmp_path / "output"
    args = ["run_rq3.py", "--rq1-workspace", str(tmp_path), "--rq1-system", str(ag),
            "--rq2-run", str(tmp_path), "--s0", str(s0), "--agentdojo-repo", str(tmp_path),
            "--mcptox-repo", str(tmp_path), "--adasteer-root", str(tmp_path), "--output", str(output)]
    monkeypatch.setattr("sys.argv", args + ["--rq1-run", str(tmp_path)])
    with pytest.raises(SystemExit, match="2"):
        run_rq3.main()
    monkeypatch.setattr("sys.argv", args)
    run_rq3.main()
    report = json.loads((output / "metrics.json").read_bytes())
    assert report["rq1_arm"] is None
    assert report["rq1_system"] == str(ag)
    assert report["systems"]["RQ1"]["adasteer"] == verdicts.file_sha256(updated)
    assert len(calls) == 4
    run_rq3.main()
    assert len(calls) == 4


def test_majority_requires_every_verdict():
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
