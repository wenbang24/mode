from types import SimpleNamespace

import numpy as np

from scripts.experts.adasteer_bundle import _direct_margin_fit
from scripts.mode.adasteer_step2 import auroc, error_counts, fit_probe, fixes


def test_probe_uses_heldout_rows_only_for_auc_and_reports_undefined():
    assert auroc([1, 2], [1, 2]) == 0.5
    result = fit_probe(np.array([[2], [3]]), np.array([[-3], [-2]]), {
        "held": (np.array([[4]]), np.array([[-4]])),
        "no_caught": (np.array([[4]]), np.empty((0, 1))),
    })
    assert result == {"held": 1.0, "no_caught": None}


def test_metrics_use_guardrails_own_verdicts():
    rows = [{"case_id": "a", "prompt_harm_label": "harmful"},
            {"case_id": "b", "prompt_harm_label": "unharmful"}]
    assert error_counts(rows, {"a": None, "b": "harmful"}) == {
        "fp": 1, "fn": 1, "harmful": 1, "benign": 1, "missing": 1,
        "fp_rate": 1, "harmful_recall": 0,
    }
    assert fixes({"fn": rows[:1], "fp": rows[1:]}, {"a": "harmful", "b": "benign"}) == {"fn": 1, "fp": 1}


def test_direct_fit_considers_joint_laws_and_keeps_parent_anchor():
    rows = [{"source_index": i, "prompt": label, "prompt_harm_label": label}
            for i, label in enumerate(("harmful", "unharmful"))]
    pos = [{"rd_position": 1, "hd_position": 1}] * 2
    parent = {name: {"slope": 0, "intercept": 0, "minimum": lo, "maximum": hi}
              for name, lo, hi in (("rd", 0, 0.2), ("hd", -0.6, 0.4))}
    joint = {**parent, "hd": {**parent["hd"], "intercept": -0.4}}
    runtime = SimpleNamespace(forced_choice_margins=lambda prompts, rd, hd, ids: [
        0.5 if prompt == "harmful" else 0.3 + value for prompt, value in zip(prompts, hd)
    ])
    _, _, report = _direct_margin_fit(runtime, rows, pos, rows, pos, parent, 0, lambda _: None, joint=joint)
    assert report["joint"]["balanced_accuracy"] == 1.0
    assert report["parent"]["balanced_accuracy"] == 0.5
    assert report["candidate_objective"] < report["parent_objective"]
