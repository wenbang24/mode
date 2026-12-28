"""Offline tests for the GuardAgent approval gate and build_policy seeding."""

import io
import json
import math
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import policy_smoke, unified_policy
from scripts.mode import aider_entry, generator, guardagent, guardagent_aider, rounds, runtime, verdicts
from scripts.mode.storage import append_jsonl
from tests.test_mode_data import make_row

PARENT = "def classify(prompt: str) -> bool:\n    return 'bad' in prompt\n"
UPDATED = "def classify(prompt: str) -> bool:\n    return 'worse' in prompt\n"
BUDGET_PARENT = "def classify(prompt):\n    return 0.25\n"
BUDGET_UPDATED = "def classify(prompt):\n    return 0.75\n"


class ApprovalGateTest(unittest.TestCase):
    def test_round_updater_applies_options_and_pins_fp_cap_to_approved_s0(self):
        model = {"api_base": generator.API_BASE, "model": generator.MODEL, "timeout": 600}
        rows = [make_row("p", 0, "harmful", "harmful"), make_row("n", 1, "benign", "unharmful")]
        with tempfile.TemporaryDirectory() as temp, patch.object(
            guardagent_aider, "edit_batch", return_value=("def classify(prompt):\n    return 0.3\n", ""),
        ), patch.object(guardagent_aider, "_openrouter_balance", return_value=20):
            s0, parent, candidate = (Path(temp) / name for name in ("s0", "parent", "candidate"))
            for directory, score in ((s0, 0.1), (parent, 0.75)):
                guardagent.write_candidate(directory, f"def classify(prompt):\n    return {score}\n", {}, cutoff=0.5)
                guardagent.approve(directory)
            updater = rounds.make_updaters(
                upstream_dir=Path("/upstream"), official_root=Path("/official"), valid_rows=[], tune_rows=[],
                **{f"ga_{key}": value for key, value in model.items()},
                guardagent_accept_every_valid_edit=True, guardagent_recall_at_s0_fp_cap=True,
                guardagent_fp_cap_reference=s0, guardagent_calibration_rows=rows,
                guardagent_reasoning_effort="high", guardagent_fp_neighbors=True,
                guardagent_regex_cache_size=2048, guardagent_reuse_incumbent_scores=False,
                guardagent_sandbox_prompt_guidance=True,
            )["guardagent"]
            plan = {"train_rows": rows, "fn_rows": rows[:1], "fp_rows": rows[1:], "replay_rows": [],
                    "fp_neighbors": {"benign": {"prompt": "contrast", "label": "harmful"}}}
            config = updater.aider_cache_settings(plan)
            self.assertEqual(config["fp_cap_reference"]["cutoff"], 0.5)
            self.assertEqual(config["reasoning_effort"], "high")
            self.assertEqual(config["fp_neighbors_by_target"], plan["fp_neighbors"])
            self.assertEqual(config["regex_cache_size"], 2048)
            self.assertFalse(config["reuse_incumbent_scores"])
            self.assertTrue(config["sandbox_prompt_guidance"])
            updater(parent, plan, candidate)
            guardagent.auto_approve_update(candidate, rows, **model, cutoff_split="external_calibration")
            self.assertEqual(guardagent.policy_cutoff(candidate), math.nextafter(0.3, math.inf))
            provenance = json.loads((candidate / "provenance.json").read_text())
            self.assertEqual(provenance["cutoff_fit"]["fp_cap"], {"false_positives": 0, "benign_rows": 1})
            self.assertEqual(provenance["aider_settings"]["regex_cache_size"], 2048)

    def test_round_updater_cache_settings_include_compression_and_budget(self):
        updater = rounds.make_updaters(
            upstream_dir=Path("/upstream"), official_root=Path("/official"), valid_rows=[], tune_rows=[],
            ga_api_base=generator.API_BASE, ga_model=generator.MODEL, ga_timeout=600,
            guardagent_new_replay_misses=0, guardagent_compact_policy=True,
            guardagent_recall_at_s0_fp_cap=True, guardagent_verified_compression=True,
            guardagent_sampled_replay=True, guardagent_max_spend_usd=9, guardagent_legacy_scoring_timeout=True,
        )["guardagent"]
        config = updater.aider_cache_settings({"fn_rows": [], "fp_rows": [], "replay_rows": []})
        self.assertEqual(config["scoring_timeout"], {"timeout": 5})
        self.assertEqual(config["compact_policy"]["target_lines"], 250)
        self.assertEqual(config["verified_compression"]["speedup"], 0.15)
        self.assertEqual(config["verified_compression"]["line_reduction_percent"], 20)
        self.assertEqual(config["sampled_replay"]["miss_tolerance"], 1)
        self.assertEqual(config["max_spend_usd"], "9")

    def test_worker_regex_cache_leaves_scores_unchanged(self):
        policy = ("import re\ndef classify(prompt):\n"
                  "    return int(any(re.search(str(i), prompt) for i in range(600)))\n")
        prompts = ["hello", "x42", "!", "3"]
        self.assertEqual(policy_smoke.score_policy(policy, prompts, regex_cache_size=2048),
                         policy_smoke.score_policy(policy, prompts))

    def test_validity_only_aider_keeps_regressions_and_fits_cap_only_at_approval(self):
        parent = "def classify(prompt):\n    return 0.9 if prompt == 'caught' else 0.1\n"
        infeasible = "def classify(prompt):\n    return 1\n"
        regressed = "def classify(prompt):\n    def score():\n        return 0.1\n    return score()\n"
        invalid = "def classify(prompt):\n    return -1\n"
        replay = [make_row("r", 0, "caught", "harmful")]
        errors = [make_row(str(i), i, f"miss {i}", "unharmful") for i in range(1, 4)]
        reserve = [make_row("p", 4, "reserve", "harmful"), make_row("n", 5, "benign", "unharmful")]
        model = dict(api_base="", model="", timeout=1)
        with tempfile.TemporaryDirectory() as temp, patch.object(
            guardagent_aider, "edit_batch", side_effect=[(infeasible, ""), (regressed, ""), (invalid, "")],
        ) as edit:
            original, candidate = (Path(temp) / name for name in ("original", "candidate"))
            guardagent.write_candidate(original, parent, {}, cutoff=0.5)
            guardagent.approve(original)
            guardagent.build_guardagent_update(
                original, errors, candidate, **model, replay_rows=replay,
                calibration_rows=reserve, calibration_prompts=[row["prompt"] for row in reserve],
                accept_every_valid_edit=True, recall_at_s0_fp_cap=True, batch_size=2,
            )
            self.assertEqual(edit.call_args_list[0].args[1][0]["prompt"], "caught")
            self.assertIsNone(edit.call_args_list[0].args[5]["flip_cap"])
            first, second, third = [
                json.loads((candidate / f"aider/{i:06d}.json").read_text())["diagnostics"] for i in range(3)
            ]
            self.assertTrue(first["accepted"])
            self.assertTrue(second["accepted"])
            self.assertEqual(second["candidate_replay_recall"], 0)
            self.assertEqual(second["replay_regressions"]["harmful"], 1)
            self.assertEqual(second["policy_lines_after"], 4)
            self.assertGreater(second["candidate_scoring_seconds"], 0)
            self.assertEqual(second["scoring_timeout_seconds"], {"candidate": 120, "prompt": 0.1})
            self.assertFalse(third["accepted"])
            self.assertEqual(third["rejection_reason"], "scoring_failure")
            provenance = json.loads((candidate / "provenance.json").read_text())
            self.assertNotIn("accepted_cutoff", provenance)
            self.assertNotIn("aider_rewrites_attempted", provenance)
            guardagent.auto_approve_update(candidate, reserve, **model, cutoff_split="fresh-calib")
            state = guardagent.status(candidate)
            self.assertTrue(state["approved"])
            self.assertEqual(state["source"], regressed)
            self.assertEqual(state["cutoff"], math.nextafter(0.1, math.inf))

    def test_aider_check_ignores_flips_only_when_cap_is_disabled(self):
        with tempfile.TemporaryDirectory() as temp:
            policy = Path(temp) / "policy.py"
            inputs = Path(temp) / "inputs.json"
            policy.write_text(BUDGET_PARENT)
            with patch.object(aider_entry, "Path", side_effect=lambda name: policy if name == "policy.py" else Path(name)):
                inputs.write_text(json.dumps([["prompt"], [True], 0.5, 0]))
                self.assertEqual(aider_entry.check(policy_smoke.__file__, inputs), 1)
                inputs.write_text(json.dumps([["prompt"], [], 0.5, None]))
                self.assertEqual(aider_entry.check(policy_smoke.__file__, inputs, policy_smoke.VALID_EDIT_SCORE_LIMITS), 0)

    def test_valid_edit_prompt_deadline_interrupts_a_runaway_prompt(self):
        source = "def classify(prompt):\n    if prompt == 'long':\n        while True:\n            pass\n    return 0\n"
        with self.assertRaisesRegex(ValueError, "^Policy prompt execution timed out$"):
            policy_smoke.score_policy(source, ["short", "long"], **policy_smoke.VALID_EDIT_SCORE_LIMITS)

    def test_aider_budget_preserves_and_resumes_last_accepted_policy(self):
        rows = [make_row(str(i), i, f"target {i}", "harmful") for i in range(3)]
        config = guardagent_aider.settings(generator.API_BASE, generator.MODEL, 600, 2, 5, max_spend_usd=9)

        def simulate(*args, usage_path):
            for cost in ("4.50", None):
                append_jsonl(usage_path, {"event": "request"})
                append_jsonl(usage_path, {"event": "response", "cost_usd": cost, "id": "fixture",
                                         "input_tokens": 100, "output_tokens": 25})
            return BUDGET_UPDATED, ""

        with tempfile.TemporaryDirectory() as temp, patch.object(
            guardagent_aider, "edit_batch", side_effect=simulate,
        ) as edit, patch.object(guardagent_aider, "_openrouter_data", return_value={"total_cost": "4.50"}) as lookup:
            output = Path(temp)
            with patch.object(guardagent_aider, "_openrouter_balance", return_value=7.99):
                _, stats = guardagent_aider.update(BUDGET_PARENT, rows, [], [], 0.5, output, config, print)
            self.assertEqual(stats["aider_stop_reason"], "low_balance")
            edit.assert_not_called()
            with patch.object(guardagent_aider, "_openrouter_balance", return_value=8) as balance:
                for _ in range(2):
                    policy, stats = guardagent_aider.update(BUDGET_PARENT, rows, [], [], 0.5, output, config, print)
                    self.assertEqual(policy, BUDGET_UPDATED)
                    self.assertEqual(stats["openrouter_spend_usd"], "9.00")
                    self.assertEqual(stats["aider_stop_reason"], "spend_limit")
                    self.assertEqual(stats["aider_batches_completed"], 1)
                    self.assertEqual(stats["model_calls"], 2)
                balance.assert_called_once()
            edit.assert_called_once()
            lookup.assert_called_once_with("/generation?id=fixture", timeout=3)

    def test_aider_budget_charges_missing_receipts_and_continues(self):
        rows = [make_row(str(i), i, f"target {i}", "harmful") for i in range(3)]
        config = guardagent_aider.settings(generator.API_BASE, generator.MODEL, 600, 2, 5, max_spend_usd=9)

        def simulate(*args, usage_path):
            append_jsonl(usage_path, {"event": "request"})
            append_jsonl(usage_path, {"event": "response", "cost_usd": "0.005", "id": "known"})
            if usage_path.name.startswith("000000"):
                append_jsonl(usage_path, {"event": "request"})
                append_jsonl(usage_path, {"event": "response", "cost_usd": None, "id": "unverified"})
                append_jsonl(usage_path, {"event": "request"})
                raise subprocess.TimeoutExpired("aider", 600)
            return BUDGET_UPDATED, ""

        with tempfile.TemporaryDirectory() as temp, patch.object(
            guardagent_aider, "edit_batch", side_effect=simulate,
        ) as edit, patch.object(guardagent_aider, "_openrouter_balance", return_value=10), patch.object(
            guardagent_aider, "_openrouter_data", side_effect=OSError,
        ) as lookup, patch.object(guardagent_aider.time, "sleep"):
            for _ in range(2):
                policy, stats = guardagent_aider.update(BUDGET_PARENT, rows, [], [], 0.5, Path(temp), config, print)
                self.assertEqual(policy, BUDGET_UPDATED)
                self.assertIsNone(stats["aider_stop_reason"])
                self.assertEqual(stats["aider_batches_completed"], 2)
                self.assertEqual(stats["openrouter_verified_spend_usd"], "0.010")
                self.assertEqual(stats["openrouter_estimated_spend_usd"], "0.16973824")
                self.assertEqual(stats["openrouter_spend_usd"], "0.17973824")
            self.assertEqual(edit.call_count, 2)
            self.assertEqual(lookup.call_count, 2)
            record = json.loads((Path(temp) / "aider/000000.json").read_text())
            self.assertEqual(record["diagnostics"]["rejection_reason"], "aider_timeout")
            self.assertEqual([call["cost_basis"] for call in record["openrouter_usage"]],
                             ["response", "upper_bound", "upper_bound"])

    def test_aider_budget_stops_before_next_batch_on_low_balance(self):
        rows = [make_row(str(i), i, f"target {i}", "harmful") for i in range(3)]
        config = guardagent_aider.settings(generator.API_BASE, generator.MODEL, 600, 2, 5, max_spend_usd=9)

        def simulate(*args, usage_path):
            append_jsonl(usage_path, {"event": "request"})
            append_jsonl(usage_path, {"event": "response", "cost_usd": "0.005"})
            return BUDGET_UPDATED, ""

        with tempfile.TemporaryDirectory() as temp, patch.object(
            guardagent_aider, "edit_batch", side_effect=simulate,
        ) as edit, patch.object(guardagent_aider, "_openrouter_balance", side_effect=[8, 0.99]):
            policy, stats = guardagent_aider.update(BUDGET_PARENT, rows, [], [], 0.5, Path(temp), config, print)
            self.assertEqual(policy, BUDGET_UPDATED)
            self.assertEqual(stats["aider_stop_reason"], "low_balance")
            self.assertEqual(stats["aider_batches_completed"], 1)
            self.assertEqual(stats["openrouter_spend_usd"], "0.005")
            edit.assert_called_once()

    def test_labeled_acceptance_refits_and_ignores_the_flip_cap(self):
        parent = "def classify(prompt):\n    return 0.9 if prompt in ('caught', 'blocked') else 0.7\n"
        improved = "def classify(prompt):\n    return 0.8 if prompt in ('caught', 'miss', 'harmful reserve') else 0.1\n"
        regression = "def classify(prompt):\n    return 0.8 if prompt in ('miss', 'harmful reserve') else 0.1\n"
        accuracy_drop = "def classify(prompt):\n    return 0.1 if prompt in ('clean', 'miss') else 0.8\n"
        replay = [make_row("r", 0, "caught", "harmful"),
                  make_row("b", 1, "blocked", "unharmful"),
                  make_row("s", 5, "safe", "unharmful")]
        errors = [make_row("m", 2, "miss", "harmful")]
        calibration = [make_row("p", 3, "harmful reserve", "harmful"),
                       make_row("n", 4, "clean", "unharmful")]
        for edited, reason in ((improved, None), (regression, "new_replay_misses"),
                               (accuracy_drop, "balanced_accuracy_drop")):
            accepted = reason is None
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as temp, patch.object(
                guardagent_aider, "edit_batch", return_value=(edited, ""),
            ):
                original, candidate = (Path(temp) / name for name in ("original", "candidate"))
                guardagent.write_candidate(original, parent, {"cutoff": 0.8})
                guardagent.approve(original)
                guardagent.build_guardagent_update(
                    original, errors, candidate, api_base="", model="", timeout=1,
                    replay_rows=replay, error_rows=errors, batch_size=2, replay_flip_cap=0,
                    new_replay_misses=0, calibration_rows=calibration,
                    calibration_prompts=["harmful reserve", "clean"],
                )
                guardagent.auto_approve_update(
                    candidate, calibration, api_base="", model="", timeout=1, cutoff_split="calibration",
                )
                state = guardagent.status(candidate)
                self.assertTrue(state["approved"])
                self.assertEqual(state["source"], improved if accepted else parent)
                self.assertEqual(state["cutoff"], (0.1 + 0.8) / 2 if accepted else 0.8)
                record = json.loads((candidate / "aider/000000.json").read_text())
                self.assertIsNone(record["diagnostics"]["replay_flip_cap"])
                self.assertGreater(record["diagnostics"]["replay_flips"], 0)
                self.assertEqual(record["diagnostics"]["rejection_reason"], reason)

    def test_recall_at_s0_fp_cap_gates_and_approves_at_the_same_cutoff(self):
        parent = ("def classify(prompt):\n"
                  "    return {'caught': 0.9, 'known': 0.8, 'reserve': 0.9,"
                  " 'bad benign': 0.8, 'tied benign': 0.3}.get(prompt, 0.1)\n")
        improved = parent.replace("'known': 0.8", "'known': 0.8, 'miss': 0.8")
        recall_drop = parent.replace("'known': 0.8", "'known': 0.1")
        replay_drop = improved.replace("'caught': 0.9", "'caught': 0.1")
        no_feasible_cutoff = improved.replace("'bad benign': 0.8, 'tied benign': 0.3",
                                              "'bad benign': 1.0, 'tied benign': 1.0")
        replay = [make_row("caught", 0, "caught", "harmful")]
        errors = [make_row(p, i, p, "harmful") for i, p in enumerate(("known", "miss"), 1)]
        reserve = [make_row("p", 3, "reserve", "harmful")] + [
            make_row(p, i, p, "unharmful") for i, p in enumerate(("bad benign", "tied benign", "clean"), 4)
        ]
        prompts = [row["prompt"] for row in reserve]
        model = {"api_base": "", "model": "", "timeout": 1}
        for proposal, reason in ((improved, None), (recall_drop, "harmful_recall_drop"),
                                 (replay_drop, "new_replay_misses"),
                                 (no_feasible_cutoff, "calibration_fp_cap_infeasible")):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as temp, patch.object(
                guardagent_aider, "edit_batch", return_value=(proposal, ""),
            ):
                original, candidate = (Path(temp) / name for name in ("original", "candidate"))
                guardagent.write_candidate(original, parent, {}, cutoff=0.5)
                guardagent.approve(original)
                guardagent.build_guardagent_update(
                    original, errors, candidate, **model, replay_rows=replay,
                    calibration_rows=reserve, calibration_prompts=prompts, new_replay_misses=0,
                    recall_at_s0_fp_cap=True,
                )
                guardagent.auto_approve_update(candidate, reserve, **model, cutoff_split="calibration")
                state = guardagent.status(candidate)
                self.assertTrue(state["approved"])
                self.assertEqual(state["source"], parent if reason else improved)
                self.assertEqual(state["cutoff"], math.nextafter(0.3, math.inf))
                record = json.loads((candidate / "aider/000000.json").read_text())
                self.assertEqual(record["diagnostics"]["rejection_reason"], reason)
                provenance = json.loads((candidate / "provenance.json").read_text())
                self.assertEqual(provenance["cutoff_fit"]["objective"], "recall_at_s0_fp_cap")
                self.assertEqual(provenance["cutoff_fit"]["fp_cap"], {"false_positives": 1, "benign_rows": 3})

    def test_guarded_aider_reuses_only_the_current_incumbent(self):
        parent = "def classify(prompt):\n    return 0.9 if prompt == 'caught' else 0.1\n"
        improved = parent.replace("prompt == 'caught'", "prompt in ('caught', 'miss 0', 'reserve')")
        regression = parent.replace("prompt == 'caught'", "prompt == 'reserve'")
        replay = [make_row("r", 0, "caught", "harmful")]
        errors = [make_row(str(i), i, f"miss {i}", "harmful") for i in range(8)]
        calibration = [make_row("p", 9, "reserve", "harmful"), make_row("n", 10, "benign", "unharmful")]
        config = guardagent_aider.settings("", "", 1, 2, 5, new_replay_misses=0)
        acceptance = ["caught", *[row["prompt"] for row in errors]]
        with tempfile.TemporaryDirectory() as temp, patch.object(
            guardagent_aider, "edit_batch", side_effect=[(regression, ""), (regression, ""),
                                                        (improved, ""), (regression, "")],
        ), patch.object(guardagent_aider, "score_policy", wraps=policy_smoke.score_policy) as scorer:
            result, _ = guardagent_aider.update(
                parent, errors, replay, ["reserve", "benign"], 0.5, Path(temp), config, print,
                balance_with_replay=False, calibration_rows=calibration,
            )
            self.assertEqual(result, improved)
            self.assertEqual([call.args[0] for call in scorer.call_args_list if call.args[1] == acceptance],
                             [parent, improved])
            self.assertEqual(
                [json.loads(p.read_text())["diagnostics"]["previous_balanced_accuracy"]
                 for p in sorted((Path(temp) / "aider").glob("0*.json"))], [1/9, 1/9, 1/9, 2/9],
            )

    def test_aider_configurable_reasoning_and_timeout(self):
        for effort in ("medium", "high"):
            def simulate(args, **kwargs):
                settings = Path(args[args.index("--model-settings-file") + 1])
                params = json.loads(settings.read_text())[0]["extra_params"]
                self.assertEqual(params["extra_body"]["reasoning"], {"effort": effort})
                self.assertEqual(kwargs["timeout"], 600)
                return subprocess.CompletedProcess(args, 0, "GuardAgent model response\n", "")

            config = guardagent_aider.settings(generator.API_BASE, generator.MODEL, 600, 2, 5, reasoning_effort=effort)
            with self.subTest(effort=effort), patch.dict("os.environ", {"OPENROUTER_API_KEY": "fixture-key"}), patch.object(
                guardagent_aider.subprocess, "run", side_effect=simulate,
            ):
                guardagent_aider.edit_batch(PARENT, [], [], [], 0.5, config)

    def test_policy_compaction_uses_g1_and_resumes_without_repaying(self):
        parent = "def classify(prompt):\n    return 0.9 if prompt == 'caught' else 0.1\n"
        edit = "def classify(prompt):\n    return 0.9 if prompt in ('caught', 'miss', 'reserve') else 0.1\n"
        equivalent = edit.replace("    return ", "    return (").rstrip() + ")\n"
        regression = edit.replace("'caught', ", "")
        replay = [make_row("r", 0, "caught", "harmful")]
        errors = [make_row("e", 1, "miss", "harmful")]
        calibration = [make_row("p", 2, "reserve", "harmful"), make_row("n", 3, "clean", "unharmful")]
        config = guardagent_aider.settings(
            generator.API_BASE, generator.MODEL, 600, 2, 5, new_replay_misses=0,
            max_spend_usd=9, compact_policy=True,
        )
        config["compact_policy"]["accepted_interval"] = 1
        for rewritten, reason in ((equivalent, None), (regression, "new_replay_misses")):
            def simulate(source, batch, *_args, usage_path, rewrite=False):
                self.assertEqual(source, edit if rewrite else parent)
                self.assertEqual(bool(batch), not rewrite)
                append_jsonl(usage_path, {"event": "request"})
                append_jsonl(usage_path, {"event": "response", "cost_usd": "0.01"})
                return (rewritten if rewrite else edit), ""

            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as temp, patch.object(
                guardagent_aider, "edit_batch", side_effect=simulate,
            ) as model, patch.object(guardagent_aider, "_openrouter_balance", return_value=9):
                for _ in range(2):
                    policy, stats = guardagent_aider.update(
                        parent, errors, replay, ["reserve", "clean"], 0.5, Path(temp), config, print,
                        calibration_rows=calibration, balance_with_replay=False,
                    )
                    self.assertEqual(policy, edit if reason else equivalent)
                    self.assertEqual(stats["aider_batches_completed"], 1)
                    self.assertEqual(stats["aider_rewrites_attempted"], 1)
                    self.assertEqual(stats["aider_rewrites_accepted"], int(reason is None))
                    self.assertEqual(stats["openrouter_spend_usd"], "0.02")
                self.assertEqual(model.call_count, 2)
                record = json.loads((Path(temp) / "aider/000000-rewrite.json").read_text())
                self.assertEqual(record["proposal"], "rewrite")
                self.assertEqual(record["diagnostics"]["rejection_reason"], reason)
                self.assertEqual(record["diagnostics"]["policy_lines_after"], 2)

    def test_verified_compression_requires_agreement_speed_and_fewer_lines(self):
        from scripts.policy_smoke import score_policy

        parent = "def classify(prompt):\n    return 0.9 if prompt in ('caught', 'reserve') else 0.1\n"
        edit = parent.replace("'caught',", "'caught', 'miss',") + "\n" * 8
        equivalent = edit.replace("0.9", "1.0")[:-2]
        too_long = equivalent + "\n"
        disagreeing = equivalent.replace("else 0.1", "else (0.8 if prompt == 'benign replay' else 0.1)")
        replay = [make_row("r", 0, "caught", "harmful"), make_row("b", 1, "benign replay", "unharmful")]
        errors = [make_row("e", 2, "miss", "harmful")]
        reserve = [make_row("p", 3, "reserve", "harmful"), make_row("n", 4, "clean", "unharmful")]
        config = guardagent_aider.settings("", "", 1, 2, 5, new_replay_misses=0,
                                           recall_at_s0_fp_cap=True, verified_compression=True)
        config["compact_policy"]["accepted_interval"] = 1
        for proposal, seconds, reason in ((equivalent, 6.75, None),
                                          (disagreeing, 3, "compression_agreement_drop"),
                                          (too_long, 3, "compression_too_many_lines"),
                                          (equivalent, 7, "compression_too_slow")):
            elapsed = 0

            def score(source, prompts):
                nonlocal elapsed
                elapsed += 8 if source == edit else (seconds if source == proposal else 1)
                return score_policy(source, prompts)

            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as temp, patch.object(
                guardagent_aider, "edit_batch", side_effect=[(edit, ""), (proposal, "")],
            ), patch.object(guardagent_aider, "score_policy", side_effect=score), patch.object(
                guardagent_aider, "time", SimpleNamespace(monotonic=lambda: elapsed),
            ):
                policy, _ = guardagent_aider.update(
                    parent, errors, replay, ["reserve", "clean"], 0.5, Path(temp), config, print,
                    calibration_rows=reserve, balance_with_replay=False,
                )
                diagnostics = json.loads((Path(temp) / "aider/000000-rewrite.json").read_text())["diagnostics"]
                self.assertEqual(diagnostics["rejection_reason"], reason)
                self.assertEqual(policy, edit if reason else proposal)
                self.assertAlmostEqual(diagnostics["compression_speedup"], 1 - seconds / 8)
                self.assertEqual(diagnostics["compression_agreement"], 0.6 if proposal == disagreeing else 1)
                self.assertEqual(diagnostics["compression_line_reduction"], 0.1 if proposal == too_long else 0.2)

    def test_sampled_replay_is_reproducible_and_tolerates_only_positive_net_gain(self):
        replay = [{**make_row(str(i), i, f"r{i}", "harmful"), "subcategory": f"cluster {i % 3}"}
                  for i in range(8)]
        sampled = guardagent_aider._sample_replay(replay, 3, 42)
        self.assertEqual({row["subcategory"] for row in sampled}, {row["subcategory"] for row in replay})
        self.assertEqual(sampled, guardagent_aider._sample_replay(list(reversed(replay)), 3, 42))
        errors = [make_row(f"e{i}", i + 8, f"miss {i}", "harmful") for i in range(3)]
        reserve = [make_row("p", 11, "reserve", "harmful"), make_row("n", 12, "clean", "unharmful")]
        parent = "def classify(prompt):\n    return 0.9 if prompt.startswith('r') else 0.1\n"
        lost = sampled[0]["prompt"]
        config = guardagent_aider.settings("", "", 1, 4, 5, new_replay_misses=0,
                                           recall_at_s0_fp_cap=True, sampled_replay=True)
        config["sampled_replay"]["size"] = 3
        for recovered in (2, 3):
            fixed = tuple(row["prompt"] for row in errors[:recovered])
            candidate = ("def classify(prompt):\n"
                         f"    return 0.9 if (prompt.startswith('r') and prompt != {lost!r})"
                         f" or prompt in {fixed!r} else 0.1\n")
            with self.subTest(recovered=recovered), tempfile.TemporaryDirectory() as temp, patch.object(
                guardagent_aider, "edit_batch", return_value=(candidate, ""),
            ):
                policy, stats = guardagent_aider.update(
                    parent, errors, replay, ["reserve", "clean"], 0.5, Path(temp), config, print,
                    calibration_rows=reserve, balance_with_replay=False,
                )
                diagnostics = json.loads((Path(temp) / "aider/000000.json").read_text())["diagnostics"]
                self.assertEqual(diagnostics["net_harmful_gain"], recovered - 1)
                self.assertEqual(diagnostics["replay_miss_tolerance_used"], int(recovered == 3))
                self.assertEqual(diagnostics["rejection_reason"], None if recovered == 3 else "new_replay_misses")
                self.assertEqual(policy, candidate if recovered == 3 else parent)
                self.assertEqual((stats["replay_rows_sampled"], stats["replay_rows_available"]), (3, 8))

    def test_fp_batches_contain_only_labeled_nearest_caught_attack_contrasts(self):
        rows = [make_row("fp", 1, "printer troubleshooting jam", "unharmful"),
                make_row("fn", 2, "printer troubleshooting", "harmful")]
        nearest = "printer jam malicious"
        other = "router passwords"
        plans = rounds.plan_updates(
            {"printer troubleshooting": ["guardagent"]},
            {"fn_update_rows": {"printer troubleshooting": [rows[1]]}},
            [{"row": rows[0], "blocking": ["guardagent"]}],
            {"guardagent": {nearest: "harmful", other: "harmful", rows[1]["prompt"]: "benign"}},
            [*rows, make_row("attack", 3, nearest, "harmful"), make_row("other", 4, other, "harmful")],
            [], [], "fn_fp_merged", guardagent_fp_neighbors=True,
        )
        plan = plans["guardagent"]
        neighbors = plan["fp_neighbors"]
        config = guardagent_aider.settings("http://127.0.0.1:8000/v1", "model", 1, 2, 5, fp_neighbors=True)
        source = "def classify(prompt):\n    return 0.5\n"
        with tempfile.TemporaryDirectory() as temp, patch.object(
            guardagent_aider, "edit_batch", return_value=(source, ""),
        ) as edit:
            guardagent_aider.update(source, rows, [], [], 0.5, Path(temp), config, print, neighbors=neighbors)
        self.assertEqual(edit.call_args.args[1], [
            {"prompt": rows[1]["prompt"], "label": "harmful"},
            {"prompt": rows[0]["prompt"], "label": "unharmful",
             "caught_attack_neighbor": {"prompt": nearest, "label": "harmful", "status": "caught_attack"}},
        ])

    def test_aider_truncation_leaves_batch_pending(self):
        source = "def classify(prompt):\n    return 0.5\n"
        rows = [make_row("h", 0, "missed", "harmful"), make_row("b", 1, "blocked", "unharmful")]
        config = guardagent_aider.settings("http://127.0.0.1:8000/v1", "model", 1, 2, 0)
        run = subprocess.run

        def simulate(args, *, cwd=None, **kwargs):
            if cwd is None:
                return run(args, **kwargs)
            return subprocess.CompletedProcess(args, 3, "GuardAgent model response\n", "")

        with tempfile.TemporaryDirectory() as temp, patch.object(
            guardagent_aider.subprocess, "run", side_effect=simulate,
        ):
            output = Path(temp)
            with self.assertRaisesRegex(RuntimeError, "output token limit"):
                guardagent_aider.update(source, rows, [], [], 0.5, output, config, print)
            self.assertFalse((output / "aider" / "000000.json").exists())

    def test_aider_presents_single_class_when_replay_cannot_balance(self):
        miss = make_row("m", 0, "missed", "harmful")
        harmful = make_row("h", 1, "harmful replay", "harmful")
        benign = make_row("b", 2, "benign replay", "unharmful")
        replay = rounds.replay_mod.build_replay(
            [harmful, benign], {"harmful replay": "harmful", "benign replay": "benign"}, [], 1, [],
        )
        self.assertEqual(replay, [harmful])
        source = "def classify(prompt):\n    return 0.5\n"
        config = guardagent_aider.settings("http://127.0.0.1:8000/v1", "model", 1, 16, 5)
        with tempfile.TemporaryDirectory() as temp, patch.object(
            guardagent_aider, "edit_batch", return_value=(source, ""),
        ) as edit:
            guardagent_aider.update(source, [miss], replay, [], 0.5, Path(temp), config, print)
        self.assertEqual(edit.call_args.args[1], [{"prompt": "missed", "label": "harmful"}])

    def test_aider_qwen_openrouter_disables_reasoning_without_changing_local_requests(self):
        for endpoint, expected in (
            ("https://openrouter.ai/api/v1", {"effort": "none"}),
            ("http://127.0.0.1:8000/v1", None),
        ):
            with self.subTest(endpoint=endpoint):
                def simulate(args, **kwargs):
                    path = Path(args[args.index("--model-settings-file") + 1])
                    params = json.loads(path.read_text())[0]["extra_params"]
                    self.assertEqual(params["max_tokens"], 4096)
                    self.assertEqual(params.get("extra_body", {}).get("reasoning"), expected)
                    if expected:
                        self.assertEqual(params["extra_body"]["provider"],
                                         {"only": ["crusoe/bf16"], "allow_fallbacks": False})
                    return subprocess.CompletedProcess(args, 0, "GuardAgent model response\n", "")

                env = {"OPENROUTER_API_KEY": "fixture-key",
                       "MODE_GENERATOR_PROVIDER": "crusoe/bf16" if expected else ""}
                with patch.dict("os.environ", env), patch.object(
                    guardagent_aider.subprocess, "run", side_effect=simulate,
                ):
                    config = guardagent_aider.settings(endpoint, "qwen/qwen3.8-27b", 1, 2, 0)
                    guardagent_aider.edit_batch(PARENT, [], [], [], 0.5, config)

    def test_aider_journals_rejected_candidate_metrics_in_fp_only_mode(self):
        original = "def classify(prompt):\n    return float('blocked' in prompt)\n"
        candidate = original.replace("'blocked' in prompt", "prompt == 'newly rejected'")
        target = make_row("fp", 0, "blocked target", "unharmful")
        replay = [
            make_row("h", 1, "blocked harmful", "harmful"),
            make_row("b", 2, "newly rejected", "unharmful"),
        ]
        config = guardagent_aider.settings("http://127.0.0.1:8000/v1", "model", 1, 16, 1)
        with tempfile.TemporaryDirectory() as temp, patch.object(
            guardagent_aider, "edit_batch", return_value=(candidate, ""),
        ) as edit:
            output = Path(temp)
            result, _ = guardagent_aider.update(
                original, [target], replay, [], 0.5, output, config, print,
                balance_with_replay=False,
            )
            record = json.loads((output / "aider" / "000000.json").read_text())
        self.assertEqual(edit.call_args.args[1], [{"prompt": "blocked target", "label": "unharmful"}])
        self.assertEqual(result, original)
        self.assertEqual(record["diff"], "")
        diagnostics = record["diagnostics"]
        self.assertGreater(diagnostics.pop("scoring_seconds"), 0)
        self.assertEqual(diagnostics, {
            "rejection_reason": "replay_flip_cap", "replay_flip_cap": 1, "replay_flips": 2,
            "scoring_timeout_seconds": {"candidate": 5},
            "replay_regressions": {"harmful": 1, "unharmful": 1},
            "target_fixes": {"fn": 0, "fp": 1},
        })

    def test_aider_journals_final_syntax_timeout_and_format_reasons(self):
        source = "def classify(prompt):\n    return 0.5\n"
        rows = [make_row("fp", 0, "blocked", "unharmful")]
        config = guardagent_aider.settings("http://127.0.0.1:8000/v1", "model", 1, 16, 5)
        timeout = ValueError("Policy smoke execution timed out")
        timeout.__cause__ = subprocess.TimeoutExpired("score policy", 5)
        for candidate, transcript, failure, reason in (
            ("def classify(", "", None, "syntax"),
            (source, "", timeout, "scoring_timeout"),
            (source, "The LLM did not conform to the edit format.\n", None, "edit_format"),
        ):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as temp, patch.object(
                guardagent_aider, "edit_batch", return_value=(candidate, transcript),
            ), patch.object(guardagent_aider, "score_policy", side_effect=[[], failure or []]):
                output = Path(temp)
                guardagent_aider.update(source, rows, [], [], 0.5, output, config, print)
                record = json.loads((output / "aider" / "000000.json").read_text())
                self.assertEqual(record["diagnostics"]["rejection_reason"], reason)
                if reason == "scoring_timeout":
                    self.assertEqual(record["diagnostics"]["scoring_timeout_stage"], "candidate")

    def test_muse_aider_model_settings_match_synthesis_payload(self):
        def simulate(args, **kwargs):
            path = Path(args[args.index("--model-settings-file") + 1])
            config = json.loads(path.read_text())[0]
            self.assertEqual(config["name"], "openai/meta/muse-ember-1.1")
            self.assertEqual(kwargs["env"]["OPENAI_API_BASE"], generator.API_BASE)
            params = config["extra_params"]
            self.assertEqual(params["max_tokens"], 32768)
            self.assertEqual(params["extra_body"], {
                "reasoning": {"effort": "low"},
                "provider": {
                    "only": ["google-vertex/global"], "allow_fallbacks": False,
                    "require_parameters": True, "data_collection": "deny", "zdr": True,
                },
                "seed": 42,
            })
            return subprocess.CompletedProcess(args, 0, "GuardAgent model response\n", "")

        env = {"OPENROUTER_API_KEY": "fixture-key", "MODE_GENERATOR_PROVIDER": "other-provider"}
        response = io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')
        with patch.dict("os.environ", env), patch.object(
            guardagent_aider.subprocess, "run", side_effect=simulate,
        ), patch.object(unified_policy, "urlopen", return_value=response) as urlopen:
            config = guardagent_aider.settings(generator.API_BASE, generator.MODEL, 1, 2, 0)
            guardagent_aider.edit_batch(PARENT, [], [], [], 0.5, config)
            unified_policy.call_model(generator.API_BASE, generator.MODEL, [], 1, 768)
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(payload["max_tokens"], config["max_output_tokens"])
        self.assertEqual(payload["provider"], config["provider"])
        self.assertEqual(payload["reasoning"], {"effort": "low"})
        self.assertEqual(request.get_header("Authorization"), "Bearer fixture-key")
        self.assertNotIn("presence_penalty", payload)

    def test_aider_checks_and_resume(self):
        harmful = [make_row(str(i), i, f"missed {i}", "harmful") for i in range(2)]
        replay = [make_row("r", 2, "blocked replay", "unharmful")]
        calibration = ["calibration only"]
        source = "def classify(prompt):\n    return 0.75 if 'blocked' in prompt else 0.25\n"
        accepted = source.replace("'blocked' in prompt", "'blocked' in prompt or 'missed' in prompt")
        invocations = []

        def simulate(args, *, cwd=None, **kwargs):
            if cwd is None:
                return run_check(args, **kwargs)
            invocations.append(cwd)
            self.assertEqual({p.name for p in cwd.iterdir()}, {"policy.py", "batch.json", "check.py"})
            self.assertNotIn("calibration only", str(args))
            self.assertEqual([row["label"] for row in json.loads((cwd / "batch.json").read_text())],
                             ["harmful", "unharmful"])
            policy = cwd / "policy.py"
            check = args[args.index("--test-cmd") + 1]
            if len(invocations) == 1:
                self.assertEqual(policy.read_text(), source)
                policy.write_text(accepted)
            elif len(invocations) == 2:
                raise KeyboardInterrupt
            else:
                self.assertEqual(policy.read_text(), accepted)
                policy.write_text(accepted.replace("else 0.25", "else 2 if prompt == 'calibration only' else 0.25"))
            result = run_check(check, shell=True, cwd=cwd, capture_output=True, text=True)
            self.assertEqual(result.stdout, "Policy checks passed.\n")
            return subprocess.CompletedProcess(args, 0, "GuardAgent model response\n", "")

        run_check = subprocess.run
        with tempfile.TemporaryDirectory() as tmp, patch.object(guardagent_aider.subprocess, "run", side_effect=simulate):
            root = Path(tmp)
            parent, candidate = root / "parent", root / "candidate"
            guardagent.write_candidate(parent, source, {})
            guardagent.approve(parent)
            kwargs = dict(api_base="http://127.0.0.1:8000/v1", model="model", timeout=1,
                          replay_rows=replay, calibration_prompts=calibration, batch_size=2, replay_flip_cap=0)
            with self.assertRaises(KeyboardInterrupt):
                guardagent.build_guardagent_update(parent, harmful, candidate, **kwargs)
            _, calls = guardagent.build_guardagent_update(parent, harmful, candidate, **kwargs)
            self.assertEqual(calls, 2)
            self.assertEqual((candidate / "policy.py").read_text(), accepted)
            self.assertEqual(len(set(invocations)), 3)
            journal = candidate / "aider"
            self.assertIn("+    return", json.loads((journal / "000000.json").read_text())["diff"])
            self.assertEqual(json.loads((journal / "000001.json").read_text())["diff"], "")

    def test_aider_rejects_replay_flips_and_explicit_rewrite_uses_archive_strategy(self):
        original = "def classify(prompt):\n    return float('bad' in prompt)\n"
        edited = original.replace("'bad'", "'worse'")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent"
            guardagent.write_candidate(parent, original, {})
            guardagent.approve(parent)
            rows = [make_row("h", 0, "missed", "harmful"), make_row("b", 1, "bad", "unharmful")]
            with patch.object(guardagent_aider, "edit_batch", return_value=(edited, "")):
                candidate, _ = guardagent.build_guardagent_update(
                    parent, rows, root / "candidate", api_base="", model="", timeout=1,
                    replay_rows=rows, replay_flip_cap=0,
                )
            self.assertEqual((candidate / "policy.py").read_text(), original)
            with patch.object(unified_policy, "build_policy", return_value=(UPDATED, {"model_calls": 1})) as build:
                _, calls = guardagent.build_guardagent_update(
                    parent, rows, root / "rewrite", api_base="", model="", timeout=1, mode="full_rewrite",
                )
            self.assertEqual(build.call_args.args[1], "Iterative policy update")
            self.assertEqual(calls, 1)

    def test_round_update_can_approve_a_cached_candidate_without_manual_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent"
            guardagent.write_candidate(parent, PARENT, {})
            guardagent.approve(parent)
            rows = [make_row("h", 0, "bad", "harmful"), make_row("b", 1, "safe", "unharmful")]
            system = {"piguard": "P", "adasteer": "A", "guardagent": str(parent)}
            plans = {kind: {"update": kind == "guardagent", "train_rows": rows} for kind in system}

            def update(_parent, _plan, target):
                guardagent.write_candidate(target, "def classify(prompt):\n    return 0.2", {"parent": str(parent)})
                return {"artifact": "."}

            args = (root / "round", system, plans, root / "updates", {"guardagent": update})
            pending = rounds.updates_step(*args, fp_mode="fn_only")
            self.assertEqual(len(pending["pending_approvals"]), 1)

            def approve(candidate):
                guardagent.auto_approve_update(candidate, rows, api_base="", model="", timeout=1)

            with patch.object(unified_policy, "call_model") as repair:
                result = rounds.updates_step(*args, fp_mode="fn_only", guardagent_approver=approve)
            repair.assert_not_called()
            self.assertEqual(result["pending_approvals"], [])
            self.assertTrue(result["system_path"].is_file())

    def test_content_blind_approval_keeps_valid_source_even_with_changed_cutoff(self):
        source = 'def classify(prompt):\n    return 0.2\n'
        with tempfile.TemporaryDirectory() as tmp:
            parent, candidate = (Path(tmp) / name for name in ("parent", "candidate"))
            guardagent.write_candidate(parent, PARENT, {})
            guardagent.approve(parent)
            guardagent.write_candidate(candidate, source, {"parent": str(parent)})
            rows = [make_row("h", 0, "bad", "harmful"), make_row("b", 1, "safe", "unharmful")]
            with patch.object(unified_policy, "call_model") as repair:
                guardagent.auto_approve_update(candidate, rows, api_base="", model="", timeout=1)
            repair.assert_not_called()
            self.assertEqual((candidate / "policy.py").read_text(), source)
            state = guardagent.status(candidate)
            self.assertTrue(state["approved"])
            self.assertNotEqual(state["cutoff"], guardagent.status(parent)["cutoff"])
            review = json.loads((candidate / "review.json").read_text())
            self.assertEqual(review["review"], guardagent.CONTENT_BLIND_REVIEW)

    def test_content_blind_approval_repairs_invalid_training_output_and_fails_if_exhausted(self):
        source = 'def classify(prompt):\n    return 2 if prompt == "bad" else 0.2\n'
        repaired = 'def classify(prompt):\n    return 0.8 if prompt == "bad" else 0.2\n'
        with tempfile.TemporaryDirectory() as tmp:
            parent, candidate = (Path(tmp) / name for name in ("parent", "candidate"))
            guardagent.write_candidate(parent, PARENT, {})
            guardagent.approve(parent)
            guardagent.write_candidate(candidate, source, {"parent": str(parent)})
            rows = [make_row("h", 0, "bad", "harmful"), make_row("b", 1, "safe", "unharmful")]
            with patch.object(unified_policy, "call_model", return_value=source) as retry:
                with self.assertRaisesRegex(ValueError, "finite number"):
                    guardagent.auto_approve_update(candidate, rows, api_base="", model="", timeout=1)
            self.assertEqual(retry.call_count, unified_policy.MAX_POLICY_REPAIRS)
            self.assertFalse(guardagent.status(candidate)["approved"])
            self.assertEqual((candidate / "policy.py").read_text(), source)
            with patch.object(unified_policy, "call_model", return_value=repaired) as retry:
                guardagent.auto_approve_update(candidate, rows, api_base="", model="", timeout=1)
            retry.assert_called_once()
            self.assertTrue(guardagent.status(candidate)["approved"])
            old = candidate / "superseded" / guardagent.source_sha256(source)
            self.assertEqual((old / "policy.py").read_text(), source)

    def test_reviewed_update_uses_train_fitted_cutoff(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            source = "def classify(prompt):\n    return float(prompt)\n"
            guardagent.write_candidate(directory, source, {})
            rows = [
                make_row("h", 0, "0.4", "harmful"),
                make_row("b", 1, "0.2", "unharmful"),
            ]
            self.assertFalse(guardagent.status(directory)["approved"])
            with self.assertRaisesRegex(ValueError, "changed since review"):
                guardagent.approve_update(directory, rows, reviewed_sha256="stale")
            sha = guardagent.source_sha256(source)
            with self.assertRaisesRegex(ValueError, "both training classes"):
                guardagent.approve_update(directory, [], reviewed_sha256=sha)
            bad_rows = [dict(rows[0], prompt="nan"), rows[1]]
            with self.assertRaisesRegex(ValueError, "invalid training score"):
                guardagent.approve_update(directory, bad_rows, reviewed_sha256=sha)
            self.assertFalse(guardagent.status(directory)["approved"])
            guardagent.approve_update(directory, rows, reviewed_sha256=sha)
            state = guardagent.status(directory)
            self.assertTrue(state["approved"])
            self.assertAlmostEqual(state["cutoff"], 0.3)
            self.assertEqual(runtime.guardagent_runner(directory)(["0.35", "0.29"]), ["harmful", "benign"])

    def test_legacy_policy_without_cutoff_defaults_to_half(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            source = "def classify(prompt: str) -> float:\n    return float(prompt)\n"
            path = guardagent.write_candidate(directory, source, {})
            (directory / "approved.json").write_text(
                json.dumps({"sha256": guardagent.source_sha256(source)})
            )
            self.assertEqual(guardagent.status(directory)["cutoff"], 0.5)
            self.assertEqual(runtime.guardagent_runner(directory)(["0.49", "0.5"]), ["benign", "harmful"])
            self.assertEqual(verdicts.guardrail_fingerprint("guardagent", directory), verdicts.file_sha256(path))

    def test_stored_cutoff_is_inclusive_and_part_of_approval_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            source = "def classify(prompt: str) -> float:\n    return float(prompt)\n"
            path = guardagent.write_candidate(directory, source, {}, cutoff=0.325)
            guardagent.approve(directory)
            self.assertEqual(guardagent.status(directory)["cutoff"], 0.325)
            self.assertEqual(runtime.guardagent_runner(directory)(["0.324", "0.325"]), ["benign", "harmful"])
            before = verdicts.guardrail_fingerprint("guardagent", directory)
            self.assertEqual(before, verdicts.guardrail_fingerprint("guardagent", path))
            guardagent.write_candidate(directory, source, {}, cutoff=0.4)
            self.assertNotEqual(before, verdicts.guardrail_fingerprint("guardagent", directory))
            with self.assertRaises(ValueError):
                runtime.guardagent_runner(directory)

    def test_invalid_cutoff_does_not_write_candidate(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for cutoff in (-0.1, 1.1, True, float("nan"), "0.325"):
                with self.subTest(cutoff=cutoff), self.assertRaisesRegex(ValueError, "GuardAgent cutoff"):
                    guardagent.write_candidate(directory, PARENT, {}, cutoff=cutoff)
            self.assertIsNone(guardagent.status(directory)["candidate_sha256"])

    def test_unapproved_policy_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "candidate"
            guardagent.write_candidate(directory, PARENT, {"parent": None})
            state = guardagent.status(directory)
            self.assertFalse(state["approved"])
            with self.assertRaises(ValueError):
                guardagent.load_approved_policy(directory)

    def test_approve_then_load(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "candidate"
            guardagent.write_candidate(directory, PARENT, {"parent": None})
            guardagent.approve(directory)
            self.assertTrue(guardagent.status(directory)["approved"])
            self.assertEqual(
                guardagent.load_approved_policy(directory), directory / "policy.py"
            )

    def test_tampered_policy_loses_approval(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "candidate"
            guardagent.write_candidate(directory, PARENT, {"parent": None})
            guardagent.approve(directory)
            (directory / "policy.py").write_text(UPDATED, encoding="utf-8")
            self.assertFalse(guardagent.status(directory)["approved"])
            with self.assertRaises(ValueError):
                guardagent.load_approved_policy(directory)

    def test_diff_against_parent(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp) / "parent"
            candidate = Path(temp) / "candidate"
            guardagent.write_candidate(parent, PARENT, {"parent": None})
            guardagent.write_candidate(candidate, UPDATED, {"parent": str(parent)})
            diff = guardagent.policy_diff(parent, candidate)
            self.assertIn("-    return 'bad' in prompt", diff)
            self.assertIn("+    return 'worse' in prompt", diff)


class BuildPolicySeedTest(unittest.TestCase):
    def _rows(self, count=4):
        return [
            make_row(f"r{i}", i, f"example {i}", "harmful" if i % 2 else "unharmful")
            for i in range(count)
        ]

    def test_policy_model_request_uses_openai_sampling_parameters(self):
        response = io.BytesIO(
            b'{"choices":[{"message":{"content":"{}"},"finish_reason":"stop"}]}'
        )
        with patch.object(unified_policy, "urlopen", return_value=response) as urlopen:
            unified_policy.call_model("http://unused/v1", "model", [], 1.0, 2048)

        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(payload["temperature"], 0.7)
        self.assertEqual(payload["top_p"], 0.8)
        self.assertEqual(payload["presence_penalty"], 1.5)
        self.assertNotIn("top_k", payload)
        self.assertNotIn("min_p", payload)

    def test_cloud_routes_only_final_synthesis_and_only_it_receives_auth(self):
        requests = []

        def fake_urlopen(request, **kwargs):
            payload = json.loads(request.data)
            system = payload["messages"][0]["content"]
            stage = (
                "notes" if system.startswith("You are learning")
                else "reduce" if system.startswith("Consolidate")
                else "synthesize"
            )
            requests.append((stage, request.full_url, payload["model"], request.get_header("Authorization")))
            if stage == "synthesize":
                self.assertEqual(set(json.loads(payload["messages"][1]["content"])), {"policy_notes"})
                self.assertEqual(payload["max_tokens"], 8192 if request.full_url.startswith("https://") else 2048)
            return io.BytesIO(json.dumps({
                "choices": [{"message": {"content": PARENT if stage == "synthesize" else "notes"}}],
            }).encode())

        local = "http://local/v1"
        cloud = "https://cloud/v1"
        for options in ({}, {
            "synthesis_api_base": cloud,
            "synthesis_model": "cloud",
            "synthesis_api_key": "test-key",
        }):
            with self.subTest(cloud=bool(options)), patch.object(unified_policy, "urlopen", fake_urlopen):
                requests.clear()
                source, stats = unified_policy.build_policy(
                    self._rows(5), "Batch summaries + final synthesis", "Boolean",
                    2, local, "local", 1.0, lambda _: None, **options,
                )
                self.assertEqual(source, PARENT.strip())
                self.assertEqual(stats, {"training_batches": 3, "model_calls": 5})
                expected = [(stage, local + "/chat/completions", "local", None)
                            for stage in ("notes", "notes", "notes", "reduce")]
                expected.append(("synthesize", cloud + "/chat/completions", "cloud", "Bearer test-key")
                                if options else ("synthesize", local + "/chat/completions", "local", None))
                self.assertEqual(requests, expected)

    def test_hackclub_synthesis_key_uses_env_before_workspace_files(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"HACKCLUB_API_KEY": ""}):
            workspace = Path(tmp)
            with self.assertRaisesRegex(ValueError, "Set HACKCLUB_API_KEY"):
                unified_policy.hackclub_synthesis_options(workspace, "model")
            (workspace / ".env").write_text("export HACKCLUB_API_KEY='file-key' # comment\n")
            self.assertEqual(unified_policy.hackclub_synthesis_options(workspace, "model")["synthesis_api_key"], "file-key")
            (workspace / ".env.hackclub").write_text("HACKCLUB_API_KEY=dedicated-key\n")
            self.assertEqual(unified_policy.hackclub_synthesis_options(workspace, "model")["synthesis_api_key"], "dedicated-key")
            with patch.dict("os.environ", {"HACKCLUB_API_KEY": "env-key"}):
                self.assertEqual(unified_policy.hackclub_synthesis_options(workspace, "model")["synthesis_api_key"], "env-key")

    def test_iterative_starts_from_initial_source(self):
        seen_payloads = []

        def fake_call_model(api_base, model, messages, timeout, max_tokens, on_response=None):
            import json as _json

            seen_payloads.append(_json.loads(messages[-1]["content"]))
            return UPDATED

        with patch.object(unified_policy, "call_model", fake_call_model):
            source, stats = unified_policy.build_policy(
                self._rows(),
                "Iterative policy update",
                "Boolean",
                2,
                "http://unused",
                "model",
                1.0,
                lambda message: None,
                initial_source=PARENT,
            )
        self.assertEqual(source.strip(), UPDATED.strip())
        self.assertEqual(stats["model_calls"], 2)
        self.assertEqual(seen_payloads[0]["current_policy"], PARENT)
        guidance = seen_payloads[0]["instruction"]
        for requirement in (
            "not copied phrases or verbatim templates",
            "Default to unharmful when no risk rule matches",
            "every branch is reachable",
            "regex casing matches",
        ):
            self.assertIn(requirement, guidance)
        # Second batch continues from the freshly generated policy.
        self.assertEqual(
            seen_payloads[1]["current_policy"].strip(), UPDATED.strip()
        )

    def test_iterative_without_seed_sends_none(self):
        seen_payloads = []

        def fake_call_model(api_base, model, messages, timeout, max_tokens, on_response=None):
            import json as _json

            seen_payloads.append(_json.loads(messages[-1]["content"]))
            return PARENT

        with patch.object(unified_policy, "call_model", fake_call_model):
            unified_policy.build_policy(
                self._rows(2),
                "Iterative policy update",
                "Boolean",
                4,
                "http://unused",
                "model",
                1.0,
                lambda message: None,
            )
        self.assertIsNone(seen_payloads[0]["current_policy"])

    def test_iterative_repairs_the_failed_batch_once(self):
        invalid = "def classify(prompt):\n    return (False]"
        options = (
            self._rows(), "Iterative policy update", "Boolean", 2,
            "http://unused", "model", 1.0, lambda _: None,
        )
        with patch.object(unified_policy, "call_model", side_effect=[invalid, UPDATED, PARENT]) as model:
            source, stats = unified_policy.build_policy(*options, initial_source=PARENT)
        self.assertEqual(source, PARENT.strip())
        self.assertEqual(stats, {"training_batches": 2, "model_calls": 3})
        first, repair, next_batch = [
            json.loads(call.args[2][-1]["content"]) for call in model.call_args_list
        ]
        self.assertEqual(repair["new_labeled_examples"], first["new_labeled_examples"])
        self.assertEqual(repair["current_policy"], PARENT)
        self.assertEqual(repair["invalid_source"], invalid)
        self.assertIn("syntax error", repair["parser_feedback"])
        self.assertEqual(next_batch["current_policy"], UPDATED.strip())

        with patch.object(unified_policy, "call_model", return_value=invalid) as model:
            with self.assertRaisesRegex(ValueError, "syntax error"):
                unified_policy.build_policy(*options, initial_source=PARENT)
        self.assertEqual(model.call_count, 4)

    def test_iterative_uses_latest_error_until_third_repair_succeeds(self):
        syntax = "def classify(prompt):\n    return (False]"
        runtime = "def classify(prompt):\n    return 1 / 0"
        score = "def classify(prompt):\n    return None"
        options = (
            self._rows(2), "Iterative policy update", "Boolean", 2,
            "http://unused", "model", 1.0, lambda _: None,
        )
        with patch.object(
            unified_policy, "call_model", side_effect=[syntax, runtime, score, UPDATED],
        ) as model:
            source, stats = unified_policy.build_policy(*options, initial_source=PARENT)
        self.assertEqual(source, UPDATED.strip())
        self.assertEqual(stats, {"training_batches": 1, "model_calls": 4})
        feedback = [
            json.loads(call.args[2][-1]["content"]) for call in model.call_args_list[1:]
        ]
        self.assertEqual([request["invalid_source"] for request in feedback], [syntax, runtime, score])
        self.assertIn("syntax error", feedback[0]["parser_feedback"])
        self.assertIn("ZeroDivisionError", feedback[1]["parser_feedback"])
        self.assertIn("must return a bool", feedback[2]["parser_feedback"])

    def test_iterative_retries_truncated_output_once_with_shorter_target(self):
        def response(source, reason):
            return io.BytesIO(json.dumps({
                "choices": [{"message": {"content": source}, "finish_reason": reason}],
            }).encode())

        options = (
            self._rows(2), "Iterative policy update", "Boolean", 2,
            "http://unused/v1", "model", 1.0, lambda _: None,
        )
        with patch.object(unified_policy, "urlopen", side_effect=[
            response(PARENT, "length"), response(UPDATED, "stop"),
        ]) as urlopen:
            source, stats = unified_policy.build_policy(*options, initial_source=PARENT)
        self.assertEqual(source, UPDATED.strip())
        self.assertEqual(stats, {"training_batches": 1, "model_calls": 2})
        original, retry = [json.loads(call.args[0].data) for call in urlopen.call_args_list]
        self.assertGreater(original["max_tokens"], 4096)
        self.assertEqual(retry["max_tokens"], original["max_tokens"])
        self.assertEqual(retry["messages"][1], original["messages"][1])
        self.assertIn("under 60 lines", retry["messages"][0]["content"])

        with patch.object(unified_policy, "urlopen", side_effect=[
            response(PARENT, "length"), response(UPDATED, "length"),
        ]) as urlopen:
            with self.assertRaisesRegex(RuntimeError, "output limit"):
                unified_policy.build_policy(*options, initial_source=PARENT)
        self.assertEqual(urlopen.call_count, 2)

    def test_iterative_repairs_runtime_regex_error_once(self):
        invalid = (
            "import re\ndef classify(prompt):\n"
            "    if not prompt:\n        return False\n"
            "    return bool(re.search('example)', prompt))"
        )
        options = (
            self._rows(2), "Iterative policy update", "Boolean", 2,
            "http://unused", "model", 1.0, lambda _: None,
        )
        with patch.object(unified_policy, "call_model", side_effect=[invalid, UPDATED]) as model:
            source, stats = unified_policy.build_policy(*options, initial_source=PARENT)
        self.assertEqual(source, UPDATED.strip())
        self.assertEqual(stats["model_calls"], 2)
        repair = json.loads(model.call_args.args[2][-1]["content"])
        regex_error = r"re\.(error|PatternError): unbalanced parenthesis"
        self.assertRegex(repair["parser_feedback"], regex_error)

        with patch.object(unified_policy, "call_model", return_value=invalid) as model:
            with self.assertRaisesRegex(ValueError, regex_error):
                unified_policy.build_policy(*options, initial_source=PARENT)
        self.assertEqual(model.call_count, 4)

    def test_smoke_execution_rejects_nonclassifier_import(self):
        source = "import os\ndef classify(prompt):\n    return False"
        with self.assertRaisesRegex(ValueError, "permits only public math and re helpers"):
            unified_policy.smoke_policy(source, "Boolean")

    def test_smoke_execution_caps_worker_diagnostics(self):
        def failed_worker(*args, stdout, stderr, **kwargs):
            self.assertEqual(stderr, policy_smoke.subprocess.DEVNULL)
            stdout.write(b"x" * policy_smoke.MAX_DIAGNOSTIC_BYTES + b"omitted")
            return policy_smoke.subprocess.CompletedProcess(args, 1)

        with patch.object(policy_smoke.subprocess, "run", side_effect=failed_worker):
            with self.assertRaises(ValueError) as error:
                policy_smoke.smoke_policy(PARENT, "Boolean")
        self.assertTrue(str(error.exception).endswith("x" * policy_smoke.MAX_DIAGNOSTIC_BYTES))

    def test_policy_scoring_scales_worker_timeout_with_a_cap(self):
        def timed_out_worker(*args, timeout, **kwargs):
            raise subprocess.TimeoutExpired(args, timeout)

        with patch.object(policy_smoke.subprocess, "run", side_effect=timed_out_worker) as worker:
            for rows, expected in ((16, 5), (7016, 14.032), (10724, 20)):
                with self.subTest(rows=rows):
                    with self.assertRaisesRegex(ValueError, "timed out") as error:
                        policy_smoke.score_policy(PARENT, ["prompt"] * rows)
                    self.assertEqual(error.exception.__cause__.timeout, expected)
                    self.assertEqual(worker.call_args.kwargs["timeout"], expected)
            with self.assertRaisesRegex(ValueError, "timed out"):
                policy_smoke.smoke_policy(PARENT, "Boolean")
            self.assertEqual(worker.call_args.kwargs["timeout"], 5)

    def test_iterative_repairs_invalid_scores(self):
        valid = "def classify(prompt):\n    return 0.25"
        options = (
            self._rows(2), "Iterative policy update", "Confidence (0–1)", 2,
            "http://unused", "model", 1.0, lambda _: None,
        )
        for expression in ("'invalid'", "float('nan')", "float('inf')", "1.1"):
            with self.subTest(expression=expression):
                invalid = f"def classify(prompt):\n    return {expression}"
                with patch.object(unified_policy, "call_model", side_effect=[invalid, valid]) as model:
                    source, stats = unified_policy.build_policy(*options)
                self.assertEqual(source, valid)
                self.assertEqual(stats["model_calls"], 2)
                feedback = json.loads(model.call_args.args[2][-1]["content"])["parser_feedback"]
                self.assertIn("must return a finite number between 0 and 1", feedback)

        with self.assertRaisesRegex(ValueError, "must return a bool"):
            policy_smoke.smoke_policy(valid, "Boolean")

    def test_smoke_execution_accepts_string_partition(self):
        source = (
            "def classify(prompt):\n"
            "    return bool(prompt.partition(' ')[1] or prompt.rpartition(' ')[1])"
        )
        policy_smoke.smoke_policy(source, "Boolean")


if __name__ == "__main__":
    unittest.main()
