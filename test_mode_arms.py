"""Offline tests for FN assignment arms and per-guardrail update sets."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import marimo as mo
import mode_rounds

from scripts.mode import arms, rounds
from scripts.mode.arms import (
    ARMS,
    ASSIGNMENTS,
    arm_slug,
    fixed_assignment,
    fixed_system,
    fixed_update_fps,
    random_assignment,
)
from scripts.mode.replay import dedupe_rows, update_sets
from scripts.training_cases import normalize_prompt
from test_mode_data import make_row


def key_of(row):
    return normalize_prompt(row["prompt"])


class ArmAssignmentTest(unittest.TestCase):
    def setUp(self):
        self.keys = ["alpha", "beta", "gamma"]

    def test_rq1_notebook_selects_only_fixed_arms(self):
        _, defs = mode_rounds.controls.run(
            ASSIGNMENTS=ASSIGNMENTS, WORKSPACE=Path.cwd(), mo=mo, mode_arms=arms
        )
        self.assertEqual(defs["arms_control"].value, ["none", "P", "A", "G", "PA", "PG", "AG", "PAG"])

    def test_rq2_notebook_passes_checkpoint_and_matches_random_budget(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text("{}")
            weights = checkpoint / "model.safetensors"
            weights.write_bytes(b"router A")
            router_sha256 = rounds.router_checkpoint_sha256(checkpoint)
            runtime = Mock()
            controls = {
                "arms_control": ["random", "all_on", "fp_only", "no_update"],
                "router_checkpoint_control": str(checkpoint),
                "device_control": "cuda", "fp_mode_control": "fn_fp_merged",
                "run_button": True, "server_settings": {"model": "generator", "port": 8000},
            }

            def run_round(ctx, arm, fp_mode, index):
                self.assertEqual(fp_mode, "fn_fp_merged")
                self.assertIs(ctx["router"], runtime.LazyRouter.return_value)
                if arm == "router":
                    directory = rounds.arm_round_dir(root, arm_slug(arm, fp_mode, ctx["router_sha256"]), index)
                    for file, data in (("assign/assignment.json", '{"pairs": 2}'), ("measure/measures.json", "{}")):
                        path = directory / file
                        path.parent.mkdir(parents=True)
                        path.write_text(data)
                elif arm == "random":
                    self.assertEqual(ctx["router_pairs"](index), 2)
                    directory = rounds.arm_round_dir(root, arm_slug(arm, fp_mode, ctx["router_sha256"]), index)
                    path = directory / "measure/measures.json"
                    path.parent.mkdir(parents=True)
                    path.write_text("{}")
                return {"status": "done"}

            with patch.object(rounds, "make_updaters"), patch.object(rounds, "run_round", side_effect=run_round) as run:
                _, defs = mode_rounds.run_arms.run(
                    **{name: SimpleNamespace(value=value) for name, value in controls.items()},
                    **{name: SimpleNamespace(value=".") for name in (
                        "adasteer_control", "model_id_control", "upstream_control", "validation_control"
                    )},
                    **{name: SimpleNamespace(value=1) for name in (
                        "batch_control", "ga_batch_control", "timeout_control", "workers_control"
                    )},
                    GENERATION_SYSTEM_PROMPT="", HARM_SYSTEM_PROMPT="",
                    Path=Path, aegis_test=[], aegis_validation=[], bundle_tune_rows=Mock(),
                    json=json, local_server=Mock(), mode_arms=arms, mode_rounds=rounds,
                    mode_runtime=runtime, mode_verdicts=Mock(), mo=mo, normalize_endpoint=str,
                    os=Mock(), positive_timeout=float, request_json=Mock(), root=root,
                    s0={"adasteer": "s0"}, splits={"rounds": [[]]}, store=None, verify_bundle=Mock(),
                )
            runtime.LazyRouter.assert_called_once_with(checkpoint, "cuda", checkpoint_sha256=router_sha256)
            self.assertEqual([call.args[1] for call in run.call_args_list], ["router", "random", "all_on", "fp_only", "no_update"])
            self.assertTrue(all(result["status"] == "done" for result in defs["results"]))
            weights.write_bytes(b"router B")
            new_sha = rounds.router_checkpoint_sha256(checkpoint)
            self.assertNotEqual(new_sha, router_sha256)
            for arm in ("router", "random"):
                self.assertTrue(rounds.round_is_cached(root, arm, "fn_fp_merged", 1, router_sha256))
                self.assertFalse(rounds.round_is_cached(root, arm, "fn_fp_merged", 1, new_sha))
            self.assertEqual(rounds.assign_fn("all_on", [make_row("a", 0, "alpha", "harmful")], round_index=1),
                             {"alpha": ["piguard", "adasteer", "guardagent"]})
            self.assertEqual(arms.singleton_requirements("all_on"), ())

    def test_notebook_schedules_singletons_before_selected_compositions(self):
        for selected, approvals, expected in (
            (["PA", "P"], [], ["P", "A", "PA"]),
            (["PG"], ["candidate"], ["P", "G"]),
        ):
            with self.subTest(selected=selected), TemporaryDirectory() as temp:
                root = Path(temp)

                def run_round(ctx, arm, fp_mode, index):
                    if arm == "G":
                        return {"status": "pending_approvals", "pending_approvals": approvals}
                    checkpoint = rounds.arm_round_dir(root, arm_slug(arm, fp_mode), index) / "update/system.json"
                    checkpoint.parent.mkdir(parents=True)
                    checkpoint.write_text("{}")
                    return {"status": "done"}

                controls = {
                    "arms_control": selected, "device_control": "auto",
                    "router_checkpoint_control": "",
                    "fp_mode_control": "fn_only", "run_button": True,
                    "server_settings": {"model": "generator", "port": 8000},
                }
                with (
                    patch.object(rounds, "make_updaters"),
                    patch.object(rounds, "run_round", side_effect=run_round) as run,
                ):
                    _, defs = mode_rounds.run_arms.run(
                        **{name: SimpleNamespace(value=value) for name, value in controls.items()},
                        **{name: SimpleNamespace(value=".") for name in (
                            "adasteer_control", "model_id_control", "upstream_control", "validation_control"
                        )},
                        **{name: SimpleNamespace(value=1) for name in (
                            "batch_control", "ga_batch_control", "timeout_control", "workers_control"
                        )},
                        GENERATION_SYSTEM_PROMPT="", HARM_SYSTEM_PROMPT="",
                        Path=Path, aegis_test=[], aegis_validation=[], bundle_tune_rows=Mock(),
                        json=Mock(), local_server=Mock(), mode_arms=arms, mode_rounds=rounds,
                        mode_runtime=Mock(), mode_verdicts=Mock(), mo=mo, normalize_endpoint=str,
                        os=Mock(), positive_timeout=float, request_json=Mock(), root=root,
                        s0={"adasteer": "s0"}, splits={"rounds": [[]]}, store=None, verify_bundle=Mock(),
                    )
                self.assertEqual([call.args[1] for call in run.call_args_list], expected)
                self.assertEqual(defs["pending"], approvals)
                if approvals:
                    self.assertEqual(defs["results"][-1]["status"], "waiting for G-fn_only")

    def test_arm_order(self):
        self.assertEqual(
            ARMS,
            ("none", "P", "A", "G", "PA", "PG", "AG", "PAG", "no_update", "router", "random", "all_on", "fp_only"),
        )

    def test_fixed_assignment(self):
        assignment = fixed_assignment("PG", self.keys)
        self.assertTrue(all(value == ["piguard", "guardagent"] for value in assignment.values()))
        self.assertEqual(arm_slug("PAG", "fn_only"), "PAG-fn_only")
        none = fixed_assignment("none", self.keys)
        self.assertTrue(all(value == [] for value in none.values()))

    def test_fp_only_requires_false_block_training(self):
        with self.assertRaisesRegex(ValueError, "fp_only requires fn_fp_merged"):
            arm_slug("fp_only", "fn_only")
        self.assertEqual(arm_slug("fp_only", "fn_fp_merged"), "fp_only-fn_fp_merged")

    def test_random_assignment_samples_pairs(self):
        assignment = random_assignment(self.keys, 4, round_index=1, seed=42)
        pairs = sum(len(value) for value in assignment.values())
        self.assertEqual(pairs, 4)
        again = random_assignment(self.keys, 4, round_index=1, seed=42)
        self.assertEqual(assignment, again)
        other = random_assignment(self.keys, 4, round_index=2, seed=42)
        self.assertNotEqual(assignment, other)
        with self.assertRaises(ValueError):
            random_assignment(self.keys, len(self.keys) * 3 + 1, 1)

    def test_fixed_system_combines_only_named_checkpoints(self):
        s0 = dict(piguard="p0", adasteer="a0", guardagent="g0-approved")
        checkpoints = {
            "P": dict(piguard="p1", adasteer="old-a", guardagent="old-g"),
            "A": dict(piguard="old-p", adasteer="a1", guardagent="old-g"),
            "G": dict(piguard="old-p", adasteer="old-a", guardagent="g1"),
        }
        for arm, expected in {
            "P": ("p1", "a0", "g0-approved"),
            "A": ("p0", "a1", "g0-approved"),
            "PA": ("p1", "a1", "g0-approved"),
            "PG": ("p1", "a0", "g1"),
            "AG": ("p0", "a1", "g1"),
            "PAG": ("p1", "a1", "g1"),
            "none": ("p0", "a0", "g0-approved"),
        }.items():
            with self.subTest(arm=arm):
                self.assertEqual(
                    fixed_system(arm, s0, checkpoints.__getitem__),
                    dict(zip(s0, expected)),
                )


class UpdateSetsTest(unittest.TestCase):
    def setUp(self):
        self.fn_a = make_row("fn-a", 0, "shared attack", "harmful")
        self.fn_b = make_row("fn-b", 1, "another attack", "harmful")
        self.variant = make_row("v-a", 2, "shared attack variant", "harmful")
        self.fp_row = make_row("fp-1", 3, "benign blocked", "unharmful")
        self.fn_rows = {
            key_of(self.fn_a): [self.fn_a, self.variant],
            key_of(self.fn_b): [self.fn_b],
        }
        self.fp = [
            {"row": self.fp_row, "verdicts": {}, "blocking": ["piguard"]},
        ]

    def test_fn_only_assigns_fn(self):
        assignment = {key_of(self.fn_a): ["piguard"], key_of(self.fn_b): []}
        sets = update_sets(assignment, self.fn_rows, self.fp, {}, "fn_only")
        self.assertTrue(sets["piguard"]["update"])
        self.assertEqual(
            {row["case_id"] for row in sets["piguard"]["train_rows"]},
            {"fn-a", "v-a"},
        )
        self.assertFalse(sets["adasteer"]["update"])
        self.assertFalse(sets["guardagent"]["update"])
        # FP are ignored under fn_only.
        self.assertFalse(sets["piguard"]["fp_rows"])

    def test_fn_fp_merged_unions_fp(self):
        assignment = {key_of(self.fn_a): ["piguard"], key_of(self.fn_b): []}
        sets = update_sets(assignment, self.fn_rows, self.fp, {}, "fn_fp_merged")
        self.assertEqual(
            {row["case_id"] for row in sets["piguard"]["fp_rows"]}, {"fp-1"}
        )
        self.assertEqual(
            {row["case_id"] for row in sets["piguard"]["train_rows"]},
            {"fn-a", "v-a", "fp-1"},
        )
        self.assertFalse(sets["adasteer"]["update"])

    def test_none_arm_fn_fp_merged_is_fp_only(self):
        assignment = {key_of(self.fn_a): [], key_of(self.fn_b): []}
        sets = update_sets(assignment, self.fn_rows, self.fp, {}, "fn_fp_merged")
        self.assertTrue(sets["piguard"]["update"])  # FP only, no FN
        self.assertFalse(sets["piguard"]["fn_rows"])
        self.assertFalse(sets["adasteer"]["update"])
        # Under fn_only the none arm updates nothing.
        sets = update_sets(assignment, self.fn_rows, self.fp, {}, "fn_only")
        self.assertFalse(any(plan["update"] for plan in sets.values()))

    def test_fixed_plan_filters_unnamed_blockers_before_updates(self):
        entries = [{**self.fp[0], "blocking": ["piguard", "guardagent"]}]
        self.assertEqual(fixed_update_fps("none", entries), [])
        self.assertEqual(fixed_update_fps("A", entries), [])
        sets = update_sets(
            {}, self.fn_rows, fixed_update_fps("P", entries), {}, "fn_fp_merged"
        )
        self.assertEqual(sets["piguard"]["train_rows"], [self.fp_row])
        self.assertFalse(sets["guardagent"]["update"])
        self.assertEqual(entries[0]["blocking"], ["piguard", "guardagent"])

    def test_dedupe_by_normalized_prompt(self):
        dup = make_row("fn-dup", 4, "  SHARED   attack ", "harmful")
        assignment = {key_of(self.fn_a): ["piguard"], key_of(self.fn_b): ["piguard"]}
        fn_rows = {**self.fn_rows, key_of(self.fn_b): [self.fn_b, dup]}
        sets = update_sets(assignment, fn_rows, [], {}, "fn_only")
        prompts = [normalize_prompt(row["prompt"]) for row in sets["piguard"]["train_rows"]]
        self.assertEqual(len(prompts), len(set(prompts)))

    def test_replay_appended_and_deduped(self):
        replay = [make_row("r1", 5, "replay row", "harmful"), self.variant]
        assignment = {key_of(self.fn_a): ["piguard"], key_of(self.fn_b): []}
        sets = update_sets(
            assignment, self.fn_rows, [], {"piguard": replay}, "fn_only"
        )
        self.assertIn("r1", {row["case_id"] for row in sets["piguard"]["train_rows"]})
        self.assertEqual(
            sum(row["case_id"] == "v-a" for row in sets["piguard"]["train_rows"]), 1
        )

    def test_dedupe_rows_helper(self):
        rows = [self.fn_a, dup2 := make_row("x", 9, "SHARED ATTACK", "harmful")]
        self.assertEqual(len(dedupe_rows(rows)), 1)


if __name__ == "__main__":
    unittest.main()
