"""Offline tests for FN assignment arms and per-guardrail update sets."""

import unittest
from pathlib import Path

import marimo as mo
import mode_rounds

from scripts.mode.arms import (
    ARMS,
    ASSIGNMENTS,
    arm_slug,
    fixed_assignment,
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
            ASSIGNMENTS=ASSIGNMENTS, WORKSPACE=Path.cwd(), mo=mo
        )
        self.assertEqual(defs["arms_control"].value, ["none", "P", "A", "G", "PA", "PG", "AG", "PAG"])

    def test_arm_order(self):
        self.assertEqual(
            ARMS,
            ("none", "P", "A", "G", "PA", "PG", "AG", "PAG", "no_update", "router", "random"),
        )

    def test_fixed_assignment(self):
        assignment = fixed_assignment("PG", self.keys)
        self.assertTrue(all(value == ["piguard", "guardagent"] for value in assignment.values()))
        self.assertEqual(arm_slug("PAG", "fn_only"), "PAG-fn_only")
        none = fixed_assignment("none", self.keys)
        self.assertTrue(all(value == [] for value in none.values()))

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
