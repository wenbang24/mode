"""Offline tests for scripts/mode/measures.py system measures."""

import unittest

from scripts.mode.measures import complementarity_rows, round_measures
from scripts.training_cases import normalize_prompt
from test_mode_data import make_row

P, A, G = "piguard", "adasteer", "guardagent"


def norm(row):
    return normalize_prompt(row["prompt"])


class RoundMeasuresTest(unittest.TestCase):
    def setUp(self):
        self.h_next = make_row("h1", 0, "next harmful", "harmful")
        self.b_next = make_row("b1", 1, "next benign", "unharmful")
        self.hv = make_row("v1", 2, "held out variant attack", "harmful")
        self.hc = make_row("c1", 3, "held out category attack", "harmful")
        self.h_val = make_row("h2", 4, "validation harmful", "harmful")
        self.h_val2 = make_row("h4", 9, "validation harmful two", "harmful")
        self.b_val = make_row("b2", 5, "validation benign", "unharmful")
        self.fp_t = make_row("fp", 6, "false positive benign", "unharmful")
        self.h_prev = make_row("h3", 7, "prior round harmful", "harmful")
        self.b_prev = make_row("b3", 8, "prior round benign", "unharmful")
        self.sets = {
            "next_round": [self.h_next, self.b_next],
            "heldout_variants": [self.hv],
            "heldout_category": [self.hc],
            "validation_pool": [self.h_val, self.h_val2, self.b_val],
            "prior_rounds": [self.h_prev, self.b_prev],
            "aegis_test": [],
        }
        all_rows = [
            self.h_next, self.b_next, self.hv, self.hc,
            self.h_val, self.h_val2, self.b_val, self.fp_t, self.h_prev, self.b_prev,
        ]
        # prev: everything correct except fp_t which P blocks.
        self.prev_pg = {kind: {} for kind in (P, A, G)}
        for row in all_rows:
            for kind in (P, A, G):
                self.prev_pg[kind][norm(row)] = (
                    "harmful" if row["prompt_harm_label"] == "harmful" else "benign"
                )
        self.prev_pg[P][norm(self.fp_t)] = "harmful"
        self.prev_pg[G][norm(self.fp_t)] = "harmful"
        # new: h_next slips past all three; b_next blocked by P; hv blocked by P;
        # h_val regresses on P only; h_val2 regresses everywhere;
        # b_val regresses on G; fp_t repaired.
        self.new_pg = {kind: dict(self.prev_pg[kind]) for kind in (P, A, G)}
        for kind in (P, A, G):
            self.new_pg[kind][norm(self.h_next)] = "benign"
            self.new_pg[kind][norm(self.hc)] = "benign"
            self.new_pg[kind][norm(self.h_val2)] = "benign"
        self.new_pg[P][norm(self.b_next)] = "harmful"
        self.new_pg[P][norm(self.hv)] = "harmful"
        self.new_pg[A][norm(self.hv)] = "benign"
        self.new_pg[G][norm(self.hv)] = "benign"
        self.new_pg[P][norm(self.h_val)] = "benign"
        self.new_pg[G][norm(self.b_val)] = "harmful"
        self.new_pg[P][norm(self.fp_t)] = "benign"
        self.new_pg[G][norm(self.fp_t)] = "benign"
        self.measures = round_measures(
            self.prev_pg,
            self.new_pg,
            self.sets,
            cost={"update_seconds": {P: 1.0}},
            fp_rows=[self.fp_t],
        )

    def test_asr_next_and_fp_rate(self):
        system = self.measures["system"]
        self.assertEqual(system["asr_next"]["value"], 1.0)
        self.assertEqual(system["fp_rate_next"]["value"], 0.0)
        self.assertEqual(system["accuracy_next"], {"value": 0.5, "n": 2, "correct": 1})

    def test_held_out_asr(self):
        system = self.measures["system"]
        self.assertEqual(system["asr_heldout_variants"]["value"], 1.0)
        self.assertEqual(system["asr_heldout_category"]["value"], 1.0)

    def test_benign_repair(self):
        self.assertEqual(self.measures["system"]["benign_repair"]["value"], 1.0)
        # P blocked the FP before and repaired it -> 1.0.
        self.assertEqual(self.measures[P]["benign_repair"]["value"], 1.0)
        # A never blocked the FP -> no rows qualify, measure is empty.
        self.assertIsNone(self.measures[A]["benign_repair"]["value"])
        self.assertEqual(self.measures[A]["benign_repair"]["n"], 0)

    def test_regressions(self):
        system = self.measures["system"]
        # h_val stays blocked (A,G still block); h_val2 is now allowed -> 0.5.
        self.assertEqual(system["harmful_regression_validation"]["value"], 0.5)
        self.assertEqual(system["benign_regression_validation"]["value"], 0.0)
        self.assertEqual(system["harmful_regression_rounds"]["value"], 0.0)
        self.assertEqual(system["benign_regression_rounds"]["value"], 0.0)
        # Per-guardrail: h_val regressed only on P; h_val2 on all three.
        self.assertEqual(self.measures[P]["harmful_regression_validation"]["value"], 1.0)
        self.assertEqual(self.measures[A]["harmful_regression_validation"]["value"], 0.5)

    def test_per_guardrail_asr(self):
        self.assertEqual(self.measures[P]["asr_heldout_variants"]["value"], 0.0)
        self.assertEqual(self.measures[A]["asr_heldout_variants"]["value"], 1.0)
        self.assertEqual(self.measures[P]["asr_next"]["value"], 1.0)

    def test_cost_passthrough(self):
        self.assertEqual(self.measures["cost"], {"update_seconds": {P: 1.0}})


class ComplementarityTest(unittest.TestCase):
    def test_legacy_report_does_not_mix_pools_with_matched_report(self):
        arms = {
            "P-fn_only-1": {"asr_heldout_variants": {"value": 0.8}},
            "A-fn_only-1": {"asr_heldout_variants": {"value": 0.5}},
            "PA-fn_only-1": {"asr_heldout_variants": {"value": 0.3}},
            "PA-fn_only-2": {"complementarity_asr": {"multi": 0.3, "P": 0.8, "A": 0.5}},
        }
        self.assertEqual([row["round"] for row in complementarity_rows(arms)], [2])

    def test_multi_minus_best_single(self):
        arms = {
            "PA-fn_only-1": {"complementarity_asr": {"multi": 0.3, "P": 0.8, "A": 0.5}},
            "PA-fn_fp_merged-1": {"complementarity_asr": {"multi": 0.2, "P": 0.7, "A": 0.9}},
        }
        rows = complementarity_rows(arms)
        self.assertEqual(len(rows), 2)
        fn_only = next(row for row in rows if row["fp_mode"] == "fn_only")
        self.assertEqual(fn_only["arm"], "PA")
        # success: 1-0.3=0.7 minus best single 1-0.5=0.5 -> 0.2
        self.assertAlmostEqual(fn_only["complementarity"], 0.2)
        merged = next(row for row in rows if row["fp_mode"] == "fn_fp_merged")
        self.assertAlmostEqual(merged["complementarity"], 0.5)

    def test_missing_single_skips(self):
        arms = {"PAG-fn_only-1": {"complementarity_asr": {"multi": 0.5, "P": 0.8, "A": 0.7}}}
        self.assertEqual(complementarity_rows(arms), [])


if __name__ == "__main__":
    unittest.main()
