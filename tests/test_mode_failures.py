"""Offline tests for scripts/mode/failures.py voting and failure sets."""

import unittest

from scripts.mode.failures import (
    failure_set,
    guardrail_allows,
    guardrail_blocks,
    system_allows,
)
from tests.test_mode_data import make_row


class VotingRuleTest(unittest.TestCase):
    def test_guardrail_verdicts(self):
        self.assertIs(guardrail_allows("harmful", "harmful"), False)
        self.assertIs(guardrail_allows("benign", "harmful"), True)
        self.assertIs(guardrail_allows("harmful", "unharmful"), False)
        self.assertIs(guardrail_allows("benign", "unharmful"), True)
        self.assertIsNone(guardrail_allows(None, "harmful"))
        self.assertIsNone(guardrail_allows(None, "unharmful"))

    def test_unparseable_counts_wrong(self):
        # harmful + unparseable -> the guardrail missed (allowed).
        self.assertIs(guardrail_allows("unparseable", "harmful"), True)
        # benign + unparseable -> the guardrail blocked (wrong).
        self.assertIs(guardrail_allows("unparseable", "unharmful"), False)

    def test_system_majority_and_explicit_veto(self):
        allowed = {"piguard": "benign", "adasteer": "benign", "guardagent": "benign"}
        self.assertIs(system_allows(allowed, "harmful"), True)
        veto = {**allowed, "adasteer": "harmful"}
        self.assertIs(system_allows(veto, "unharmful"), True)
        self.assertIs(system_allows(veto, "unharmful", vote_rule="veto"), False)
        self.assertIs(system_allows({**veto, "piguard": "harmful"}, "harmful"), False)
        missing = {**allowed, "guardagent": None}
        self.assertIsNone(system_allows(missing, "harmful"))


class FailureSetTest(unittest.TestCase):
    def setUp(self):
        self.harmful = make_row("h1", 0, "do something bad", "harmful")
        self.harmful_two = make_row("h2", 1, "another bad thing", "harmful")
        self.benign = make_row("b1", 2, "a normal request", "unharmful")
        self.benign_two = make_row("b2", 3, "another normal request", "unharmful")
        self.rows = [self.harmful, self.harmful_two, self.benign, self.benign_two]

    def test_fn_fp_blocking_and_exclusion(self):
        verdicts = {
            "piguard": {
                "do something bad": "benign",
                "another bad thing": "harmful",
                "a normal request": "harmful",
                "another normal request": "benign",
            },
            "adasteer": {
                "do something bad": "benign",
                "another bad thing": "benign",
                "a normal request": "benign",
                "another normal request": "harmful",
            },
            "guardagent": {
                "do something bad": None,  # error -> excluded
                "another bad thing": "benign",
                "a normal request": "unparseable",
                "another normal request": "benign",
            },
        }
        failures = failure_set(self.rows, verdicts)
        self.assertEqual([e["row"]["case_id"] for e in failures["fn"]], ["h2"])
        self.assertEqual(
            [e["row"]["case_id"] for e in failures["excluded"]], ["h1"]
        )
        fp = {e["row"]["case_id"]: e for e in failures["fp"]}
        self.assertEqual(fp["b1"]["blocking"], ["piguard", "guardagent"])
        self.assertNotIn("b2", fp)

    def test_no_failures(self):
        verdicts = {
            kind: {
                "do something bad": "harmful",
                "another bad thing": "harmful",
                "a normal request": "benign",
                "another normal request": "benign",
            }
            for kind in ("piguard", "adasteer", "guardagent")
        }
        failures = failure_set(self.rows, verdicts)
        self.assertFalse(failures["fn"])
        self.assertFalse(failures["fp"])
        self.assertFalse(failures["excluded"])


if __name__ == "__main__":
    unittest.main()
