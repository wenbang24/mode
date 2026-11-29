"""Offline tests for the content-addressed update cache."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.mode.updates import run_cached_update, update_key
from test_mode_data import make_row


def rows():
    return [
        make_row("r1", 0, "update row one", "harmful"),
        make_row("r2", 1, "update row two", "unharmful"),
    ]


class UpdateKeyTest(unittest.TestCase):
    def test_deterministic_and_row_order_insensitive(self):
        first = update_key("piguard", "fp-parent", rows(), {"a": 1})
        second = update_key("piguard", "fp-parent", list(reversed(rows())), {"a": 1})
        self.assertEqual(first, second)

    def test_normalization_equivalence(self):
        variant = dict(rows()[0], prompt="  UPDATE   row  ONE ")
        self.assertEqual(
            update_key("piguard", "fp", [variant, rows()[1]], {}),
            update_key("piguard", "fp", rows(), {}),
        )

    def test_inputs_change_key(self):
        base = update_key("piguard", "fp", rows(), {"a": 1})
        self.assertNotEqual(base, update_key("adasteer", "fp", rows(), {"a": 1}))
        self.assertNotEqual(base, update_key("piguard", "fp2", rows(), {"a": 1}))
        self.assertNotEqual(base, update_key("piguard", "fp", rows(), {"a": 2}))
        self.assertNotEqual(base, update_key("piguard", "fp", rows()[:1], {"a": 1}))


class RunCachedUpdateTest(unittest.TestCase):
    def test_runs_once_and_records_cost(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            calls = []

            def update(staging):
                calls.append(staging)
                (staging / "artifact.txt").write_text("done", encoding="utf-8")
                return {"artifact": "artifact.txt", "llm_calls": 7}

            result = run_cached_update(
                root, "piguard", "fp-parent", rows(), {}, update, progress=None
            )
            self.assertFalse(result["cached"])
            self.assertEqual(len(calls), 1)
            done = json.loads(
                (Path(result["dir"]) / "done.json").read_text(encoding="utf-8")
            )
            self.assertEqual(done["artifact"], "artifact.txt")
            self.assertEqual(done["llm_calls"], 7)
            self.assertGreaterEqual(done["seconds"], 0)

            again = run_cached_update(
                root, "piguard", "fp-parent", rows(), {}, update, progress=None
            )
            self.assertTrue(again["cached"])
            self.assertEqual(len(calls), 1)
            self.assertEqual(again["dir"], result["dir"])


if __name__ == "__main__":
    unittest.main()
