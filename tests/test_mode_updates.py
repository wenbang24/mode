"""Offline tests for the content-addressed update cache."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.mode.rounds import plan_updates, updates_step
from scripts.mode.updates import run_cached_update, update_key
from tests.test_mode_data import make_row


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
    def test_opt_in_preserves_interrupted_staging_for_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            def interrupt(staging):
                (staging / "batch.json").write_text("accepted")
                raise KeyboardInterrupt

            args = (root, "guardagent", "fp-parent", rows(), {})
            with self.assertRaises(KeyboardInterrupt):
                run_cached_update(*args, interrupt, resume=True)

            def finish(staging):
                self.assertEqual((staging / "batch.json").read_text(), "accepted")
                return {"artifact": "batch.json"}

            result = run_cached_update(*args, finish, resume=True)
            self.assertTrue((Path(result["dir"]) / "batch.json").exists())

    def test_adasteer_cache_distinguishes_false_block_from_replay(self):
        miss, benign = rows()
        misses = {miss["prompt"]: ["adasteer"]}
        split = {"fn_update_rows": {miss["prompt"]: [miss]}}
        verdicts = {"adasteer": {benign["prompt"]: "benign"}}
        mode = "fn_fp_merged"
        fixed = plan_updates(misses, split, [], verdicts, [benign], [], [], mode)
        routed = plan_updates(
            misses, split, [{"row": benign, "blocking": ["adasteer"]}],
            verdicts, [benign], [], [], mode,
        )
        self.assertEqual(fixed["adasteer"]["train_rows"], routed["adasteer"]["train_rows"])
        self.assertEqual(fixed["adasteer"]["replay_rows"], [benign])
        self.assertEqual(routed["adasteer"]["fp_rows"], [benign])

        def update(_parent, plan, staging):
            name = "with-benign-fit" if plan["fp_rows"] else "without-benign-fit"
            (staging / name).touch()
            return {"artifact": name}

        with tempfile.TemporaryDirectory() as temp, patch(
            "scripts.mode.rounds.guardrail_fingerprint", return_value="same-parent"
        ):
            root = Path(temp)
            system = {"piguard": "P", "adasteer": "A", "guardagent": "G"}
            results = [
                updates_step(
                    root / arm, system, plan, root / "updates", {"adasteer": update},
                    fp_mode=mode, progress=None,
                )["system"]["adasteer"]
                for arm, plan in (("fixed", fixed), ("routed", routed), ("routed-again", routed))
            ]
        self.assertEqual([Path(result).name for result in results],
                         ["without-benign-fit", "with-benign-fit", "with-benign-fit"])
        self.assertEqual(results[1], results[2])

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
