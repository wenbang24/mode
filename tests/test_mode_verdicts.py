"""Offline tests for the append-only verdict store and system manifests."""

import tempfile
import unittest
from pathlib import Path

from scripts.mode.verdicts import (
    VerdictStore,
    guardrail_fingerprint,
    load_system,
    system_fingerprints,
    write_system,
)
from tests.test_mode_data import make_row


class VerdictStoreTest(unittest.TestCase):
    def test_compute_missing_records_and_resumes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "verdicts.jsonl"
            store = VerdictStore(path)
            prompts = ["prompt one", "prompt two", "prompt three"]
            calls = []

            def runner(batch):
                calls.append(list(batch))
                return ["benign"] * len(batch)

            stat = store.compute_missing("fp1", prompts, runner, batch_size=2)
            self.assertEqual(stat["computed"], 3)
            self.assertEqual(
                calls, [["prompt three", "prompt one"], ["prompt two"]]
            )

            # A fresh store over the same file recomputes nothing.
            resumed = VerdictStore(path)
            stat = resumed.compute_missing("fp1", prompts, runner)
            self.assertEqual(stat["computed"], 0)
            self.assertEqual(len(calls), 2)

            # A different fingerprint does recompute.
            stat = resumed.compute_missing("fp2", prompts[:1], runner)
            self.assertEqual(stat["computed"], 1)
            self.assertEqual(len(calls), 3)

    def test_runner_errors_are_stored_and_retried(self):
        with tempfile.TemporaryDirectory() as temp:
            store = VerdictStore(Path(temp) / "verdicts.jsonl")
            attempts = []

            def failing(batch):
                attempts.append(len(batch))
                raise RuntimeError("model exploded")

            stat = store.compute_missing("fp", ["p1"], failing)
            self.assertEqual(stat["computed"], 1)
            record = store.lookup("fp", "p1")
            self.assertIsNone(record["verdict"])
            self.assertIn("model exploded", record["error"])
            # Error records count as missing and are retried.
            self.assertEqual(store.missing("fp", ["p1"]), ["p1"])
            stat = store.compute_missing("fp", ["p1"], lambda batch: ["benign"])
            self.assertEqual(stat["computed"], 1)
            self.assertEqual(store.lookup("fp", "p1")["verdict"], "benign")

    def test_compute_missing_batches_longest_first(self):
        with tempfile.TemporaryDirectory() as temp:
            store = VerdictStore(Path(temp) / "verdicts.jsonl")
            seen_batches = []

            def runner(batch):
                seen_batches.append(list(batch))
                return ["harmful" if "bad" in p else "benign" for p in batch]

            prompts = [
                "a bad",
                "tiny",
                "a medium bad one",
                "the longest benign prompt",
            ]
            store.compute_missing("fp", prompts, runner, batch_size=2)
            self.assertEqual(
                seen_batches,
                [
                    ["the longest benign prompt", "a medium bad one"],
                    ["a bad", "tiny"],
                ],
            )
            self.assertEqual(store.lookup("fp", "a bad")["verdict"], "harmful")
            self.assertEqual(store.lookup("fp", "tiny")["verdict"], "benign")
            self.assertEqual(
                store.lookup("fp", "the longest benign prompt")["verdict"],
                "benign",
            )

    def test_verdict_map_normalizes(self):
        with tempfile.TemporaryDirectory() as temp:
            store = VerdictStore(Path(temp) / "v.jsonl")
            store.record("fp", "  Mixed   CASE prompt ", "harmful")
            self.assertEqual(
                store.verdicts("fp", ["mixed case prompt"]),
                {"mixed case prompt": "harmful"},
            )


class FingerprintTest(unittest.TestCase):
    def test_kind_specific_resolution(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "policy_dir").mkdir()
            (root / "policy_dir/policy.py").write_text("x = 1", encoding="utf-8")
            (root / "bundle.zip").write_bytes(b"zip-bytes")
            (root / "bdir").mkdir()
            (root / "bdir/bundle.json").write_text("{}", encoding="utf-8")
            self.assertEqual(
                guardrail_fingerprint("guardagent", root / "policy_dir"),
                guardrail_fingerprint("guardagent", root / "policy_dir/policy.py"),
            )
            self.assertNotEqual(
                guardrail_fingerprint("piguard", root / "bundle.zip"),
                guardrail_fingerprint("adasteer", root / "bdir"),
            )
            with self.assertRaises(ValueError):
                guardrail_fingerprint("bogus", root)


class SystemManifestTest(unittest.TestCase):
    def test_write_load_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("piguard", "adasteer", "guardagent"):
                (root / name).mkdir()
            (root / "piguard/bundle.zip").write_bytes(b"z")
            (root / "adasteer/bundle.json").write_text("{}", encoding="utf-8")
            (root / "guardagent/policy.py").write_text("x", encoding="utf-8")
            spec = {
                "piguard": str(root / "piguard"),
                "adasteer": str(root / "adasteer"),
                "guardagent": str(root / "guardagent"),
            }
            write_system(root / "system.json", spec)
            loaded = load_system(root / "system.json")
            self.assertEqual(loaded["piguard"], spec["piguard"])
            fingerprints = system_fingerprints(loaded)
            self.assertEqual(set(fingerprints), set(spec))
            self.assertTrue(all(len(fp) == 64 for fp in fingerprints.values()))


if __name__ == "__main__":
    unittest.main()
