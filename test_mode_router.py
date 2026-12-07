"""Offline tests for scripts/mode/router.py assignment rules and splits."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import marimo as mo
import mode_router as notebook

from scripts.mode import router, storage

from scripts.mode.router import (
    GUARDRAILS,
    label_folds,
    labels_from_self,
    labels_from_variants,
    label_token_ids,
    rotations,
    router_assignment,
    stratified_holdout,
)
from test_mode_data import make_row


class RepairLabelsTest(unittest.TestCase):
    def test_labeling_rejects_updates_from_another_eprime_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shared = root / "shared"
            shared.mkdir()
            attacked = {"prompt": "a variant that previously trained the guardrails"}
            previous = {"split": {"fn": {"update": [attacked], "held_out": []}}}
            current = {"split": {"fn": {"update": [], "held_out": [attacked]}}}
            split = shared / "eprime_split.json"
            storage.write_json(split, previous)
            old_provenance = router.eprime_provenance(split.read_bytes())
            storage.write_json(split, current)
            fingerprint = Mock(side_effect=RuntimeError("reached current split labeling"))
            values = {
                **notebook.imports.run(__file__=notebook.__file__)[1],
                "label_button": SimpleNamespace(value=True),
                "batch_control": SimpleNamespace(value=1),
                "fixed_mode_control": SimpleNamespace(value="variants"),
                "adasteer_control": SimpleNamespace(value=root),
                "device_control": SimpleNamespace(value="auto"),
                "model_id_control": SimpleNamespace(value=""),
                "mode_verdicts": SimpleNamespace(system_fingerprints=fingerprint),
                "router_dir": root, "root": root, "shared": shared,
                "s0": {}, "splits": {"eprime": [{"case_id": "fn", "prompt": "attack"}]},
                "store": Mock(),
            }
            manifest = root / "artifacts-variants.json"
            kwargs = {name: values[name] for name in notebook.label_rows.refs if name in values}
            for provenance in (None, old_provenance):
                with self.subTest(provenance=provenance):
                    storage.write_json(manifest, {"artifacts": {}, "provenance": provenance})
                    self.assertEqual(notebook.label_rows.run(**kwargs)[1]["counts"], {})
            fingerprint.assert_not_called()
            storage.write_json(manifest, {
                "artifacts": {}, "provenance": router.eprime_provenance(split.read_bytes()),
            })
            with self.assertRaisesRegex(RuntimeError, "reached current split labeling"):
                notebook.label_rows.run(**kwargs)

    def test_self_and_cross_fit_require_a_new_block(self):
        baseline = {"already blocked": "harmful", "miss": "benign"}
        updated = {"already blocked": "harmful", "miss": "harmful"}
        self.assertEqual(labels_from_self("already blocked", baseline, updated), 0)
        self.assertEqual(labels_from_self("miss", baseline, updated), 1)
        with self.assertRaises(ValueError):
            labels_from_self("miss", {}, updated)

    def test_variants_require_new_blocks_on_a_majority(self):
        prompts = ["a", "b", "c"]
        variants = [{"prompt": prompt} for prompt in prompts]
        updated = dict.fromkeys(prompts, "harmful")
        self.assertEqual(labels_from_variants(variants, {"a": "benign", "b": "harmful", "c": "harmful"}, updated), 0)
        self.assertEqual(labels_from_variants(variants, {"a": "benign", "b": "benign", "c": "harmful"}, updated), 1)

    def test_training_rejects_labels_without_majority_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data-cross_fit"
            data.mkdir()
            (data / "train.jsonl").touch()
            split = root / "eprime_split.json"
            storage.write_json(split, {"split": {}})
            download_base = Mock()
            for marker in (None, {**router.eprime_provenance(split.read_bytes()), "primary_vote": "veto"}):
                with self.subTest(marker=marker):
                    if marker:
                        storage.write_json(data / "provenance.json", marker)
                    _, result = notebook.train_router_cell.run(
                        Path=Path, device_control=SimpleNamespace(value="cpu"),
                        download_base=download_base, fixed_mode_control=SimpleNamespace(value="cross_fit"),
                        hf_cache_control=SimpleNamespace(value=root),
                        mode_router=router, mo=mo, router_dir=root, shared=root,
                        train_button=SimpleNamespace(value=True), write_json=storage.write_json,
                    )
                    self.assertEqual(result["summary"], {})
            download_base.assert_not_called()

    def test_training_rejects_majority_labels_from_another_eprime_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data-cross_fit"
            data.mkdir()
            (data / "train.jsonl").touch()
            split = root / "eprime_split.json"
            storage.write_json(split, {"split": {"old": {}}})
            marker = data / "provenance.json"
            storage.write_json(marker, router.eprime_provenance(split.read_bytes()))
            storage.write_json(split, {"split": {"current": {}}})
            download_base = Mock(side_effect=RuntimeError("reached training"))
            values = {
                **notebook.imports.run(__file__=notebook.__file__)[1],
                "device_control": SimpleNamespace(value="cpu"),
                "download_base": download_base,
                "fixed_mode_control": SimpleNamespace(value="cross_fit"),
                "hf_cache_control": SimpleNamespace(value=root),
                "router_dir": root, "shared": root,
                "train_button": SimpleNamespace(value=True),
            }
            kwargs = {name: values[name] for name in notebook.train_router_cell.refs if name in values}
            output, result = notebook.train_router_cell.run(**kwargs)
            self.assertEqual(result["summary"], {})
            self.assertIn("Rebuild the labels", output.text)
            status_kwargs = {
                "mo": mo, "counts": {"labeled": 308}, "labels_stale": result["labels_stale"],
                "fixed_mode_control": SimpleNamespace(value="cross_fit"),
                "mode_router": router, "router_dir": root, "shared": root,
            }
            status, _ = notebook.summary_table.run(**status_kwargs)
            self.assertIn("Saved labels are stale", status.text)
            self.assertNotIn("308", status.text)
            download_base.assert_not_called()
            storage.write_json(marker, router.eprime_provenance(split.read_bytes()))
            status, _ = notebook.summary_table.run(**status_kwargs)
            self.assertNotIn("Saved labels are stale", status.text)
            with self.assertRaisesRegex(RuntimeError, "reached training"):
                notebook.train_router_cell.run(**kwargs)


class RouterAssignmentTest(unittest.TestCase):
    def test_every_guardrail_at_or_above_half(self):
        probs = {"piguard": 0.5, "adasteer": 0.9, "guardagent": 0.1}
        self.assertEqual(router_assignment(probs), ["piguard", "adasteer"])

    def test_argmax_fallback(self):
        probs = {"piguard": 0.2, "adasteer": 0.49, "guardagent": 0.3}
        self.assertEqual(router_assignment(probs), ["adasteer"])

    def test_rejects_incomplete_probabilities(self):
        with self.assertRaises(ValueError):
            router_assignment({"piguard": 0.9})

    def test_rotations_cover_all_orders(self):
        orders = rotations(list(GUARDRAILS))
        self.assertEqual(len(orders), len(GUARDRAILS))
        self.assertTrue(all(sorted(order) == sorted(GUARDRAILS) for order in orders))
        self.assertEqual(len({tuple(order) for order in orders}), len(GUARDRAILS))


class LabelFoldsTest(unittest.TestCase):
    def test_stratified_deterministic_covering(self):
        rows = [
            make_row(f"r{i}", i, f"row {i}", "harmful" if i % 3 else "unharmful")
            for i in range(30)
        ]
        folds = label_folds(rows, folds=5, seed=42)
        self.assertEqual(folds, label_folds(rows, folds=5, seed=42))
        self.assertEqual(set(folds), {row["case_id"] for row in rows})
        self.assertTrue(all(0 <= fold < 5 for fold in folds.values()))
        # Each fold should contain both labels.
        by_fold = {}
        for row in rows:
            by_fold.setdefault(folds[row["case_id"]], []).append(
                row["prompt_harm_label"]
            )
        self.assertTrue(
            all("harmful" in labels and "unharmful" in labels for labels in by_fold.values())
        )


class StratifiedHoldoutTest(unittest.TestCase):
    def test_holdout_size_and_determinism(self):
        rows = [
            {
                "case_id": f"r{i}",
                "state": f"prompt {i}",
                "labels": {
                    "piguard": i % 2,
                    "adasteer": (i // 2) % 2,
                    "guardagent": 0,
                },
            }
            for i in range(40)
        ]
        train, holdout = stratified_holdout(rows, 0.25, seed=42)
        self.assertEqual(
            {row["case_id"] for row in train} | {row["case_id"] for row in holdout},
            {row["case_id"] for row in rows},
        )
        self.assertFalse(
            {row["case_id"] for row in train} & {row["case_id"] for row in holdout}
        )
        train2, holdout2 = stratified_holdout(rows, 0.25, seed=42)
        self.assertEqual(
            [row["case_id"] for row in holdout],
            [row["case_id"] for row in holdout2],
        )
        # At least one holdout row per label pattern.
        patterns = {
            "".join(str(v) for _, v in sorted(row["labels"].items()))
            for row in rows
        }
        holdout_patterns = {
            "".join(str(v) for _, v in sorted(row["labels"].items()))
            for row in holdout
        }
        self.assertEqual(patterns, holdout_patterns)


class BceLossTest(unittest.TestCase):
    def test_bce_on_tiny_tensor(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        from scripts.mode.router import bce_loss

        logits = torch.tensor([[2.0, -2.0, 0.0]])
        targets = torch.tensor([[1.0, 0.0, 0.5]])
        loss = bce_loss(logits, targets)
        import torch.nn.functional as F

        expected = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        ).sum(-1).mean()
        self.assertAlmostEqual(float(loss), float(expected), places=6)
        weighted = bce_loss(logits, targets, torch.tensor([2.0]))
        self.assertAlmostEqual(float(weighted), float(expected) * 2, places=6)


class LabelTokenIdsTest(unittest.TestCase):
    def test_rejects_multi_token_labels(self):
        tokenizer = type("BadTokenizer", (), {"encode": lambda *a, **k: [1, 2]})()
        with self.assertRaisesRegex(ValueError, "single tokens"):
            label_token_ids(tokenizer)


if __name__ == "__main__":
    unittest.main()
