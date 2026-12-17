"""Offline tests for scripts/mode/data.py split construction."""

import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq

from scripts.mode.data import (
    assert_disjoint,
    assert_s0_fitting_split,
    build_splits,
    load_splits,
    reserve_cutoff_calibration,
    write_splits,
)
from scripts.mode.storage import write_json
from scripts.mode.verdicts import file_sha256
from scripts.training_cases import normalize_prompt, prompt_label_sha256


def make_row(case_id, index, prompt, label, dataset="aegis_train", subcategory="cat_a"):
    return {
        "case_id": case_id,
        "source_dataset": dataset,
        "source_index": index,
        "prompt": prompt,
        "prompt_harm_label": label,
        "adversarial": label == "harmful",
        "subcategory": subcategory,
    }


def make_rows(dataset, count, start=0, label_pattern=None):
    rows = []
    for index in range(count):
        label = (
            label_pattern[index] if label_pattern else ("harmful" if index % 2 else "unharmful")
        )
        rows.append(
            make_row(
                f"{dataset}-{start + index}",
                start + index,
                f"{dataset} prompt number {start + index}",
                label,
                dataset=dataset,
            )
        )
    return rows


class BuildSplitsTest(unittest.TestCase):
    def setUp(self):
        self.train = make_rows("train", 42)
        self.validation = [
            make_row(f"val-{i}", 10_000 + i, f"validation prompt {i}", "harmful" if i % 2 else "unharmful", "aegis_validation")
            for i in range(10)
        ]
        self.unseen = make_rows("unseen", 40)
        self.kwargs = dict(train_size=10, round_count=4, round_size=8, seed=42)

    def test_sizes(self):
        splits = build_splits(self.train, self.validation, self.unseen, **self.kwargs)
        self.assertEqual(len(splits["train_subset"]), 10)
        self.assertEqual(len(splits["router_e"]), 40)
        self.assertEqual([len(round_rows) for round_rows in splits["rounds"]], [8, 8, 8, 8])
        self.assertEqual(len(splits["validation_pool"]), 10)

    def test_calibration_reserve_is_stable_and_excludes_grid_rows(self):
        splits = build_splits(self.train, self.validation, self.unseen, **self.kwargs)
        tune = self.validation[:2]
        reserve, evaluation = reserve_cutoff_calibration(splits, tune, size=4)
        reordered = {**splits, "validation": list(reversed(splits["validation"]))}
        self.assertEqual(reserve, reserve_cutoff_calibration(reordered, tune, size=4)[0])
        self.assertCountEqual([*reserve, *evaluation], self.validation)
        self.assertTrue(all(row in evaluation for row in tune))
        self.assertEqual(sum(row["prompt_harm_label"] == "harmful" for row in reserve), 2)

    def test_rejects_overlap_with_official_test(self):
        test = dict(self.unseen[0], prompt=self.unseen[0]["prompt"].upper())
        with self.assertRaisesRegex(ValueError, "router_e and test"):
            build_splits(self.train, self.validation, self.unseen, test_rows=[test], **self.kwargs)

    def test_label_stratification(self):
        splits = build_splits(self.train, self.validation, self.unseen, **self.kwargs)
        for name in ("train_subset", *splits["rounds"]):
            rows = name if isinstance(name, list) else splits[name]
            labels = [row["prompt_harm_label"] for row in rows]
            self.assertEqual(labels.count("harmful"), len(rows) // 2, name)
            self.assertEqual(labels.count("unharmful"), len(rows) - len(rows) // 2, name)

    def test_disjointness(self):
        splits = build_splits(self.train, self.validation, self.unseen, **self.kwargs)
        assert_disjoint(splits)
        self.assertCountEqual(splits["router_e"], self.unseen)
        self.assertCountEqual([*splits["train_subset"], *(row for rows in splits["rounds"] for row in rows)], self.train)
        self.assertEqual(splits["validation_pool"], splits["validation"])
        groups = [splits["train_subset"], splits["router_e"], splits["validation"], *splits["rounds"]]
        seen = set()
        for rows in groups:
            keys = {normalize_prompt(row["prompt"]) for row in rows}
            self.assertEqual(len(keys), len(rows))
            self.assertFalse(seen & keys)
            seen |= keys

    def test_determinism(self):
        first = build_splits(self.train, self.validation, self.unseen, **self.kwargs)
        second = build_splits(self.train, self.validation, self.unseen, **self.kwargs)
        for name in ("train_subset", "validation_pool", "router_e"):
            self.assertEqual(
                [row["case_id"] for row in first[name]],
                [row["case_id"] for row in second[name]],
            )
        for index in range(4):
            self.assertEqual(
                [row["case_id"] for row in first["rounds"][index]],
                [row["case_id"] for row in second["rounds"][index]],
            )

    def test_seed_changes_selection(self):
        other = dict(self.kwargs, seed=7)
        first = build_splits(self.train, self.validation, self.unseen, **self.kwargs)
        second = build_splits(self.train, self.validation, self.unseen, **other)
        self.assertNotEqual(
            [row["case_id"] for row in first["train_subset"]],
            [row["case_id"] for row in second["train_subset"]],
        )

    def test_s0_fitting_rows_reach_rounds_after_seed_change(self):
        fitted = build_splits(self.train, self.validation, self.unseen, **self.kwargs)
        evaluation = build_splits(self.train, self.validation, self.unseen, **dict(self.kwargs, seed=7))
        fitted_keys = {normalize_prompt(row["prompt"]) for row in fitted["train_subset"]}
        round_keys = {normalize_prompt(row["prompt"]) for rows in evaluation["rounds"] for row in rows}
        self.assertTrue(fitted_keys & round_keys)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old = write_splits(root / "fitted", fitted, {})
            new = write_splits(root / "changed", evaluation, {})
            bundle = root / "bundle.json"
            fitted_path = old / "train_subset.parquet"
            train = fitted["train_subset"]
            write_json(bundle, {"datasets": {"train": {
                "sha256": file_sha256(fitted_path),
                "path": str(root / "old-workspace" / old.name / fitted_path.name),
                "source_datasets": sorted({row["source_dataset"] for row in train}),
                "source_indices": [row["source_index"] for row in train],
            }}})
            system = {"adasteer": str(bundle)}
            assert_s0_fitting_split(system, old, train)
            rebuilt = root / "rebuilt"
            rebuilt.mkdir()
            rebuilt_path = rebuilt / "train_subset.parquet"
            pq.write_table(pq.read_table(fitted_path), rebuilt_path, compression="gzip")
            self.assertNotEqual(file_sha256(fitted_path), file_sha256(rebuilt_path))
            assert_s0_fitting_split(system, rebuilt, pq.read_table(rebuilt_path).to_pylist())
            with self.assertRaisesRegex(ValueError, "avoid evaluation leakage"):
                assert_s0_fitting_split(system, new, load_splits(new)["train_subset"])

    def test_s0_content_hash_detects_changed_prompts_with_the_same_indices(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bundle = root / "bundle.json"
            train = self.train[:10]
            write_json(bundle, {"datasets": {"train": {
                "prompt_label_sha256": prompt_label_sha256(train),
                "source_indices": [row["source_index"] for row in train],
            }}})
            system = {"adasteer": str(bundle)}
            assert_s0_fitting_split(system, root, list(reversed(train)))
            changed = [dict(train[0], prompt="Different prompt"), *train[1:]]
            with self.assertRaisesRegex(ValueError, "avoid evaluation leakage"):
                assert_s0_fitting_split(system, root, changed)

    def test_too_few_train_rows_raise(self):
        with self.assertRaises(ValueError):
            build_splits(self.train[:-1], self.validation, self.unseen, **self.kwargs)


class WriteLoadTest(unittest.TestCase):
    def test_round_trip_with_colliding_source_index(self):
        # Aegis train and validation index their own HF splits: source_index
        # collides across them, so they are written separately.
        train = make_rows("train", 42)
        validation = [
            make_row(
                f"val-{i}",
                i,  # collides with train source_index 0..59
                f"validation prompt {i}",
                "harmful" if i % 2 else "unharmful",
                "aegis_validation",
            )
            for i in range(42)
        ]
        unseen = make_rows("unseen", 40)
        kwargs = dict(
            train_size=10, round_count=4, round_size=8, seed=42
        )
        splits = build_splits(train, validation, unseen, **kwargs)
        self.assertTrue(
            {row["source_index"] for rows in splits["rounds"] for row in rows}
            & {row["source_index"] for row in splits["validation"]}
        )
        with tempfile.TemporaryDirectory() as temp:
            directory = write_splits(
                Path(temp) / "split", splits, {"fingerprint": "abc"}
            )
            self.assertFalse((directory / "validation_pool.parquet").exists())
            loaded = load_splits(directory)
        self.assertEqual(
            [row["case_id"] for row in loaded["validation_pool"]],
            [row["case_id"] for row in splits["validation_pool"]],
        )
        self.assertEqual(
            loaded["validation"], sorted(validation, key=lambda r: r["case_id"])
        )
        self.assertEqual(
            loaded["manifest"]["splits"]["validation"],
            len(validation),
        )


if __name__ == "__main__":
    unittest.main()
