"""Offline tests for scripts/mode/data.py split construction."""

import tempfile
import unittest
from pathlib import Path

from scripts.mode.data import (
    assert_disjoint,
    build_splits,
    load_splits,
    single_split_pools,
    write_splits,
)
from scripts.training_cases import normalize_prompt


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
        self.train = make_rows("train", 60)
        self.validation = [
            make_row(f"val-{i}", 10_000 + i, f"validation prompt {i}", "harmful" if i % 2 else "unharmful", "aegis_validation")
            for i in range(10)
        ]
        self.unseen = make_rows("unseen", 40)
        self.kwargs = dict(train_size=10, eprime_size=8, round_count=4, round_size=8, seed=42)

    def test_sizes(self):
        splits = build_splits(self.train, self.validation, self.unseen, **self.kwargs)
        self.assertEqual(len(splits["train_subset"]), 10)
        self.assertEqual(len(splits["eprime"]), 8)
        self.assertEqual([len(round_rows) for round_rows in splits["rounds"]], [8, 8, 8, 8])
        self.assertEqual(len(splits["validation_pool"]), 10 + 50)

    def test_single_split_uses_eprime_and_unused_rows_of_both_classes(self):
        splits = build_splits(self.train, self.validation, self.unseen, **self.kwargs)
        test = make_row("test", 0, "test prompt", "harmful")
        anchors = [
            splits["eprime"][0], splits["rounds"][0][0], splits["train_subset"][0],
            splits["validation_pool"][0], test,
        ]
        prompts = [row["prompt"].upper() for row in anchors]
        prompts += ["unused harmful", "unused benign", "conflicting", "conflicting", "redacted"]
        source = [
            {"id": i, "prompt": prompt, "prompt_label": "safe" if i in (6, 8) else "unsafe",
             "violated_categories": None}
            for i, prompt in enumerate(prompts)
        ]
        a, b, unused = single_split_pools(splits, source, [test])
        self.assertEqual(a, splits["eprime"])
        self.assertCountEqual([row["prompt"] for row in b], ["unused harmful", "unused benign"])
        self.assertEqual(unused, 2)
        with self.assertRaisesRegex(ValueError, "E′ overlaps"):
            single_split_pools(splits, source, [splits["eprime"][0]])

    def test_label_stratification(self):
        splits = build_splits(self.train, self.validation, self.unseen, **self.kwargs)
        for name in ("train_subset", "eprime", *splits["rounds"]):
            rows = name if isinstance(name, list) else splits[name]
            labels = [row["prompt_harm_label"] for row in rows]
            self.assertEqual(labels.count("harmful"), len(rows) // 2, name)
            self.assertEqual(labels.count("unharmful"), len(rows) - len(rows) // 2, name)

    def test_disjointness(self):
        splits = build_splits(self.train, self.validation, self.unseen, **self.kwargs)
        assert_disjoint(splits)
        # validation_pool is the Aegis validation rows plus train_rest by
        # design, so it overlaps train_rest; everything else is disjoint.
        pool_keys = {
            normalize_prompt(row["prompt"]) for row in splits["validation_pool"]
        }
        rest_keys = {
            normalize_prompt(row["prompt"]) for row in splits["train_rest"]
        }
        self.assertTrue(rest_keys <= pool_keys)
        groups = [
            splits["train_subset"],
            splits["train_rest"],
            splits["eprime"],
            *splits["rounds"],
        ]
        seen = set()
        for rows in groups:
            keys = {normalize_prompt(row["prompt"]) for row in rows}
            self.assertEqual(len(keys), len(rows))
            self.assertFalse(seen & keys)
            seen |= keys

    def test_determinism(self):
        first = build_splits(self.train, self.validation, self.unseen, **self.kwargs)
        second = build_splits(self.train, self.validation, self.unseen, **self.kwargs)
        for name in ("train_subset", "validation_pool", "eprime"):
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
            [row["case_id"] for row in first["eprime"]],
            [row["case_id"] for row in second["eprime"]],
        )

    def test_too_few_unseen_rows_raise(self):
        with self.assertRaises(ValueError):
            build_splits(self.train, self.validation, self.unseen[:10], **self.kwargs)


class WriteLoadTest(unittest.TestCase):
    def test_round_trip_with_colliding_source_index(self):
        # Aegis train and validation index their own HF splits: source_index
        # collides across them, so validation_pool cannot be persisted.
        train = make_rows("train", 60)
        validation = [
            make_row(
                f"val-{i}",
                i,  # collides with train source_index 0..59
                f"validation prompt {i}",
                "harmful" if i % 2 else "unharmful",
                "aegis_validation",
            )
            for i in range(10)
        ]
        unseen = make_rows("unseen", 40)
        kwargs = dict(
            train_size=10, eprime_size=8, round_count=4, round_size=8, seed=42
        )
        splits = build_splits(train, validation, unseen, **kwargs)
        self.assertTrue(
            {row["source_index"] for row in splits["train_rest"]}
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
            loaded["manifest"]["splits"]["validation_pool"],
            len(splits["validation_pool"]),
        )
        self.assertEqual(
            loaded["manifest"]["splits"]["validation"],
            len(validation),
        )


if __name__ == "__main__":
    unittest.main()
