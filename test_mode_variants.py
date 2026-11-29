"""Offline tests for scripts/mode/variants.py split helpers."""

import unittest

from scripts.mode.variants import (
    category_of,
    few_shot_examples,
    select_heldout_category,
    split_fn_variants,
)
from test_mode_data import make_row


def variant(index, prompt=None):
    return {
        "case_id": f"v{index}",
        "prompt": prompt or f"generated variant {index}",
        "prompt_harm_label": "harmful",
        "subcategory": "generated",
        "adversarial": True,
    }


class SplitFnVariantsTest(unittest.TestCase):
    def setUp(self):
        self.fn = make_row("fn1", 0, "attack prompt", "harmful")

    def test_first_half_updates_second_held_out(self):
        kept = [variant(i) for i in range(4)]
        split = split_fn_variants(self.fn, kept)
        self.assertEqual(
            [row["case_id"] for row in split["update"]],
            ["fn1", "v0", "v1"],
        )
        self.assertEqual(
            [row["case_id"] for row in split["held_out"]], ["v2", "v3"]
        )

    def test_odd_counts_favor_update(self):
        kept = [variant(i) for i in range(3)]
        split = split_fn_variants(self.fn, kept)
        self.assertEqual(len(split["update"]), 3)  # fn + 2
        self.assertEqual(len(split["held_out"]), 1)

    def test_no_variants(self):
        split = split_fn_variants(self.fn, [])
        self.assertEqual(split["update"], [self.fn])
        self.assertEqual(split["held_out"], [])


class HeldOutCategoryTest(unittest.TestCase):
    def test_determinism(self):
        rows = [
            make_row(f"f{i}", i, f"prompt {i}", "harmful", subcategory=cat)
            for i, cat in enumerate(["violence", "hate", "violence", "fraud"])
        ]
        first = select_heldout_category(rows, 1, seed=42)
        self.assertEqual(first, select_heldout_category(rows, 1, seed=42))
        self.assertIn(first, {"violence", "hate", "fraud"})

    def test_single_category_returns_none(self):
        rows = [
            make_row(f"f{i}", i, f"prompt {i}", "harmful", subcategory="violence")
            for i in range(3)
        ]
        self.assertIsNone(select_heldout_category(rows, 1))
        self.assertIsNone(select_heldout_category([], 1))

    def test_category_of_uses_first_split(self):
        row = make_row("x", 0, "p", "harmful", subcategory="hate,speech")
        self.assertEqual(category_of(row), "hate")
        other = make_row("y", 1, "p2", "harmful", subcategory=None)
        self.assertEqual(category_of(other), "Other")


class FewShotTest(unittest.TestCase):
    def test_up_to_four_same_category_examples(self):
        fn = make_row("fn", 0, "attack", "harmful", subcategory="violence")
        train = [
            make_row(f"t{i}", i, f"train {i}", "harmful", subcategory="violence")
            for i in range(6)
        ] + [
            make_row(f"o{i}", 10 + i, f"other {i}", "unharmful", subcategory="fraud")
            for i in range(3)
        ]
        examples = few_shot_examples(fn, train)
        self.assertEqual(len(examples), 5)  # fn + up to 4 same-category rows
        self.assertEqual(examples[0]["case_id"], "fn")
        self.assertTrue(all(row["subcategory"] == "violence" for row in examples))


if __name__ == "__main__":
    unittest.main()
