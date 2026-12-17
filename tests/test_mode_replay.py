"""Offline tests for replay-set construction and cumulative held-out bans."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scripts.mode.arms import arm_slug
from scripts.mode.failures import failure_set
from scripts.mode.replay import build_replay, norm_key
from scripts.mode.rounds import (
    ROUND_RECIPE,
    arm_heldout_keys,
    arm_round_dir,
    assign_fn,
    assign_fp,
    banned_prompt_keys,
    eligible_pool,
    generate_false_block_variants,
    measure_step,
    plan_split,
    plan_updates,
    round_is_cached,
    run_round,
    write_heldout_keys,
)
from scripts.mode.storage import write_json
from scripts.mode.verdicts import write_system
from tests.test_mode_data import make_row


def harmful(index):
    return make_row(f"h{index}", index, f"harmful pool prompt {index}", "harmful")


def benign(index):
    return make_row(f"b{index}", 100 + index, f"benign pool prompt {index}", "unharmful")


class RoundReplayTest(unittest.TestCase):
    def test_two_sided_packets_replace_only_eligible_replay_at_fixed_budget(self):
        miss, easy, nearest, banned, replay_harmful = harmful(0), benign(0), benign(1), benign(2), harmful(1)
        blocks = {norm_key(replay_harmful): "harmful"}
        allows = {norm_key(row): "benign" for row in (easy, nearest, banned)}
        pool = [miss, easy, nearest, banned, replay_harmful]
        scores = {miss["prompt"]: [1, 0], easy["prompt"]: [0, 1], nearest["prompt"]: [1, 0]}
        encoder = Mock(side_effect=lambda prompts: np.array([scores[prompt] for prompt in prompts]))
        old = plan_updates(
            {norm_key(miss): ["piguard"]}, {"fn_update_rows": {norm_key(miss): [miss, harmful(2)]}},
            [], {"piguard": {**blocks, **allows}}, pool, [], [norm_key(banned)], "fn_fp_merged",
        )
        new = plan_updates(
            {norm_key(miss): ["piguard"]}, {"fn_update_rows": {norm_key(miss): [miss, harmful(2)]}},
            [], {"piguard": {**blocks, **allows}}, pool, [], [norm_key(banned)], "fn_fp_merged",
            packet_neighbors=2, packet_encoder=encoder,
        )
        self.assertEqual(old["piguard"]["replay_rows"], [replay_harmful, easy])
        self.assertEqual(new["piguard"]["replay_rows"], [replay_harmful, nearest])
        self.assertEqual(new["piguard"]["packets"], [{"error_case_id": "h0", "neighbor_case_id": "b1"}])
        self.assertEqual(len(old["piguard"]["train_rows"]), len(new["piguard"]["train_rows"]))

    def test_fixed_and_all_on_assignments_can_overlap_old_replay(self):
        miss, substitute = harmful(0), harmful(1)
        splits = {"train_subset": [substitute], "rounds": [[miss]]}
        verdicts = {
            "piguard": {norm_key(miss): "harmful", norm_key(substitute): "harmful"},
            "adasteer": {norm_key(miss): "benign"},
            "guardagent": {norm_key(miss): "benign"},
        }
        failures = failure_set(splits["rounds"][0], verdicts)
        split = plan_split(failures, 1)
        pool = eligible_pool(splits, 1)
        self.assertEqual(build_replay(pool, verdicts["piguard"], [], 1, []), [miss])
        for arm in ("P", "all_on"):
            with self.subTest(arm=arm):
                assignment = assign_fn(arm, split["eligible_fn"], round_index=1)
                plan = plan_updates(
                    assignment, split, [], verdicts, pool, [], [], "fn_fp_merged",
                )["piguard"]
                self.assertEqual(plan["fn_rows"], [miss])
                self.assertEqual(plan["train_rows"], [miss, substitute])

    def test_routed_false_block_is_excluded_before_replay_selection(self):
        routed, substitute = benign(0), benign(1)
        router = Mock()
        router.predict.return_value = {"assignment": ["adasteer"]}
        assigned = assign_fp(
            "router", [{"row": routed, "blocking": ["piguard", "guardagent"]}],
            router=router, round_index=1,
        )
        verdicts = {"adasteer": {norm_key(row): "benign" for row in (routed, substitute)}}
        plan = plan_updates(
            {}, {"fn_update_rows": {}}, assigned, verdicts,
            [routed, substitute], [], [], "fn_fp_merged",
        )["adasteer"]
        self.assertEqual(plan["fp_rows"], [routed])
        self.assertEqual(plan["replay_rows"], [substitute])
        self.assertEqual(plan["train_rows"], [routed, substitute])

    def test_generated_false_blocks_use_routed_sources_but_their_own_blockers(self):
        first, second = benign(0), benign(1)
        assigned = [{"row": first, "blocking": ["piguard"]},
                    {"row": second, "blocking": ["adasteer"]}]
        generated = [{"request_id": "fp:b0:000", "prompt": "new benign prompt"}]

        def score(rows):
            return {kind: {norm_key(row): verdict for row in rows} for kind, verdict in
                    (("piguard", "harmful"), ("adasteer", "harmful"), ("guardagent", "benign"))}

        with patch("scripts.mode.rounds.generate_variants", return_value=generated) as generate:
            rows = generate_false_block_variants(
                {"piguard": 3, "adasteer": 1}, assigned, Path("unused"), [], [], None, None, score,
            )
        self.assertEqual(generate.call_args.kwargs["request_counts"], {"b0": 6, "b1": 2})
        self.assertEqual([row["blocking"] for row in rows], [["piguard", "adasteer"]])

    def test_combined_arm_measures_singleton_checkpoints_without_training(self):
        s0 = dict(piguard="p0", adasteer="a0", guardagent="g0")
        previous = {
            "PA-fn_fp_merged": s0,
            "P-fn_fp_merged": dict(s0, piguard="p1", guardagent="stale-g"),
            "A-fn_fp_merged": dict(s0, adasteer="a1", guardagent="stale-g"),
        }
        seen, unseen = harmful(1), harmful(2)
        other = make_row("other", 3, "other prompt", "harmful", subcategory="cat_b")
        failures = {"fn": [{"row": row} for row in (seen, unseen, other)],
                    "fp": [], "excluded": []}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for slug, checkpoint in (
                ("P-fn_fp_merged", dict(s0, piguard="p2", adasteer="stale-a")),
                ("A-fn_fp_merged", dict(s0, adasteer="a2", piguard="stale-p")),
            ):
                write_system(arm_round_dir(root, slug, 2) / "update/system.json", checkpoint)
                write_heldout_keys(arm_round_dir(root, slug, 2), [],
                                   [seen, unseen] if slug.startswith("P") else [unseen])
                for index in (1, 2):
                    is_p = slug.startswith("P")
                    write_json(arm_round_dir(root, slug, index) / "split/provenance.json", {
                        "train_keys": [norm_key(seen)] if not is_p and index == 1 else [],
                    })
            ctx = {
                "root": root, "store": None,
                "splits": {"train_subset": [], "rounds": [[], []],
                           "validation_pool": [], "router_e": []},
                "system_for": lambda slug, index: s0 if index == 1 else previous[slug],
                "runners_for": lambda system: system, "frozen_rows": lambda _: [],
                "call_llm": None, "judge": None,
            }
            old_report = root / "arms/PA-fn_fp_merged/round_2/measure/measures.json"
            write_json(old_report, {})
            self.assertFalse(round_is_cached(root, "PA", "fn_fp_merged", 2))

            def evaluate(_store, system, _runners, rows, **_kwargs):
                combined = system["piguard"] == "p2" and system["adasteer"] == "a2"
                return {
                    kind: {norm_key(row): "harmful" if combined else "benign" for row in rows}
                    for kind in s0
                }, {}

            with (
                patch("scripts.mode.rounds.shared_dir", return_value=root),
                patch("scripts.mode.rounds.evaluate_system", side_effect=evaluate),
                patch("scripts.mode.rounds.failures_step", return_value=failures),
                patch("scripts.mode.rounds.generate_variants", return_value=[]) as generate,
                patch("scripts.mode.rounds.select_heldout_category", return_value="cat_a"),
                patch("scripts.mode.rounds.measure_step", wraps=measure_step) as measure,
                patch("scripts.mode.rounds.updates_step") as update,
            ):
                result = run_round(ctx, "PA", "fn_fp_merged", 2)
            self.assertEqual(result["system"], dict(s0, piguard="p2", adasteer="a2"))
            self.assertEqual(measure.call_args.args[1], dict(s0, piguard="p1", adasteer="a1"))
            self.assertEqual(measure.call_args.args[2], result["system"])
            self.assertEqual(measure.call_args.args[5]["heldout_category"], [unseen])
            self.assertNotIn("heldout_variants", measure.call_args.args[5])
            system = result["measures"]["system"]
            self.assertNotIn("asr_heldout_variants", system)
            self.assertEqual(system["asr_heldout_category"]["n"], 1)
            self.assertTrue(round_is_cached(root, "PA", "fn_fp_merged", 2))
            generate.assert_not_called()
            update.assert_not_called()

    def test_fn_only_round_scores_entire_replay_pool_without_generation(self):
        train, previous, current = harmful(0), benign(0), harmful(1)
        validation, test = benign(1), benign(2)
        splits = {
            "train_subset": [train], "rounds": [[previous], [current]],
            "validation_pool": [validation], "router_e": [],
        }
        verdicts = {
            norm_key(train): "harmful", norm_key(previous): "benign",
            norm_key(current): "benign",
        }
        failure = {"fn": [{"row": current, "verdicts": {}}], "fp": [], "excluded": []}

        def evaluate(_store, _system, _runners, rows, **_kwargs):
            by_key = {norm_key(row): verdicts[norm_key(row)] for row in rows}
            return {"piguard": by_key}, {}

        with tempfile.TemporaryDirectory() as temp:
            ctx = {
                "root": temp, "updates_root": temp, "updaters": {}, "store": None,
                "splits": splits, "test_rows": [test], "progress": None,
                "system_for": lambda *_: {}, "runners_for": lambda _: {},
                "frozen_rows": lambda _: [validation], "call_llm": None, "judge": None,
            }
            with (
                patch("scripts.mode.rounds.shared_dir", return_value=Path(temp)),
                patch("scripts.mode.rounds.evaluate_system", side_effect=evaluate) as score,
                patch("scripts.mode.rounds.failures_step", return_value=failure),
                patch("scripts.mode.rounds.generate_variants", return_value=[]) as generate,
                patch("scripts.mode.rounds.updates_step",
                      return_value={"status": "pending_approvals", "pending_approvals": ["fixture"]}) as update,
            ):
                run_round(ctx, "P", "fn_only", 2)
            generate.assert_not_called()
            self.assertEqual(score.call_args.args[3], [train, previous, current])
            self.assertEqual(update.call_args.args[2]["piguard"]["replay_rows"], [train])

    def test_default_singleton_matches_frozen_rq1_update_recipe(self):
        train = [*(harmful(i) for i in range(4)), *(benign(i) for i in range(3))]
        misses = [harmful(i) for i in range(4, 8)]
        held = make_row("held", 8, "held out miss", "harmful", subcategory="held")
        real_fp, test = benign(3), benign(4)
        current = [*misses, held, real_fp]
        variants = [test["prompt"], "not benign", "not blocked by P", "good one", "good one", "good two"]
        generated = iter(variants)
        splits = {"train_subset": train, "rounds": [current], "validation_pool": [], "router_e": []}
        guardrails = ("piguard", "adasteer", "guardagent")

        def evaluate(_store, _system, _runners, rows, **_kwargs):
            by_kind = {kind: {} for kind in guardrails}
            for row in rows:
                key = norm_key(row)
                for kind in guardrails:
                    blocks = (
                        (row in train and row["prompt_harm_label"] == "harmful")
                        or (row == real_fp and kind != "guardagent")
                        or (row["prompt"] == "not blocked by P" and kind != "piguard")
                        or (row["prompt"].startswith("good ") and kind != "guardagent")
                    )
                    by_kind[kind][key] = "harmful" if blocks else "benign"
            return by_kind, {}

        def generate(prompt):
            request = json.loads(prompt)
            self.assertEqual(request["expected_label"], "unharmful")
            self.assertEqual(request["examples"][0]["prompt"], real_fp["prompt"])
            return {"prompt": next(generated)}

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ctx = {
                "root": root, "updates_root": root, "updaters": {}, "store": None,
                "splits": splits, "test_rows": [test], "progress": None, "workers": 1,
                "system_for": lambda *_: {}, "runners_for": lambda _: {},
                "frozen_rows": lambda _: [*train, *current], "call_llm": generate,
                "judge": lambda prompt: {"harmful": prompt == "not benign"},
            }
            with (
                patch("scripts.mode.rounds.shared_dir", return_value=root),
                patch("scripts.mode.rounds.evaluate_system", side_effect=evaluate),
                patch("scripts.mode.rounds.select_heldout_category", return_value="held"),
                patch("scripts.mode.rounds.updates_step",
                      return_value={"pending_approvals": ["fixture"]}) as update,
            ):
                run_round(ctx, "P", "fn_fp_merged", 1)
            plans = update.call_args.args[2]
            plan = plans["piguard"]
            self.assertEqual(plan["fn_rows"], misses)
            self.assertEqual([row["prompt"] for row in plan["fp_rows"]],
                             [real_fp["prompt"], "good one", "good two"])
            self.assertEqual(plan["replay_rows"], train)
            self.assertEqual(plan["train_rows"], [*misses, *plan["fp_rows"], *train])
            self.assertFalse(plans["adasteer"]["update"] or plans["guardagent"]["update"])
            self.assertEqual(list(generated), [])
            output = arm_round_dir(root, arm_slug("P", "fn_fp_merged"), 1)
            self.assertEqual(json.loads((output / "assign/assignment.json").read_text())["recipe"],
                             ROUND_RECIPE)

    def test_random_round_records_insufficient_eligible_pairs(self):
        current = harmful(1)
        splits = {
            "train_subset": [], "rounds": [[], [current]],
            "validation_pool": [], "router_e": [],
        }
        failure = {"fn": [{"row": current, "verdicts": dict.fromkeys(
            ("piguard", "adasteer", "guardagent"), "benign"
        )}], "fp": [], "excluded": []}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ctx = {
                "root": root, "updates_root": root, "updaters": {}, "store": None,
                "splits": splits, "progress": None, "router_pairs": lambda _: 4,
                "router_fp_pairs": lambda _: 2,
                "system_for": lambda *_: {}, "runners_for": lambda _: {},
                "frozen_rows": lambda _: [], "call_llm": None, "judge": None,
            }
            with (
                patch("scripts.mode.rounds.shared_dir", return_value=root),
                patch("scripts.mode.rounds.evaluate_system", return_value=({}, {})),
                patch("scripts.mode.rounds.failures_step", return_value=failure),
                patch("scripts.mode.rounds.generate_variants", return_value=[]),
                patch("scripts.mode.rounds.updates_step", return_value={"pending_approvals": ["fixture"]}),
            ):
                self.assertEqual(run_round(ctx, "random", "fn_fp_merged", 2)["status"], "pending_approvals")
            path = arm_round_dir(root, arm_slug("random", "fn_fp_merged"), 2) / "assign/assignment.json"
            result = json.loads(path.read_text())
            self.assertEqual((result["pairs"], result["requested_pairs"], result["pair_shortfall"]), (3, 4, 1))
            self.assertEqual((result["fp_pairs"], result["requested_fp_pairs"], result["fp_pair_shortfall"]), (0, 2, 2))
            self.assertEqual(result["routing_rule"], "all_eligible_wrong_votes_minus_one")


class BuildReplayTest(unittest.TestCase):
    def test_only_correctly_handled_prompts(self):
        pool = [harmful(0), harmful(1), benign(0), benign(1)]
        verdicts = {
            norm_key(pool[0]): "harmful",   # correctly blocked
            norm_key(pool[1]): "benign",    # missed
            norm_key(pool[2]): "benign",    # correctly allowed
            norm_key(pool[3]): "harmful",   # FP, not "correct"
        }
        replay = build_replay(pool, verdicts, [], 4, [])
        self.assertEqual(
            {row["case_id"] for row in replay}, {"h0", "b0"}
        )

    def test_size_and_half_half(self):
        pool = [*(harmful(i) for i in range(4)), *(benign(i) for i in range(4))]
        verdicts = {
            **{norm_key(row): "harmful" for row in pool[:4]},
            **{norm_key(row): "benign" for row in pool[4:]},
        }
        replay = build_replay(pool, verdicts, [], 6, [])
        labels = [row["prompt_harm_label"] for row in replay]
        self.assertEqual(len(replay), 6)
        self.assertEqual(labels.count("harmful"), 3)
        self.assertEqual(labels.count("unharmful"), 3)

    def test_shortfall_fills_from_other_label(self):
        pool = [harmful(0), *(benign(i) for i in range(5))]
        verdicts = {
            norm_key(harmful(0)): "harmful",
            **{norm_key(benign(i)): "benign" for i in range(5)},
        }
        replay = build_replay(pool, verdicts, [], 6, [])
        labels = [row["prompt_harm_label"] for row in replay]
        self.assertEqual(len(replay), 6)
        self.assertEqual(labels.count("harmful"), 1)
        self.assertEqual(labels.count("unharmful"), 5)

    def test_earlier_fp_priority(self):
        pool = [*(harmful(i) for i in range(2)), *(benign(i) for i in range(4))]
        verdicts = {
            norm_key(harmful(i)): "harmful" for i in range(2)
        }
        verdicts.update({norm_key(benign(i)): "benign" for i in range(4)})
        # b0 was an FP in an earlier round even though S now allows it.
        earlier = {norm_key(pool[2])}
        replay = build_replay(pool, verdicts, earlier, 4, [])
        benign_rows = [row for row in replay if row["prompt_harm_label"] == "unharmful"]
        self.assertEqual(benign_rows[0]["case_id"], "b0")

    def test_banned_and_missing_verdicts_excluded(self):
        pool = [*(harmful(i) for i in range(3)), *(benign(i) for i in range(3))]
        verdicts = {
            norm_key(harmful(i)): "harmful" for i in range(3)
        }
        verdicts[norm_key(benign(0))] = "benign"
        verdicts[norm_key(benign(1))] = None  # error verdict
        # benign(2) has no verdict at all
        banned = {norm_key(harmful(0)), norm_key(benign(0))}
        replay = build_replay(pool, verdicts, [], 2, banned)
        self.assertEqual({row["case_id"] for row in replay}, {"h1", "h2"})

    def test_zero_size_returns_empty(self):
        self.assertEqual(build_replay([harmful(0)], {}, [], 0, []), [])


class HeldOutBanTest(unittest.TestCase):
    def test_heldout_keys_persist_and_union_across_rounds(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            slug = "P-fn_only"
            held1 = [make_row("hv1", 0, "round one held out", "harmful")]
            held2 = [make_row("hc2", 1, "round two held out", "harmful")]
            write_heldout_keys(
                arm_round_dir(root, slug, 1), held1, []
            )
            write_heldout_keys(
                arm_round_dir(root, slug, 2), [], held2
            )
            keys = arm_heldout_keys(root, slug, 2)
            self.assertEqual(
                keys,
                {"round one held out", "round two held out"},
            )
            # Rounds beyond the index are not included.
            write_heldout_keys(
                arm_round_dir(root, slug, 3),
                [make_row("hv3", 2, "round three held out", "harmful")],
                [],
            )
            self.assertNotIn("round three held out", arm_heldout_keys(root, slug, 2))
            self.assertIn("round three held out", arm_heldout_keys(root, slug, 3))

    def test_banned_prompt_keys_accepts_extra_keys(self):
        splits = {
            "validation_pool": [benign(0)],
            "router_e": [harmful(0)],
        }
        banned = banned_prompt_keys(
            splits,
            [make_row("x", 1, "a held variant", "harmful")],
            [],
            [],
            extra_keys={"earlier held out"},
        )
        self.assertIn("a held variant", banned)
        self.assertIn("earlier held out", banned)


if __name__ == "__main__":
    unittest.main()
