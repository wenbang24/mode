"""Offline tests for scripts/mode/router.py assignment rules and splits."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import marimo as mo
import mode_router as notebook

from scripts.mode import generator, guardagent, router, router_labels, storage, verdicts

from scripts.mode.router import (
    GUARDRAILS,
    label_token_ids,
    rotations,
    router_assignment,
    stratified_holdout,
)
from tests.test_mode_data import make_row


S0_FINGERPRINTS = dict.fromkeys(GUARDRAILS, "baseline-a")


class RepairLabelsTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            make_row(f"{label}-{i:02}", 100 * n + i, f"{label} prompt {i}", label)
            for n, label in enumerate(("harmful", "unharmful"))
            for i in range(25)
        ]
        self.by_id = {row["case_id"]: row for row in self.rows}
        self.verdicts = {kind: {} for kind in GUARDRAILS}
        for row in self.rows:
            i = int(row["case_id"].rsplit("-", 1)[-1])
            correct = "harmful" if row["prompt_harm_label"] == "harmful" else "benign"
            incorrect = "benign" if correct == "harmful" else "harmful"
            for kind in GUARDRAILS:
                wrong = i < 10 if kind != "guardagent" else i == 20
                self.verdicts[kind][row["prompt"]] = incorrect if wrong else correct
        self.plan = router_labels.plan_labeling(self.rows, self.verdicts)

    def test_holdout_and_balanced_correct_sample(self):
        self.assertEqual(self.plan, router_labels.plan_labeling(list(reversed(self.rows)), self.verdicts))
        self.assertNotEqual(self.plan, router_labels.plan_labeling(self.rows, self.verdicts, seed=7))
        plans = router_labels.update_plans(self.plan, self.by_id)
        for kind in ("piguard", "adasteer"):
            groups = self.plan["groups"][kind]
            self.assertEqual({kind: len(rows) for kind, rows in groups["held_out"].items()}, {"fn": 1, "fp": 1})
            self.assertEqual({kind: len(rows) for kind, rows in groups["trained"].items()}, {"fn": 9, "fp": 9})
            correct = plans[kind]["replay_rows"]
            self.assertEqual(len(correct), 18)
            self.assertEqual(sum(row["prompt_harm_label"] == "harmful" for row in correct), 9)
            self.assertTrue(all(router_labels.verdict_correct(row, self.verdicts[kind]) for row in correct))
            trained_ids = {row["case_id"] for row in plans[kind]["train_rows"]}
            for ids in groups["held_out"].values():
                self.assertTrue(trained_ids.isdisjoint(ids))
        self.assertEqual(self.plan["groups"]["guardagent"]["held_out"], {"fn": [], "fp": []})

    def test_masks_already_right_and_reports_fix_rates(self):
        updated = {
            kind: {row["prompt"]: "harmful" if row["prompt_harm_label"] == "harmful" else "benign" for row in self.rows}
            for kind in GUARDRAILS
        }
        for error_type, ids in self.plan["groups"]["adasteer"]["held_out"].items():
            for case_id in ids:
                updated["adasteer"][self.by_id[case_id]["prompt"]] = "benign" if error_type == "fn" else "harmful"
        examples, rates = router_labels.label_examples(self.plan, self.by_id, updated)
        self.assertEqual(len(examples), 20)
        self.assertTrue(all(row["labels"]["guardagent"] is None for row in examples))
        self.assertTrue(all(row["update_cohort"]["guardagent"] is None for row in examples))
        for example in examples:
            self.assertEqual(example["labels"]["piguard"], 1)
            self.assertEqual(example["labels"]["adasteer"], int(example["update_cohort"]["adasteer"] == "trained"))
        metrics = {(rate["guardrail"], rate["error_type"], rate["cohort"]): rate for rate in rates}
        self.assertEqual(metrics["adasteer", "fn", "held_out"]["fix_rate"], 0.0)
        self.assertEqual(metrics["adasteer", "fn", "trained"]["fix_rate"], 1.0)
        self.assertEqual(metrics["guardagent", "fp", "trained"]["total"], 1)

    def test_training_rejects_stale_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            meta = router_labels.profile_metadata("split-a", S0_FINGERPRINTS)
            profile, data = root / "profile.json", root / "data"
            self.assertIsNone(router_labels.current_label_provenance(data, profile, meta))
            storage.write_json(profile, {"metadata": meta, "plan": self.plan})
            _, provenance = router_labels.load_profile(profile, meta)
            examples, _ = router_labels.label_examples(self.plan, self.by_id, self.verdicts)
            router.write_training_data(data, examples)
            provenance["label_dataset_sha256"] = router_labels.label_dataset_hashes(data)
            storage.write_json(data / "provenance.json", {**provenance, "router_schema_version": 4})
            download = Mock()
            notebook.train_router_cell.run(
                Path=Path, class_weighting_control=SimpleNamespace(value=False),
                device_control=SimpleNamespace(value="cpu"), download_base=download,
                hf_cache_control=SimpleNamespace(value=root), metadata=meta, mode_router=router,
                mo=mo, profile_path=profile, router_dir=root, router_labels=router_labels,
                train_button=SimpleNamespace(value=True), write_json=storage.write_json,
            )
            download.assert_not_called()
            storage.write_json(data / "provenance.json", provenance)
            self.assertEqual(router_labels.current_label_provenance(data, profile, meta), provenance)
            self.assertIsNone(router_labels.current_label_provenance(data, profile, {**meta, "split_fingerprint": "split-b"}))
            _, inputs = notebook.profile_inputs.run(
                generator=generator,
                mode_verdicts=Mock(system_fingerprints=Mock(return_value=S0_FINGERPRINTS)),
                router_labels=router_labels, s0={}, shared=root,
                splits={"manifest": {"fingerprint": "split-a"}, "router_e": []},
                stateful_router_control=SimpleNamespace(value=False),
            )
            muse_meta = inputs["metadata"]
            self.assertEqual(muse_meta["guardagent_generator"], generator.identity())
            self.assertIsNone(router_labels.current_label_provenance(data, profile, muse_meta))
            with self.assertRaisesRegex(ValueError, "stale router profile"):
                router_labels.load_profile(profile, muse_meta)
            storage.write_json(profile, {"metadata": muse_meta, "plan": self.plan})
            _, muse_provenance = router_labels.load_profile(profile, muse_meta)
            self.assertNotEqual(muse_provenance["profile_sha256"], provenance["profile_sha256"])

    def test_pooled_update_change_invalidates_router_labels_and_checkpoint(self):
        for case in ("unchanged", "same_policy_new_path", "other_profile", "changed_cutoff", "generate"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temporary:
                self.check_pooled_update_provenance(case, Path(temporary))

    def check_pooled_update_provenance(self, case, root):
        meta = router_labels.profile_metadata("split-a", S0_FINGERPRINTS)
        profile, data = root / "profile.json", root / "data"
        storage.write_json(profile, {"metadata": meta, "plan": self.plan})
        _, provenance = router_labels.load_profile(profile, meta)
        examples, _ = router_labels.label_examples(self.plan, self.by_id, self.verdicts)
        router.write_training_data(data, examples)
        provenance["label_dataset_sha256"] = router_labels.label_dataset_hashes(data)
        marker = {**provenance}
        if case == "other_profile":
            marker["profile_sha256"] = "other-profile"
        storage.write_json(data / "provenance.json", marker)
        storage.write_json(root / "done.json", marker)
        shared = root / "shared"
        system_path = shared / provenance["profile_sha256"] / "update/system.json"
        artifact = root / "mock-bundle"
        artifact.write_text("weights")
        policy = "def classify(prompt):\n    return 0.5\n"
        guardagent.write_candidate(root / "old", policy, {}, cutoff=0.5)
        guardagent.write_candidate(
            root / "new", policy, {}, cutoff=0.5 if case == "same_policy_new_path" else 0.75,
        )
        original = dict.fromkeys(GUARDRAILS, str(artifact))
        original["guardagent"] = str(root / "old")
        verdicts.write_system(system_path, original)

        def update(spec):
            return {"system": spec, "system_path": verdicts.write_system(system_path, spec)}

        steps = Mock()
        spec = original if case in ("unchanged", "generate") else {**original, "guardagent": str(root / "new")}
        steps.updates_step.side_effect = lambda *_args, **_kwargs: update(spec)
        splits = {"validation": [], "train_subset": []}
        tune_rows, calibration = self.rows[:2], self.rows[2:4]
        reserve = Mock(return_value=(calibration, []))
        notebook.update_guardrails.run(
            Path=Path, bundle_tune_rows=Mock(return_value=tune_rows),
            ga_batch_control=SimpleNamespace(value=16), json=json,
            generator=generator, metadata=meta, mo=mo, mode_data=SimpleNamespace(reserve_cutoff_calibration=reserve),
            mode_guardagent=Mock(),
            mode_rounds=steps, mode_verdicts=verdicts, model_id="model", official_root=root,
            positive_timeout=float, profile_path=profile, root=root, router_dir=root,
            router_labels=router_labels, rows_by_id=self.by_id, s0=original,
            shared=shared, splits=splits,
            timeout_control=SimpleNamespace(value=1), update_button=SimpleNamespace(value=True),
            upstream_control=SimpleNamespace(value=root), validation_control=SimpleNamespace(value=root),
            verify_bundle=Mock(return_value={"verdict_mode": "generate" if case == "generate" else "forced_choice"}),
        )
        self.assertEqual(steps.make_updaters.call_args.kwargs["ga_model"], generator.MODEL)
        cutoff_rows = steps.make_updaters.call_args.kwargs["adasteer_cutoff_calibration_rows"]
        if case == "generate":
            self.assertIsNone(cutoff_rows)
            reserve.assert_not_called()
        else:
            self.assertIs(cutoff_rows, calibration)
            reserve.assert_called_once_with(splits, tune_rows)
        self.assertEqual((data / "provenance.json").exists(), case != "changed_cutoff")
        self.assertEqual((root / "done.json").exists(), case != "changed_cutoff")
        self.assertEqual(
            router_labels.current_label_provenance(data, profile, meta),
            provenance if case in ("unchanged", "same_policy_new_path", "generate") else None,
        )

    def test_missing_baseline_verdict_excludes_only_that_prompt(self):
        prompt = self.by_id["harmful-00"]["prompt"]
        self.verdicts["guardagent"][prompt] = None
        plan = router_labels.plan_labeling(self.rows, self.verdicts)
        self.assertEqual(plan["excluded_baseline"], 1)
        self.assertEqual(len(plan["ensemble_errors"]["fn"]), 9)
        self.assertNotIn("harmful-00", plan["ensemble_errors"]["fn"])
        for update in router_labels.update_plans(plan, self.by_id).values():
            self.assertNotIn(prompt, [row["prompt"] for row in update["train_rows"]])

    def test_missing_updated_verdict_skips_example_and_reports_cohort_coverage(self):
        case_id = self.plan["groups"]["piguard"]["held_out"]["fn"][0]
        self.verdicts["piguard"][self.by_id[case_id]["prompt"]] = None
        examples, rates = router_labels.label_examples(self.plan, self.by_id, self.verdicts)
        self.assertEqual(len(examples), 19)
        self.assertNotIn(case_id, {row["case_id"] for row in examples})
        rate = next(rate for rate in rates if (rate["guardrail"], rate["error_type"], rate["cohort"])
                    == ("piguard", "fn", "held_out"))
        self.assertEqual((rate["total"], rate["skipped"], rate["fix_rate"]), (0, 1, None))


class RouterAssignmentTest(unittest.TestCase):
    def test_stateful_prompt_and_legacy_prompt_are_distinct(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.side_effect = lambda messages, **_: messages[-1]["content"]
        tokenizer.encode.side_effect = lambda text, **_: list(map(ord, text))
        with tempfile.TemporaryDirectory() as tmp:
            system = {kind: Path(tmp) / kind for kind in GUARDRAILS}
            for kind, path in system.items():
                path.write_text(kind)
            fingerprint = verdicts.system_fingerprint(system)
        state = {
            "round": 2, "checkpoint": fingerprint,
            "wrong_voters": dict.fromkeys(GUARDRAILS, True),
            "margins": dict.fromkeys(GUARDRAILS, -0.2),
        }
        legacy, _ = router.encode_prompt("query", tokenizer, 2048)
        active, _ = router.encode_prompt("query", tokenizer, 2048, router_state=state)
        self.assertNotIn("Guardrail state", "".join(map(chr, legacy["input_ids"])))
        self.assertIn('"round":2', "".join(map(chr, active["input_ids"])))
        self.assertIn(f'"checkpoint":"{fingerprint}"', "".join(map(chr, active["input_ids"])))
        self.assertIn('"wrong_voters":', "".join(map(chr, active["input_ids"])))
        with self.assertRaisesRegex(ValueError, "requires guardrail state"):
            router.prompt_probabilities(
                None, None, {"schema_version": router.SCHEMA_VERSION}, "query", "fp",
            )

    def test_cutoffs_change_assignment_without_changing_eligibility_or_fill(self):
        scores = {"piguard": 0.4, "adasteer": 0.3, "guardagent": 0.8}
        cutoffs = {"piguard": 0.5, "adasteer": 0.2, "guardagent": 0.9}
        self.assertEqual(router_assignment(scores, wrong_votes=3, thresholds=cutoffs), ["adasteer", "guardagent"])
        self.assertEqual(router.assignment_from_probabilities(
            scores, wrong_votes=2, thresholds=cutoffs
        ), ["adasteer"])

    def test_checkpoint_thresholds_are_selected_by_error_type(self):
        model = router.ModeRouter.__new__(router.ModeRouter)
        model.model = Mock()
        model.tokenizer = Mock()
        model.spec = {"thresholds": {
            "fn": dict.fromkeys(GUARDRAILS, 0.25),
            "fp": dict.fromkeys(GUARDRAILS, 0.75),
        }}
        with patch.object(router, "prompt_probabilities", return_value=[0.5, 0.73, 0.88]) as score:
            self.assertEqual(model.predict("x", error_type="fn", wrong_votes=3)["assignment"], list(GUARDRAILS))
            self.assertEqual(model.predict("x", error_type="fp", wrong_votes=3)["assignment"], ["guardagent", "adasteer"])
            score.assert_called_with(model.model, model.tokenizer, model.spec, "x", "fp")

    def test_training_fits_thresholds_with_merged_serving_model(self):
        rows = [
            {"case_id": kind + str(index), "state": kind, "error_type": kind,
             "labels": dict.fromkeys(GUARDRAILS, 1)}
            for kind in ("fn", "fp") for index in range(2)
        ]
        merged = Mock()
        adapter = Mock()
        adapter.merge_and_unload.return_value = merged
        trainer = Mock(model=adapter)
        trainer.train.return_value = SimpleNamespace(training_loss=1.0, metrics={})
        trainer.state = SimpleNamespace(best_metric=1.0, best_model_checkpoint="best", log_history=[])
        scores = {"fn": [0.3] * 3, "fp": [0.4] * 3}

        def score(model, tokenizer, spec, prompt, error_type):
            self.assertIs(model, merged)
            merged.eval.assert_called_once()
            self.assertEqual(prompt, error_type)
            return scores[error_type]

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            router.write_training_data(root, rows)
            transformers = SimpleNamespace(
                AutoTokenizer=Mock(), AutoModelForCausalLM=Mock(),
                Trainer=type("FakeTrainer", (), {"__new__": lambda *args, **kwargs: trainer}),
                TrainingArguments=Mock(return_value=SimpleNamespace(device=SimpleNamespace(type="cpu"))),
                set_seed=Mock(),
            )
            peft = SimpleNamespace(LoraConfig=Mock(), get_peft_model=Mock(return_value=adapter))
            with (
                patch.dict("sys.modules", transformers=transformers, peft=peft),
                patch.object(router, "label_token_ids", return_value=[1, 2, 3]),
                patch.object(router, "encode_rows", side_effect=lambda rows, *args, **kwargs: rows),
                patch.object(router, "prompt_probabilities", side_effect=score) as scoring,
            ):
                summary = router.train_router(root, root, root, {}, device="cpu")
        self.assertEqual(scoring.call_count, 2)
        self.assertEqual(summary["thresholds"], {kind: dict(zip(GUARDRAILS, values)) for kind, values in scores.items()})
        self.assertEqual(merged.config.mode_update_router["thresholds"], summary["thresholds"])

    def test_same_prompt_schema_checkpoint_without_thresholds_is_rejected(self):
        model = Mock()
        model.to.return_value = model
        model.config.mode_update_router = {"schema_version": router.SCHEMA_VERSION}
        with patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=model):
            with self.assertRaisesRegex(ValueError, "missing or invalid router thresholds"):
                router.ModeRouter(Path("old-checkpoint"), device="cpu")

    def test_every_guardrail_at_or_above_half(self):
        probs = {"piguard": 0.5, "adasteer": 0.9, "guardagent": 0.1}
        self.assertEqual(router_assignment(probs, wrong_votes=2), ["piguard", "adasteer"])

    def test_fills_two_slots_when_no_score_qualifies(self):
        probs = {"piguard": 0.2, "adasteer": 0.49, "guardagent": 0.3}
        self.assertEqual(router_assignment(probs, wrong_votes=3), ["adasteer", "guardagent"])

    def test_offline_assignment_fills_one_slot(self):
        probs = {"piguard": 0.2, "adasteer": 0.49, "guardagent": 0.3}
        self.assertEqual(router.assignment_from_probabilities(probs, wrong_votes=2), ["adasteer"])

    def test_number_of_wrong_votes_sets_minimum_not_eligibility(self):
        probs = {"piguard": 0.8, "adasteer": 0.3, "guardagent": 0.4}
        self.assertEqual(router.assignment_from_probabilities(probs, wrong_votes=2), ["piguard"])
        self.assertEqual(router_assignment(probs, wrong_votes=3), ["piguard", "guardagent"])
        self.assertEqual(router_assignment(dict.fromkeys(GUARDRAILS, 0.5), wrong_votes=3), list(GUARDRAILS))
        with self.assertRaisesRegex(ValueError, "two or three wrong votes"):
            router_assignment(probs, wrong_votes=1)

    def test_keeps_all_three_qualifying_scores(self):
        probs = dict.fromkeys(GUARDRAILS, 0.5)
        self.assertEqual(router_assignment(probs, wrong_votes=2), list(GUARDRAILS))

    def test_rejects_incomplete_probabilities(self):
        with self.assertRaises(ValueError):
            router_assignment({"piguard": 0.9}, wrong_votes=3)

    def test_rotations_cover_all_orders(self):
        orders = rotations(list(GUARDRAILS))
        self.assertEqual(len(orders), len(GUARDRAILS))
        self.assertTrue(all(sorted(order) == sorted(GUARDRAILS) for order in orders))
        self.assertEqual(len({tuple(order) for order in orders}), len(GUARDRAILS))


class StratifiedHoldoutTest(unittest.TestCase):
    def test_masked_targets_are_not_used_for_thresholds_or_class_weights(self):
        rows = [
            {"error_type": "fn", "labels": dict(zip(GUARDRAILS, targets))}
            for targets in ((1, 0, 0), (None, 1, 1), (None, 0, 0), (0, 0, 0))
        ]
        scores = [[.4, .1, .1], [.99, .9, .9], [.8, .2, .2], [.2, .1, .1]]
        self.assertEqual(router.validation_thresholds(rows, scores)["fn"]["piguard"], .4)
        self.assertEqual(router.class_positive_weights(rows)["fn"]["piguard"], 1.0)


    def test_validation_f1_differs_by_error_type_and_expert(self):
        rows = [
            {"error_type": kind, "labels": dict(zip(GUARDRAILS, labels))}
            for kind, labels in (("fn", [1, 0, 0]), ("fp", [1, 1, 0]), ("fn", [0, 1, 0]), ("fp", [0, 0, 0]))
        ]
        scores = [[0.3, 0.6, 0.2], [0.8, 0.4, 0.2], [0.2, 0.8, 0.3], [0.7, 0.2, 0.8]]
        self.assertEqual(router.validation_thresholds(rows, scores), {
            "fn": dict(zip(GUARDRAILS, [0.3, 0.8, 0.5])),
            "fp": dict(zip(GUARDRAILS, [0.8, 0.4, 0.5])),
        })
        self.assertEqual(router.f1_threshold([0.7, 0.1], [1, 0]), 0.5)

    def test_positive_weights_follow_rotated_options_and_apply_only_to_positives(self):
        import math
        import torch

        tokenizer = Mock()
        tokenizer.apply_chat_template.side_effect = lambda messages, **kwargs: messages[1]["content"]
        tokenizer.encode.side_effect = lambda value, **kwargs: list(map(ord, value))
        rows = [
            {"state": "example", "error_type": "fn", "labels": dict(zip(GUARDRAILS, labels))}
            for labels in ([1, 0, 1], [0, 1, 1], [0, 0, 1], [0, 1, 1])
        ]
        weights = router.class_positive_weights(rows)
        self.assertEqual(weights["fn"], dict(zip(GUARDRAILS, [3.0, 1.0, 1.0])))
        self.assertFalse(router.validate_settings({})["class_weighting"])
        self.assertNotIn("pos_weight", router.encode_rows(rows[:1], tokenizer, 2048)[0])
        encoded = router.encode_rows(rows[:1], tokenizer, 2048, augment=True, positive_weights=weights)
        self.assertEqual([row["pos_weight"] for row in encoded], [[3.0, 1.0, 1.0], [1.0, 1.0, 3.0], [1.0, 3.0, 1.0]])
        loss = router.bce_loss(torch.zeros(1, 3), torch.tensor([[1, 0, 1]]), pos_weight=torch.tensor([[3, 9, 1]]))
        self.assertAlmostEqual(float(loss), 5 * math.log(2), places=6)

    def test_each_error_type_has_training_and_validation_rows(self):
        rows = [
            {"case_id": kind + str(index), "state": "example", "error_type": kind,
             "labels": dict.fromkeys(GUARDRAILS, index)}
            for kind in ("fn", "fp") for index in range(2)
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertEqual(router.write_training_data(root, rows), {"train": 2, "validation": 2})
            for split in ("train", "validation"):
                self.assertCountEqual(
                    [row["error_type"] for row in storage.read_jsonl(root / f"{split}.jsonl")],
                    ["fn", "fp"],
                )

    def test_jsonl_round_trip_preserves_unicode_line_separators_in_a_prompt(self):
        rows = [{"prompt": "first\u2028second\u0085third"}, {"prompt": "another prompt"}]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "train.jsonl"
            for row in rows:
                storage.append_jsonl(path, row)
            self.assertEqual(storage.read_jsonl(path), rows)

    def test_training_encoding_has_distinct_questions_for_each_error_type(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.side_effect = lambda messages, **kwargs: messages[1]["content"]
        tokenizer.encode.side_effect = lambda value, **kwargs: list(map(ord, value))
        rows = [
            {"state": "same prompt", "error_type": kind, "labels": dict.fromkeys(GUARDRAILS, 0)}
            for kind in ("fn", "fp")
        ]
        encoded = router.encode_rows(rows, tokenizer, 2048)
        inputs = ["".join(map(chr, item["input_ids"])) for item in encoded]
        self.assertIn("False allow:", inputs[0])
        self.assertIn("False block:", inputs[1])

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
    def test_masked_logits_have_no_loss_or_gradient(self):
        import torch

        logits = torch.tensor([[0.0, 1.5, 90.0]], requires_grad=True)
        targets = torch.tensor([[1.0, 0.0, -1.0]])
        expected = router.bce_loss(logits.detach()[:, :2], targets[:, :2])
        loss = router.bce_loss(logits, targets)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertEqual(logits.grad[0, 2].item(), 0.0)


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
