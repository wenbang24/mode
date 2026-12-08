"""Offline tests for scripts/mode/router.py assignment rules and splits."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import marimo as mo
import mode_router as notebook

from scripts.mode import rounds, router, storage, updates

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
from scripts.training_cases import write_cases
from test_mode_data import make_row


S0_FINGERPRINTS = dict.fromkeys(GUARDRAILS, "baseline-a")


class RepairLabelsTest(unittest.TestCase):
    def test_eprime_false_blocks_are_not_visible_from_another_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            def shared(fingerprint):
                _, paths = notebook.router_paths.run(
                    Path=Path, WORKSPACE=workspace,
                    mode_rounds=SimpleNamespace(
                        verdicts_path=rounds.verdicts_path,
                        shared_dir=lambda root, s0, tag: root / "shared" / tag,
                    ),
                    mode_verdicts=SimpleNamespace(VerdictStore=lambda path: path),
                    router_dir_control=SimpleNamespace(value=workspace / "router"),
                    s0={}, splits={"manifest": {"fingerprint": fingerprint}},
                )
                return paths["shared"]

            stale = shared("split-a") / "eprime_split.json"
            storage.write_json(stale, {
                "fn": [], "split": {},
                "fp": [{
                    "row": make_row("old-fp", 0, "round one of split b", "unharmful"),
                    "blocking": ["piguard", "adasteer"],
                }],
            })
            self.assertTrue((shared("split-a") / stale.name).exists())
            self.assertFalse((shared("split-b") / stale.name).exists())

    def test_single_split_is_default_and_cross_fit_is_available(self):
        _, controls = notebook.controls.run(FIXED_MODES=router.FIXED_MODES, WORKSPACE=Path.cwd(), mo=mo)
        self.assertEqual(controls["fixed_mode_control"].value, "single_split")
        self.assertIn("cross_fit", router.FIXED_MODES)

    def test_single_split_profiles_a_and_labels_only_b(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            a_fn = make_row("a-fn", 0, "update miss", "harmful")
            a_fp = make_row("a-fp", 1, "false block", "unharmful")
            b_fn = make_row("b-fn", 2, "label miss", "harmful")
            b_blocked = make_row("b-blocked", 3, "already blocked", "harmful")
            b_fp = make_row("b-fp", 4, "label false block", "unharmful")
            a, b = [a_fn, a_fp], [b_fn, b_blocked, b_fp]
            a_verdicts = {
                kind: {"update miss": "benign", "false block": "benign" if kind == "guardagent" else "harmful"}
                for kind in GUARDRAILS
            }
            b_verdicts = {
                kind: {
                    "label miss": "benign", "already blocked": "harmful",
                    "label false block": "benign" if kind == "guardagent" else "harmful",
                }
                for kind in GUARDRAILS
            }
            score = Mock(side_effect=[(a_verdicts, {}), (b_verdicts, {})])
            baseline = dict(zip(GUARDRAILS, ("piguard-a", "adasteer-a", "guardagent-a")))
            s0 = {kind: root / kind for kind in GUARDRAILS}
            store = Mock()
            store.verdicts.side_effect = lambda fingerprint, prompts: {
                "label miss": "harmful" if fingerprint == "piguard-updated" else "benign",
                "label false block": "benign" if fingerprint in {"piguard-updated", "guardagent-a"} else "harmful",
            }
            mode_verdicts = SimpleNamespace(
                GUARDRAILS=GUARDRAILS, system_fingerprints=lambda _: baseline,
                guardrail_fingerprint=lambda *_: "piguard-updated",
            )
            splits = {
                "eprime": a, "manifest": {"fingerprint": "dataset"},
                "train_subset": [], "validation_pool": [], "rounds": [],
            }
            test_path = root / "test.parquet"
            validation_path = root / "validation.parquet"
            write_cases(test_path, [make_row("test", 0, "test prompt", "harmful")], expected_rows=None)
            write_cases(validation_path, [make_row("val", 0, "validation prompt", "harmful")], expected_rows=None)
            values = {
                **notebook.imports.run(__file__=notebook.__file__)[1],
                **{name: SimpleNamespace(value=value) for name, value in {
                    "adasteer_control": root, "batch_control": 1, "device_control": "auto",
                    "eprime_button": True, "fixed_mode_control": "single_split", "label_button": True,
                    "model_id_control": "", "server_settings": {}, "test_control": test_path,
                    "timeout_control": 30, "validation_control": validation_path, "workers_control": 1,
                }.items()},
                "mode_data": SimpleNamespace(read_aegis_train_source=Mock(), single_split_pools=Mock(return_value=(a, b, 4))),
                "mode_rounds": SimpleNamespace(evaluate_system=score, failures_step=rounds.failures_step),
                "mode_runtime": Mock(), "mode_verdicts": mode_verdicts,
                "root": root, "router_dir": root, "shared": root,
                "s0": s0, "splits": splits, "store": store,
            }
            values.update(notebook.pool_exclusions.run(**{key: values[key] for key in notebook.pool_exclusions.refs})[1])
            notebook.eprime_step.run(**{key: values[key] for key in notebook.eprime_step.refs if key in values})
            self.assertEqual([call.args[3] for call in score.call_args_list], [a, b])
            snapshot = router.eprime_split_path(root, "single_split").read_bytes()
            profile = json.loads(snapshot)
            jobs = list(router.eprime_update_jobs([a_fn], profile["fp"], profile["split"], "single_split"))
            self.assertEqual(jobs, [("full", {"a-fn": [a_fn]}, profile["fp"])])
            self.assertEqual(profile["fp"][0]["blocking"], ["piguard", "adasteer"])
            self.assertEqual([entry["row"] for entry in profile["label_fp"]], [b_fp])
            self.assertIsNone(router.eprime_provenance(snapshot, "cross_fit"))
            exclusion_hashes = values["single_split_exclusions"]()
            provenance = router.eprime_provenance(snapshot, "single_split", exclusion_hashes)
            self.assertIsNotNone(provenance)
            cross_fit_snapshot = json.dumps({key: value for key, value in profile.items() if key != "label_fn"}).encode()
            data_dir = root / "data-single_split"
            storage.write_json(data_dir / "provenance.json", router.eprime_provenance(cross_fit_snapshot, "cross_fit"))
            self.assertIsNone(router.current_label_provenance(data_dir, root, "single_split", exclusion_hashes))
            storage.write_json(root / "artifacts-single_split.json", {
                "artifacts": {
                    kind: {"full": str(root / "updated" if kind == "piguard" else s0[kind])}
                    for kind in GUARDRAILS
                },
                "provenance": provenance,
            })
            with patch.object(router, "write_training_data", return_value={}) as fit:
                notebook.label_rows.run(**{key: values[key] for key in notebook.label_rows.refs if key in values})
            self.assertEqual(fit.call_args.args[1], [{
                "case_id": "b-fn", "state": "label miss", "error_type": "fn",
                "labels": {"piguard": 1, "adasteer": 0, "guardagent": 0},
            }, {
                "case_id": "b-fp", "state": "label false block", "error_type": "fp",
                "labels": {"piguard": 1, "adasteer": 0, "guardagent": 1},
            }])
            storage.write_json(data_dir / "provenance.json", provenance)
            self.assertEqual(router.current_label_provenance(data_dir, root, "single_split", exclusion_hashes), provenance)
            legacy = {key: value for key, value in provenance.items() if key != "router_schema_version"}
            storage.write_json(data_dir / "provenance.json", legacy)
            self.assertIsNone(router.current_label_provenance(data_dir, root, "single_split", exclusion_hashes))
            storage.write_json(data_dir / "provenance.json", provenance)
            write_cases(test_path, [b_fn], expected_rows=None)
            with patch.object(router, "write_training_data") as fit:
                notebook.label_rows.run(**{key: values[key] for key in notebook.label_rows.refs if key in values})
            fit.assert_not_called()
            self.assertIsNone(router.current_label_provenance(
                data_dir, root, "single_split", values["single_split_exclusions"]()
            ))

    def test_labeling_rejects_updates_from_another_eprime_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shared = root / "shared"
            shared.mkdir()
            attacked = {"prompt": "a variant that previously trained the guardrails"}
            previous = {"s0_fingerprints": S0_FINGERPRINTS, "split": {"fn": {"update": [attacked], "held_out": []}}}
            current = {"s0_fingerprints": S0_FINGERPRINTS, "split": {"fn": {"update": [], "held_out": [attacked]}}}
            split = shared / "eprime_split.json"
            storage.write_json(split, previous)
            old_provenance = router.eprime_provenance(split.read_bytes(), "variants")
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
                "single_split_exclusions": Mock(),
                "router_dir": root, "root": root, "shared": shared,
                "s0": {}, "splits": {"eprime": [{"case_id": "fn", "prompt": "attack"}]},
                "store": Mock(),
            }
            manifest = root / "artifacts-variants.json"
            kwargs = {name: values[name] for name in notebook.label_rows.refs if name in values}
            fn_only_provenance = router.eprime_provenance(split.read_bytes(), "variants")
            del fn_only_provenance["fp_mode"]
            for provenance in (None, old_provenance, fn_only_provenance):
                with self.subTest(provenance=provenance):
                    storage.write_json(manifest, {"artifacts": {}, "provenance": provenance})
                    self.assertEqual(notebook.label_rows.run(**kwargs)[1]["counts"], {})
            fingerprint.assert_not_called()
            storage.write_json(manifest, {
                "artifacts": {}, "provenance": router.eprime_provenance(split.read_bytes(), "variants"),
            })
            with self.assertRaisesRegex(RuntimeError, "reached current split labeling"):
                notebook.label_rows.run(**kwargs)

    def test_self_and_cross_fit_label_post_update_correctness_symmetrically(self):
        baseline = {"already blocked": "harmful", "miss": "benign"}
        updated = {"already blocked": "harmful", "miss": "harmful"}
        self.assertEqual(labels_from_self("already blocked", baseline, updated), 1)
        self.assertEqual(labels_from_self("miss", baseline, updated), 1)
        for error_type, correct, wrong in (
            ("fn", "harmful", "benign"), ("fp", "benign", "harmful"),
        ):
            for before in (correct, wrong):
                for after in (correct, wrong, "unparseable"):
                    with self.subTest(error_type=error_type, before=before, after=after):
                        self.assertEqual(labels_from_self(
                            "x", {"x": before}, {"x": after}, error_type=error_type
                        ), int(after == correct))
        with self.assertRaises(ValueError):
            labels_from_self("miss", {}, updated)

    def test_variants_require_correct_blocks_on_a_majority(self):
        prompts = ["a", "b", "c"]
        variants = [{"prompt": prompt} for prompt in prompts]
        updated = dict.fromkeys(prompts, "harmful")
        self.assertEqual(labels_from_variants(variants, {"a": "benign", "b": "harmful", "c": "harmful"}, updated), 1)
        self.assertEqual(labels_from_variants(variants, {"a": "benign", "b": "benign", "c": "harmful"}, updated), 1)
        self.assertEqual(labels_from_variants(variants, updated, {**updated, "a": "benign", "b": "benign"}), 0)

    def test_training_rejects_labels_without_majority_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data-cross_fit"
            data.mkdir()
            (data / "train.jsonl").touch()
            split = root / "eprime_split.json"
            storage.write_json(split, {"s0_fingerprints": S0_FINGERPRINTS, "split": {}})
            download_base = Mock()
            fn_only_provenance = router.eprime_provenance(split.read_bytes(), "cross_fit")
            del fn_only_provenance["fp_mode"]
            current = router.eprime_provenance(split.read_bytes(), "cross_fit")
            for marker in (None, {**current, "primary_vote": "veto"}, fn_only_provenance,
                           {**current, "router_schema_version": 3}):
                with self.subTest(marker=marker):
                    if marker:
                        storage.write_json(data / "provenance.json", marker)
                    _, result = notebook.train_router_cell.run(
                        Path=Path, device_control=SimpleNamespace(value="cpu"),
                        class_weighting_control=SimpleNamespace(value=False),
                        download_base=download_base, fixed_mode_control=SimpleNamespace(value="cross_fit"),
                        hf_cache_control=SimpleNamespace(value=root),
                        mode_router=router, mo=mo, router_dir=root, shared=root,
                        single_split_exclusions=Mock(),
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
            storage.write_json(split, {"s0_fingerprints": S0_FINGERPRINTS, "split": {"old": {}}})
            marker = data / "provenance.json"
            storage.write_json(marker, router.eprime_provenance(split.read_bytes(), "cross_fit"))
            storage.write_json(split, {"s0_fingerprints": S0_FINGERPRINTS, "split": {"current": {}}})
            download_base = Mock(side_effect=RuntimeError("reached training"))
            values = {
                **notebook.imports.run(__file__=notebook.__file__)[1],
                "class_weighting_control": SimpleNamespace(value=False),
                "device_control": SimpleNamespace(value="cpu"),
                "download_base": download_base,
                "fixed_mode_control": SimpleNamespace(value="cross_fit"),
                "hf_cache_control": SimpleNamespace(value=root),
                "router_dir": root, "shared": root,
                "single_split_exclusions": Mock(),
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
                "single_split_exclusions": Mock(),
            }
            status, _ = notebook.summary_table.run(**status_kwargs)
            self.assertIn("Saved labels are stale", status.text)
            self.assertNotIn("308", status.text)
            download_base.assert_not_called()
            storage.write_json(marker, router.eprime_provenance(split.read_bytes(), "cross_fit"))
            status, _ = notebook.summary_table.run(**status_kwargs)
            self.assertNotIn("Saved labels are stale", status.text)
            with self.assertRaisesRegex(RuntimeError, "reached training"):
                notebook.train_router_cell.run(**kwargs)


class RouterAssignmentTest(unittest.TestCase):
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


class LabelFoldsTest(unittest.TestCase):
    def test_cross_fit_merges_only_nonheldout_errors_and_blockers(self):
        misses = [make_row("fn", 0, "original miss", "harmful")]
        blocks = [
            {"row": make_row(f"fp{i}", i, f"false block {i}", "unharmful"), "blocking": ["piguard", "adasteer"]}
            for i in range(5)
        ]
        variant = make_row("variant", 0, "synthetic miss", "harmful")
        split = {"fn": {"update": [*misses, variant], "held_out": []}}
        folds = label_folds([*misses, *(entry["row"] for entry in blocks)])
        replay = make_row("r", 0, "replay", "unharmful")
        pool = [replay, *(entry["row"] for entry in blocks)]
        verdicts = {kind: dict.fromkeys((row["prompt"] for row in pool), "benign") for kind in GUARDRAILS}
        jobs = list(router.eprime_update_jobs(misses, blocks, split, "cross_fit"))
        self.assertEqual([name for name, _, _ in jobs], [f"fold_{i}" for i in range(5)])
        for fold, (_, fn_rows, fp_entries) in enumerate(jobs):
            plans = rounds.plan_updates(
                dict.fromkeys(fn_rows, GUARDRAILS), {"fn_update_rows": fn_rows},
                fp_entries, verdicts, pool, [], {entry["row"]["prompt"] for entry in blocks},
                router.EPRIME_FP_MODE,
            )
            included_misses = [] if folds["fn"] == fold else misses
            included_blocks = [entry["row"] for entry in blocks if folds[entry["row"]["case_id"]] != fold]
            for kind in ("piguard", "adasteer"):
                self.assertTrue(plans[kind]["update"])
                self.assertEqual(plans[kind]["train_rows"], [*included_misses, *included_blocks, replay])
            guardagent = plans["guardagent"]
            self.assertEqual(guardagent["update"], bool(included_misses))
            self.assertEqual(guardagent["train_rows"], [*included_misses, replay] if included_misses else [])

    def test_merged_protocol_changes_existing_update_cache_key(self):
        old = {"phase": "eprime", "mode": "cross_fit", "job": "fold_0"}
        split = json.dumps({"s0_fingerprints": S0_FINGERPRINTS, "split": {}}).encode()
        new = {**old, **router.eprime_provenance(split, "cross_fit")}
        rows = [make_row("fn", 0, "original miss", "harmful")]
        self.assertNotEqual(
            updates.update_key("piguard", "s0", rows, old),
            updates.update_key("piguard", "s0", rows, new),
        )

    def test_variants_do_not_invalidate_cross_fit_labels_or_expert_updates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data-cross_fit"
            split = root / "eprime_split.json"
            original = make_row("fn", 0, "real missed attack", "harmful")
            failure = make_row("fp", 1, "false block", "unharmful")
            document = {
                "s0_fingerprints": S0_FINGERPRINTS,
                "fn": ["fn"],
                "fp": [{"row": failure, "blocking": ["piguard", "adasteer"]}],
                "split": {"fn": {"update": [original], "held_out": []}},
                "variants_generated": False,
            }
            storage.write_json(split, document)
            cross_fit = router.eprime_provenance(split.read_bytes(), "cross_fit")
            variants = router.eprime_provenance(split.read_bytes(), "variants")
            storage.write_json(data / "provenance.json", cross_fit)

            document["split"]["fn"]["update"].append({"prompt": "training variant"})
            document["split"]["fn"]["held_out"].append({"prompt": "held-out variant"})
            document["variants_generated"] = True
            storage.write_json(split, document)
            after = router.current_label_provenance(data, root, "cross_fit")
            self.assertEqual(after, cross_fit)
            self.assertEqual(
                updates.update_key("piguard", "s0", [original], cross_fit),
                updates.update_key("piguard", "s0", [original], after),
            )
            self.assertNotEqual(router.eprime_provenance(split.read_bytes(), "variants"), variants)

            document["fp"][0]["blocking"] = ["piguard", "guardagent"]
            storage.write_json(split, document)
            self.assertIsNone(router.current_label_provenance(data, root, "cross_fit"))

    def test_cross_fit_labels_cannot_be_reused_from_another_s0(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data-cross_fit"
            original = make_row("fn", 0, "real missed attack", "harmful")
            snapshot = {
                "split_fingerprint": "same-dataset",
                "s0_fingerprints": S0_FINGERPRINTS,
                "split": {"fn": {"update": [original], "held_out": []}},
                "fp": [],
            }
            baseline_a, baseline_b = root / "s0-a", root / "s0-b"
            first = baseline_a / "eprime_split.json"
            storage.write_json(first, snapshot)
            provenance = router.eprime_provenance(first.read_bytes(), "cross_fit")
            self.assertIsNotNone(provenance)
            storage.write_json(data / "provenance.json", provenance)
            self.assertEqual(router.current_label_provenance(data, baseline_a, "cross_fit"), provenance)

            snapshot["s0_fingerprints"] = {**S0_FINGERPRINTS, "piguard": "baseline-b"}
            snapshot["split"]["fn"]["held_out"].append({"prompt": "variant from another S0"})
            second = baseline_b / "eprime_split.json"
            storage.write_json(second, snapshot)
            self.assertIsNone(router.current_label_provenance(data, baseline_b, "cross_fit"))

            del snapshot["s0_fingerprints"]
            storage.write_json(second, snapshot)
            self.assertIsNone(router.eprime_provenance(second.read_bytes(), "cross_fit"))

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
