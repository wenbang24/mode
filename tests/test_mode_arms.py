"""Offline tests for FN assignment arms and per-guardrail update sets."""

import json
import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import marimo as mo
import mode_round0
import mode_rounds

from scripts.mode import arms, data, generator, guardagent, rounds, router, runtime, verdicts
from scripts.mode.arms import (
    ARMS,
    ASSIGNMENTS,
    arm_slug,
    fixed_assignment,
    fixed_system,
    fixed_update_fps,
    random_assignment,
)
from scripts.mode.replay import dedupe_rows, update_sets
from scripts.training_cases import normalize_prompt
from tests.test_mode_data import make_row


def key_of(row):
    return normalize_prompt(row["prompt"])


class ArmAssignmentTest(unittest.TestCase):
    def setUp(self):
        self.keys = ["alpha", "beta", "gamma"]

    def test_rq1_notebook_selects_only_fixed_arms(self):
        _, defs = mode_rounds.controls.run(
            ASSIGNMENTS=ASSIGNMENTS, WORKSPACE=Path.cwd(), generator=generator, mo=mo, mode_arms=arms
        )
        with TemporaryDirectory() as temp:
            workspace = Path(temp)
            _, paths = mode_round0.paths.run(WORKSPACE=workspace, generator=generator)
            self.assertNotEqual(paths["s0_dir"], workspace / "artifacts/mode/systems/S0")
            self.assertEqual(paths["s0_dir"], generator.s0_dir(workspace))
        self.assertEqual(defs["s0_control"].value, str(generator.s0_dir(Path.cwd())))
        self.assertEqual(defs["arms_control"].value, ["none", "P", "A", "G", "PA", "PG", "AG", "PAG"])
        self.assertEqual(defs["fp_mode_control"].value, "fn_fp_merged")
        self.assertEqual(defs["ga_mode_control"].value, "aider")
        self.assertTrue(defs["adasteer_cutoff_control"].value)
        self.assertFalse(defs["adasteer_hd_refit_control"].value)
        self.assertEqual(defs["ada_experiment_control"].value, [])
        self.assertFalse(defs["ga_accept_control"].value)
        self.assertFalse(defs["ga_neighbors_control"].value)
        self.assertEqual(defs["ga_effort_control"].value, "default")
        self.assertEqual(defs["ga_update_timeout_control"].value, 0)

    def test_batch_driver_passes_content_blind_approver(self):
        train = [make_row("a", 0, "alpha", "harmful")]
        candidate = Path("candidate")

        def run_round(ctx, arm, fp_mode, index):
            ctx["guardagent_approver"](candidate)
            return {"status": "done"}

        with (
            patch.dict("os.environ", {}, clear=True),
            patch.object(arms, "ASSIGNMENTS", {"G": ASSIGNMENTS["G"]}),
            patch.object(data, "resolve_split_dir"),
            patch.object(data, "assert_disjoint"),
            patch.object(data, "assert_s0_fitting_split"),
            patch.object(data, "load_splits", return_value={"rounds": [[]], "train_subset": train}),
            patch.object(verdicts, "load_system", return_value={"adasteer": "s0"}),
            patch.object(verdicts, "VerdictStore"),
            patch.object(rounds, "make_updaters"),
            patch.object(rounds, "round_is_cached", side_effect=[False, True]),
            patch.object(rounds, "run_round", side_effect=run_round),
            patch.object(runtime, "release_models"),
            patch.object(guardagent, "auto_approve_update") as approve,
            patch("scripts.experts.adasteer_bundle.verify_bundle"),
            patch("scripts.experts.adasteer_bundle.bundle_tune_rows"),
            patch("scripts.local_judge.LocalJudgeServer"),
            patch("scripts.training_cases.read_cases"),
            patch.object(Path, "write_text"),
        ):
            result = runpy.run_path(str(Path(mode_rounds.__file__).with_name("run_rq1.py")))
        self.assertEqual(result["status"], {"G-fn_fp_merged/r1": "done (cached)"})
        approve.assert_called_once_with(
            candidate, train, api_base=result["api"], model=result["model"],
            timeout=result["timeout"], progress=result["log"],
        )

    def test_rq2_notebook_passes_checkpoint_and_matches_random_budget(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text("{}")
            weights = checkpoint / "model.safetensors"
            weights.write_bytes(b"router A")
            router_sha256 = rounds.router_checkpoint_sha256(checkpoint)
            runtime = Mock()
            runtime.LazyRouter.return_value.stateful = False
            approval = Mock()
            train = [make_row("a", 0, "alpha", "harmful")]
            fp = [{"row": make_row("b", 1, "beta", "unharmful"), "blocking": ["piguard", "guardagent"]}]
            missed = [{"row": train[0], "verdicts": {
                "piguard": "unparseable", "adasteer": "benign", "guardagent": "harmful",
            }}]
            runtime.LazyRouter.return_value.predict.side_effect = lambda prompt, *, error_type, wrong_votes: {
                "assignment": router.router_assignment(
                    {"piguard": 0.2, "adasteer": 0.49 if error_type == "fn" else 0.9, "guardagent": 0.3},
                    wrong_votes=wrong_votes,
                )
            }
            controls = {
                "arms_control": ["random", "all_on", "fp_only", "no_update"],
                "router_checkpoint_control": str(checkpoint),
                "device_control": "cuda", "fp_mode_control": "fn_fp_merged",
                "run_button": True,
            }

            def run_round(ctx, arm, fp_mode, index):
                self.assertEqual(fp_mode, "fn_fp_merged")
                self.assertIs(ctx["router"], runtime.LazyRouter.return_value)
                if arm == "router":
                    ctx["guardagent_approver"](Path("candidate"))
                    assignment = rounds.assign_fn(arm, missed, router=ctx["router"], round_index=index)
                    pairs = rounds.assignment_pair_count(assignment)
                    self.assertEqual(assignment, {"alpha": ["adasteer"]})
                    routed_fp = rounds.assign_fp(arm, fp, router=ctx["router"], round_index=index)
                    self.assertEqual(routed_fp, [{**fp[0], "blocking": ["adasteer"]}])
                    directory = rounds.arm_round_dir(root, arm_slug(arm, fp_mode, ctx["router_sha256"]), index)
                    budget = {"pairs": pairs, "fp_pairs": sum(len(entry["blocking"]) for entry in routed_fp)}
                    for file, content in (("assign/assignment.json", json.dumps(budget)), ("measure/measures.json", "{}")):
                        path = directory / file
                        path.parent.mkdir(parents=True)
                        path.write_text(content)
                elif arm == "random":
                    self.assertEqual(ctx["router_pairs"](index), 1)
                    assignment = rounds.assign_fn(arm, missed, router_pairs=ctx["router_pairs"](index), round_index=index)
                    self.assertEqual(rounds.assignment_pair_count(assignment), 1)
                    self.assertEqual(ctx["router_fp_pairs"](index), 1)
                    sampled = rounds.assign_fp(arm, fp, router_pairs=ctx["router_fp_pairs"](index), round_index=index)
                    self.assertEqual(len(sampled[0]["blocking"]), 1)
                    self.assertLessEqual(set(sampled[0]["blocking"]), set(arms.GUARDRAILS))
                    directory = rounds.arm_round_dir(root, arm_slug(arm, fp_mode, ctx["router_sha256"]), index)
                    path = directory / "measure/measures.json"
                    path.parent.mkdir(parents=True)
                    path.write_text("{}")
                return {"status": "done"}

            defaults = mode_rounds.controls.run(
                ASSIGNMENTS=ASSIGNMENTS, WORKSPACE=root, generator=generator, mo=mo, mode_arms=arms
            )[1]
            calibration = [make_row("c", 2, "calibration", "harmful"),
                           make_row("d", 3, "calibration benign", "unharmful")]
            round_data = Mock()
            round_data.reserve_cutoff_calibration.return_value = (calibration, [])
            with (
                patch.object(rounds, "make_updaters") as make_updaters,
                patch.object(rounds, "run_round", side_effect=run_round) as run,
            ):
                _, defs = mode_rounds.run_arms.run(
                    **{name: SimpleNamespace(value=value) for name, value in controls.items()},
                    ada_experiment_control=SimpleNamespace(value=["a1", "a2"]),
                    ga_accept_control=SimpleNamespace(value=True),
                    ga_calibration_control=SimpleNamespace(value=""),
                    ga_experiment_control=SimpleNamespace(value=[]),
                    ga_spend_control=SimpleNamespace(value=0),
                    ga_effort_control=SimpleNamespace(value="high"),
                    ga_miss_limit_control=SimpleNamespace(value=2),
                    ga_neighbors_control=SimpleNamespace(value=True),
                    ga_update_timeout_control=SimpleNamespace(value=600),
                    adasteer_cutoff_control=defaults["adasteer_cutoff_control"],
                    adasteer_hd_refit_control=defaults["adasteer_hd_refit_control"],
                    updater_preset_control=defaults["updater_preset_control"],
                    ga_flip_cap_control=SimpleNamespace(value=5),
                    ga_mode_control=SimpleNamespace(value="aider"),
                    mode_data=round_data,
                    **{name: SimpleNamespace(value=".") for name in (
                        "adasteer_control", "model_id_control", "upstream_control", "validation_control"
                    )},
                    **{name: SimpleNamespace(value=1) for name in (
                        "batch_control", "ga_batch_control", "timeout_control", "workers_control"
                    )},
                    GENERATION_SYSTEM_PROMPT="", HARM_SYSTEM_PROMPT="",
                    Path=Path, aegis_test=[], aegis_validation=[], bundle_tune_rows=Mock(),
                    generator=SimpleNamespace(
                        API_BASE=generator.API_BASE, MODEL=generator.MODEL, api_key=lambda: "fixture-key",
                    ),
                    json=json, mode_arms=arms, mode_guardagent=approval, mode_rounds=rounds,
                    mode_runtime=runtime, mode_verdicts=Mock(),
                    os=Mock(), positive_timeout=float, request_json=Mock(), root=root,
                    s0={"adasteer": "s0"}, splits={"rounds": [[]], "train_subset": train}, store=None,
                    verify_bundle=Mock(return_value={"verdict_mode": "forced_choice"}),
                )
            self.assertIs(make_updaters.call_args.kwargs["adasteer_cutoff_calibration_rows"], calibration)
            self.assertFalse(make_updaters.call_args.kwargs["adasteer_hd_refit"])
            self.assertTrue(make_updaters.call_args.kwargs["adasteer_alternate_cutoff"])
            self.assertTrue(make_updaters.call_args.kwargs["adasteer_joint_fp_search"])
            self.assertEqual(make_updaters.call_args.kwargs["guardagent_new_replay_misses"], 2)
            self.assertEqual(make_updaters.call_args.kwargs["guardagent_reasoning_effort"], "high")
            self.assertEqual(make_updaters.call_args.kwargs["ga_timeout"], 600)
            self.assertTrue(run.call_args.args[0]["guardagent_fp_neighbors"])
            self.assertFalse(run.call_args.args[0]["adasteer_hd_refit"])
            args, options = approval.auto_approve_update.call_args
            self.assertEqual(args, (Path("candidate"), calibration))
            self.assertEqual(options["cutoff_split"], "calibration")
            self.assertEqual((options["api_base"], options["model"], options["timeout"]),
                             ("https://openrouter.ai/api/v1", "meta/muse-ember-1.1", 600))
            runtime.LazyRouter.assert_called_once_with(checkpoint, "cuda", checkpoint_sha256=router_sha256)
            self.assertEqual([call.args[1] for call in run.call_args_list], ["router", "random", "all_on", "fp_only", "no_update"])
            self.assertTrue(all(result["status"] == "done" for result in defs["results"]))
            weights.write_bytes(b"router B")
            new_sha = rounds.router_checkpoint_sha256(checkpoint)
            self.assertNotEqual(new_sha, router_sha256)
            for arm in ("router", "random"):
                self.assertTrue(rounds.round_is_cached(root, arm, "fn_fp_merged", 1, router_sha256))
                self.assertFalse(rounds.round_is_cached(root, arm, "fn_fp_merged", 1, new_sha))
            self.assertEqual(rounds.assign_fn("all_on", missed, round_index=1),
                             {"alpha": ["piguard", "adasteer", "guardagent"]})
            self.assertEqual(arms.singleton_requirements("all_on"), ())
            self.assertEqual(rounds.assign_fp("all_on", fp, round_index=1), fp)
            self.assertEqual(rounds.assign_fp("P", fp, round_index=1), [{**fp[0], "blocking": ["piguard"]}])

    def test_legacy_router_and_random_round_caches_are_ignored(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for arm in ("router", "random"):
                for checkpoint in ("checkpoint", None):
                    old_slug = f"{arm}@{checkpoint}" if checkpoint else arm
                    old_measures = rounds.arm_round_dir(root, f"{old_slug}-fn_fp_merged", 1) / "measure/measures.json"
                    old_measures.parent.mkdir(parents=True)
                    old_measures.write_text("{}")
                    self.assertFalse(rounds.round_is_cached(root, arm, "fn_fp_merged", 1, checkpoint))
                    old_min_two = rounds.arm_round_dir(root, f"{old_slug}-min2-fn_fp_merged", 1) / "measure/measures.json"
                    old_min_two.parent.mkdir(parents=True)
                    old_min_two.write_text("{}")
                    self.assertFalse(rounds.round_is_cached(root, arm, "fn_fp_merged", 1, checkpoint))
                    old_blockers_only = rounds.arm_round_dir(
                        root, f"{old_slug}-min2-fp-blockers_minus_one-fn_fp_merged", 1
                    ) / "measure/measures.json"
                    old_blockers_only.parent.mkdir(parents=True)
                    old_blockers_only.write_text("{}")
                    self.assertFalse(rounds.round_is_cached(root, arm, "fn_fp_merged", 1, checkpoint))
                    old_replay = rounds.arm_round_dir(
                        root, f"{old_slug}-{arms.ROUTING_RULE}-fn_fp_merged", 1
                    ) / "measure/measures.json"
                    old_replay.parent.mkdir(parents=True)
                    old_replay.write_text("{}")
                    self.assertFalse(rounds.round_is_cached(root, arm, "fn_fp_merged", 1, checkpoint))

    def test_pre_replay_fix_baseline_results_are_ignored(self):
        for arm in ("P", "PA", "all_on"):
            with self.subTest(arm=arm), TemporaryDirectory() as temp:
                root = Path(temp)
                old_round = root / "arms" / "frozen-rq1-v2" / f"{arm}-fn_fp_merged" / "round_1"
                rounds.write_json(old_round / "measure/measures.json", {})
                rounds.write_json(old_round / "split/provenance.json", {})
                self.assertFalse(rounds.round_is_cached(root, arm, "fn_fp_merged", 1))

    def test_comparison_only_reads_current_round_recipe(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            old_round = root / "arms/frozen-rq1-v2/P-fn_fp_merged/round_1"
            current_round = rounds.arm_round_dir(root, arm_slug("P", "fn_fp_merged"), 1)
            for directory, value in ((old_round, 1), (current_round, 0)):
                rounds.write_json(directory / "measure/measures.json", {"system": {"asr": {"value": value}}})
            ui = Mock()
            mode_rounds.comparison.run(json=json, mode_rounds=rounds, mo=ui, root=root)
            ui.ui.table.assert_called_once_with([{"arm": "P-fn_fp_merged", "round": 1, "asr": 0}])

    def test_notebook_schedules_singletons_before_selected_compositions(self):
        for selected, approvals, expected, preset, hd_refit, verdict_mode in (
            (["PA", "P"], [], ["P", "A", "PA"], "legacy", False, "forced_choice"),
            (["PG"], ["candidate"], ["P", "G"], "two_sided_recalibrated", False, "forced_choice"),
            (["PA", "P"], [], ["P", "A", "PA"], "legacy", True, "forced_choice"),
            (["PA", "P"], [], ["P", "A", "PA"], "legacy", False, "generate"),
            (["PA", "P"], [], ["P", "A", "PA"], "two_sided_recalibrated", True, "generate"),
        ):
            with self.subTest(preset=preset, hd_refit=hd_refit, verdict_mode=verdict_mode), TemporaryDirectory() as temp:
                root = Path(temp)

                def run_round(ctx, arm, fp_mode, index):
                    if arm == "G":
                        return {"status": "pending_approvals", "pending_approvals": approvals}
                    checkpoint = rounds.arm_round_dir(root, arm_slug(arm, fp_mode), index) / "update/system.json"
                    checkpoint.parent.mkdir(parents=True)
                    checkpoint.write_text("{}")
                    return {"status": "done"}

                controls = {
                    "arms_control": selected, "device_control": "auto",
                    "router_checkpoint_control": "",
                    "fp_mode_control": "fn_only", "run_button": True,
                }
                calibration = [make_row("c", 2, "calibration", "harmful"),
                               make_row("d", 3, "calibration benign", "unharmful")]
                round_data = Mock()
                round_data.reserve_cutoff_calibration.return_value = (calibration, [])
                cutoff_control = SimpleNamespace(value=False)
                if verdict_mode == "generate":
                    _, defaults = mode_rounds.controls.run(
                        ASSIGNMENTS=ASSIGNMENTS, WORKSPACE=root, generator=generator, mo=mo, mode_arms=arms
                    )
                    cutoff_control = defaults["adasteer_cutoff_control"]
                verify_bundle = Mock(return_value={"verdict_mode": verdict_mode})
                with (
                    patch.object(rounds, "make_updaters") as make_updaters,
                    patch.object(rounds, "run_round", side_effect=run_round) as run,
                    patch.object(rounds.replay_mod, "PacketEncoder"),
                ):
                    _, defs = mode_rounds.run_arms.run(
                        **{name: SimpleNamespace(value=value) for name, value in controls.items()},
                        ada_experiment_control=SimpleNamespace(value=[]),
                        ga_accept_control=SimpleNamespace(value=False),
                        ga_calibration_control=SimpleNamespace(value=""),
                        ga_experiment_control=SimpleNamespace(value=[]),
                        ga_spend_control=SimpleNamespace(value=0),
                        ga_effort_control=SimpleNamespace(value="default"),
                        ga_miss_limit_control=SimpleNamespace(value=0),
                        ga_neighbors_control=SimpleNamespace(value=False),
                        ga_update_timeout_control=SimpleNamespace(value=0),
                        adasteer_cutoff_control=cutoff_control,
                        adasteer_hd_refit_control=SimpleNamespace(value=hd_refit),
                        updater_preset_control=SimpleNamespace(value=preset),
                        ga_flip_cap_control=SimpleNamespace(value=5),
                        ga_mode_control=SimpleNamespace(value="aider"),
                        mode_data=round_data,
                        **{name: SimpleNamespace(value=".") for name in (
                            "adasteer_control", "model_id_control", "upstream_control", "validation_control"
                        )},
                        **{name: SimpleNamespace(value=1) for name in (
                            "batch_control", "ga_batch_control", "timeout_control", "workers_control"
                        )},
                        GENERATION_SYSTEM_PROMPT="", HARM_SYSTEM_PROMPT="",
                        Path=Path, aegis_test=[], aegis_validation=[], bundle_tune_rows=Mock(),
                        generator=SimpleNamespace(
                            API_BASE=generator.API_BASE, MODEL=generator.MODEL, api_key=lambda: "fixture-key",
                        ),
                        json=json, mode_arms=arms, mode_guardagent=Mock(), mode_rounds=rounds,
                        mode_runtime=Mock(), mode_verdicts=Mock(),
                        os=Mock(), positive_timeout=float, request_json=Mock(), root=root,
                        s0={"adasteer": "s0"}, splits={"rounds": [[]], "train_subset": []},
                        store=None, verify_bundle=verify_bundle,
                    )
                two_sided = preset == "two_sided_recalibrated"
                expected_hd = hd_refit and verdict_mode == "forced_choice"
                cutoff_rows = calibration if verdict_mode == "forced_choice" and (two_sided or hd_refit) else None
                options = make_updaters.call_args.kwargs
                self.assertIs(options["adasteer_cutoff_calibration_rows"], cutoff_rows)
                self.assertIs(options["piguard_cutoff_calibration_rows"], calibration if two_sided else None)
                self.assertEqual(options["guardagent_calibration_rows"], calibration if two_sided else [])
                self.assertEqual(options["adasteer_hd_refit"], expected_hd)
                self.assertEqual(run.call_args.args[0]["adasteer_hd_refit"], expected_hd)
                if cutoff_rows is None and not two_sided:
                    round_data.reserve_cutoff_calibration.assert_not_called()
                self.assertEqual([call.args[1] for call in run.call_args_list], expected)
                self.assertEqual(defs["pending"], approvals)
                if approvals:
                    self.assertEqual(defs["results"][-1]["status"], "waiting for G-fn_only")

    def test_verdict_store_uses_only_optional_json_metadata(self):
        with TemporaryDirectory() as temp:
            workspace = Path(temp)
            majority = workspace / "artifacts/mode/frozen-experts/majority"
            s0 = workspace / "s0"
            s0.mkdir()
            bundle = s0 / "adasteer"
            bundle.mkdir()
            (s0 / "system.json").write_text(json.dumps({"adasteer": str(bundle)}))
            metadata = bundle / "bundle.json"

            def artifact_root(preset="legacy", ga_mode="full_rewrite", batch=16):
                _, paths = mode_rounds.verdict_store.run(
                    Path=Path, WORKSPACE=workspace, adasteer_cutoff_control=SimpleNamespace(value=True),
                    ada_experiment_control=SimpleNamespace(value=[]),
                    ga_accept_control=SimpleNamespace(value=False),
                    ga_effort_control=SimpleNamespace(value="default"),
                    ga_experiment_control=SimpleNamespace(value=[]),
                    ga_calibration_control=SimpleNamespace(value=""),
                    ga_spend_control=SimpleNamespace(value=0),
                    ga_miss_limit_control=SimpleNamespace(value=0),
                    ga_neighbors_control=SimpleNamespace(value=False),
                    ga_update_timeout_control=SimpleNamespace(value=0),
                    adasteer_hd_refit_control=SimpleNamespace(value=False),
                    ga_flip_cap_control=SimpleNamespace(value=5), ga_mode_control=SimpleNamespace(value=ga_mode),
                    ga_batch_control=SimpleNamespace(value=batch), timeout_control=SimpleNamespace(value=180),
                    generator=generator, json=json, mode_rounds=rounds, mode_verdicts=Mock(),
                    s0_control=SimpleNamespace(value=str(s0)), updater_preset_control=SimpleNamespace(value=preset),
                )
                return paths["root"]

            tag = "generator-" + generator.cache_tag(
                baseline=str(s0 / "system.json"), batch_size=16, timeout=180,
                variant_recipe="distinct-requests-v1",
            )
            self.assertEqual(artifact_root(), majority / "adasteer-cutoff-v1" / tag)
            self.assertNotEqual(artifact_root(), artifact_root(batch=8))
            metadata.write_text("invalid JSON")
            self.assertEqual(artifact_root(), majority / "adasteer-cutoff-v1" / tag)
            metadata.write_text(json.dumps({"verdict_mode": "forced_choice"}))
            self.assertEqual(artifact_root(), majority / "adasteer-cutoff-v1" / tag)
            metadata.write_text(json.dumps({"verdict_mode": "generate"}))
            self.assertEqual(artifact_root(), majority / tag)
            self.assertEqual(
                artifact_root("two_sided_recalibrated"),
                majority / "two-sided-recalibrated-v2-hd-off-no-adasteer-cutoff" / tag,
            )
            self.assertEqual(
                artifact_root("two_sided_recalibrated", ga_mode="aider"),
                majority / "two-sided-recalibrated-v2-hd-off-no-adasteer-cutoff" / "aider-v1-flips-5" / tag,
            )

    def test_arm_order(self):
        self.assertEqual(
            ARMS,
            ("none", "P", "A", "G", "PA", "PG", "AG", "PAG", "no_update", "router", "random", "all_on", "fp_only"),
        )

    def test_fixed_assignment(self):
        assignment = fixed_assignment("PG", self.keys)
        self.assertTrue(all(value == ["piguard", "guardagent"] for value in assignment.values()))
        self.assertEqual(arm_slug("PAG", "fn_only"), "PAG-fn_only")
        none = fixed_assignment("none", self.keys)
        self.assertTrue(all(value == [] for value in none.values()))

    def test_fp_only_requires_false_block_training(self):
        with self.assertRaisesRegex(ValueError, "fp_only requires fn_fp_merged"):
            arm_slug("fp_only", "fn_only")
        self.assertEqual(arm_slug("fp_only", "fn_fp_merged"), "fp_only-fn_fp_merged")

    def test_random_assignment_samples_pairs(self):
        minimums = dict.fromkeys(self.keys, 1)
        minimums[self.keys[0]] = 2
        assignment = random_assignment(minimums, 4, round_index=1, seed=42, error_type="fn")
        pairs = sum(len(value) for value in assignment.values())
        self.assertEqual(pairs, 4)
        again = random_assignment(minimums, 4, round_index=1, seed=42, error_type="fn")
        self.assertEqual(assignment, again)
        other = random_assignment(minimums, 4, round_index=2, seed=42, error_type="fn")
        self.assertNotEqual(assignment, other)
        with self.assertRaises(ValueError):
            random_assignment(minimums, len(self.keys) * 3 + 1, 1, error_type="fn")

    def test_random_false_blocks_prioritize_minimums_and_allow_all_guardrails(self):
        entries = [
            {"row": make_row("a", 0, "alpha", "unharmful"), "blocking": ["piguard", "guardagent"]},
            {"row": make_row("b", 1, "beta", "unharmful"), "blocking": list(arms.GUARDRAILS)},
        ]
        for budget in (2, 3, 6):
            routed = rounds.assign_fp("random", entries, router_pairs=budget, round_index=1)
            self.assertEqual([len(entry["blocking"]) for entry in routed], {
                2: [1, 1], 3: [1, 2], 6: [3, 3],
            }[budget])
        self.assertIn("adasteer", routed[0]["blocking"])

    def test_fixed_system_combines_only_named_checkpoints(self):
        s0 = dict(piguard="p0", adasteer="a0", guardagent="g0-approved")
        checkpoints = {
            "P": dict(piguard="p1", adasteer="old-a", guardagent="old-g"),
            "A": dict(piguard="old-p", adasteer="a1", guardagent="old-g"),
            "G": dict(piguard="old-p", adasteer="old-a", guardagent="g1"),
        }
        for arm, expected in {
            "P": ("p1", "a0", "g0-approved"),
            "A": ("p0", "a1", "g0-approved"),
            "PA": ("p1", "a1", "g0-approved"),
            "PG": ("p1", "a0", "g1"),
            "AG": ("p0", "a1", "g1"),
            "PAG": ("p1", "a1", "g1"),
            "none": ("p0", "a0", "g0-approved"),
        }.items():
            with self.subTest(arm=arm):
                self.assertEqual(
                    fixed_system(arm, s0, checkpoints.__getitem__),
                    dict(zip(s0, expected)),
                )


class UpdateSetsTest(unittest.TestCase):
    def setUp(self):
        self.fn_a = make_row("fn-a", 0, "shared attack", "harmful")
        self.fn_b = make_row("fn-b", 1, "another attack", "harmful")
        self.variant = make_row("v-a", 2, "shared attack variant", "harmful")
        self.fp_row = make_row("fp-1", 3, "benign blocked", "unharmful")
        self.fn_rows = {
            key_of(self.fn_a): [self.fn_a, self.variant],
            key_of(self.fn_b): [self.fn_b],
        }
        self.fp = [
            {"row": self.fp_row, "verdicts": {}, "blocking": ["piguard"]},
        ]

    def test_fn_only_assigns_fn(self):
        assignment = {key_of(self.fn_a): ["piguard"], key_of(self.fn_b): []}
        sets = update_sets(assignment, self.fn_rows, self.fp, {}, "fn_only")
        self.assertTrue(sets["piguard"]["update"])
        self.assertEqual(
            {row["case_id"] for row in sets["piguard"]["train_rows"]},
            {"fn-a", "v-a"},
        )
        self.assertFalse(sets["adasteer"]["update"])
        self.assertFalse(sets["guardagent"]["update"])
        # FP are ignored under fn_only.
        self.assertFalse(sets["piguard"]["fp_rows"])

    def test_fn_fp_merged_unions_fp(self):
        assignment = {key_of(self.fn_a): ["piguard"], key_of(self.fn_b): []}
        sets = update_sets(assignment, self.fn_rows, self.fp, {}, "fn_fp_merged")
        self.assertEqual(
            {row["case_id"] for row in sets["piguard"]["fp_rows"]}, {"fp-1"}
        )
        self.assertEqual(
            {row["case_id"] for row in sets["piguard"]["train_rows"]},
            {"fn-a", "v-a", "fp-1"},
        )
        self.assertFalse(sets["adasteer"]["update"])

    def test_none_arm_fn_fp_merged_is_fp_only(self):
        assignment = {key_of(self.fn_a): [], key_of(self.fn_b): []}
        sets = update_sets(assignment, self.fn_rows, self.fp, {}, "fn_fp_merged")
        self.assertTrue(sets["piguard"]["update"])  # FP only, no FN
        self.assertFalse(sets["piguard"]["fn_rows"])
        self.assertFalse(sets["adasteer"]["update"])
        # Under fn_only the none arm updates nothing.
        sets = update_sets(assignment, self.fn_rows, self.fp, {}, "fn_only")
        self.assertFalse(any(plan["update"] for plan in sets.values()))

    def test_fixed_plan_filters_unnamed_blockers_before_updates(self):
        entries = [{**self.fp[0], "blocking": ["piguard", "guardagent"]}]
        self.assertEqual(fixed_update_fps("none", entries), [])
        self.assertEqual(fixed_update_fps("A", entries), [])
        sets = update_sets(
            {}, self.fn_rows, fixed_update_fps("P", entries), {}, "fn_fp_merged"
        )
        self.assertEqual(sets["piguard"]["train_rows"], [self.fp_row])
        self.assertFalse(sets["guardagent"]["update"])
        self.assertEqual(entries[0]["blocking"], ["piguard", "guardagent"])

    def test_dedupe_by_normalized_prompt(self):
        dup = make_row("fn-dup", 4, "  SHARED   attack ", "harmful")
        assignment = {key_of(self.fn_a): ["piguard"], key_of(self.fn_b): ["piguard"]}
        fn_rows = {**self.fn_rows, key_of(self.fn_b): [self.fn_b, dup]}
        sets = update_sets(assignment, fn_rows, [], {}, "fn_only")
        prompts = [normalize_prompt(row["prompt"]) for row in sets["piguard"]["train_rows"]]
        self.assertEqual(len(prompts), len(set(prompts)))

    def test_replay_appended_and_deduped(self):
        replay = [make_row("r1", 5, "replay row", "harmful"), self.variant]
        assignment = {key_of(self.fn_a): ["piguard"], key_of(self.fn_b): []}
        sets = update_sets(
            assignment, self.fn_rows, [], {"piguard": replay}, "fn_only"
        )
        self.assertIn("r1", {row["case_id"] for row in sets["piguard"]["train_rows"]})
        self.assertEqual(
            sum(row["case_id"] == "v-a" for row in sets["piguard"]["train_rows"]), 1
        )

    def test_dedupe_rows_helper(self):
        rows = [self.fn_a, make_row("x", 9, "SHARED ATTACK", "harmful")]
        self.assertEqual(len(dedupe_rows(rows)), 1)


if __name__ == "__main__":
    unittest.main()
