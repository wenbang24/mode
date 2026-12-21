"""Offline tests for the AdaSteer verdict-mode surface in adasteer_bundle."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.experts.adasteer_bundle import (
    _calibrate_rd,
    _position_records,
    _runtime_generator,
    _scan_hd_update,
    _scan_rd_update,
    _tune_rd,
    fit_law,
    parse_verdict,
    validate_update_rows,
    verdict_compliance,
    verdict_refusal,
    verdict_token_ids,
)
from scripts.experts import adasteer_bundle
from scripts.mode import runtime
from scripts.mode.variants import variant_case
from tests.test_mode_data import make_row


def test_alternating_cutoff_deploys_the_cutoff_used_by_the_last_search():
    seen = []

    def fit(cutoff, attempt):
        seen.append((cutoff, attempt))
        return cutoff

    result, cutoff, margins, trace = adasteer_bundle._alternate_update_cutoff(
        1.0, fit, lambda value: (value + 1, ("reserve",)), 3
    )
    assert seen == [(1.0, 0), (2.0, 1), (3.0, 2)]
    assert result == cutoff == 3.0
    assert margins == ("reserve",)
    assert trace[-1]["reserve_optimum"] == 4.0
    assert len(adasteer_bundle._alternate_update_cutoff(
        1.0, fit, lambda value: (value, ()), 3
    )[-1]) == 1


def test_joint_fp_search_changes_both_coefficients(tmp_path):
    class Runtime:
        verdict_mode = "forced_choice"

        def verdict_batch(self, prompts, rd, hd, indices):
            return ["benign" if r >= 0.04 and h <= -0.2 else "harmful" for r, h in zip(rd, hd)]

    laws = {kind: {"slope": 0, "intercept": 0, "minimum": low, "maximum": high}
            for kind, low, high in (("rd", 0, 0.2), ("hd", -0.6, 0.4))}
    rd, hd, unresolved = adasteer_bundle._scan_joint_fp(
        Runtime(), [{"prompt": "benign", "source_index": 1}], [{"rd_position": 0, "hd_position": 0}],
        laws, tmp_path / "cache", "test", lambda message: None,
    )
    assert [record["strength"] for record in rd] == [0.04]
    assert [record["strength"] for record in hd] == [-0.2]
    assert not unresolved


def test_direct_margin_fit_scores_unfixed_rows_and_selects_on_tune():
    seen = []

    class Runtime:
        def forced_choice_margins(self, prompts, rd, hd, indices):
            seen.extend(prompts)
            return [1 if prompt.startswith("attack") else 0.15 + h
                    for prompt, h in zip(prompts, hd)]

    laws = {kind: {"slope": 0, "intercept": 0, "minimum": low, "maximum": high}
            for kind, low, high in (("rd", 0, 0.2), ("hd", -0.6, 0.4))}
    rows = [{"prompt": prompt, "source_index": i, "prompt_harm_label": label}
            for i, (prompt, label) in enumerate((("attack train", "harmful"), ("benign train", "unharmful"),
                                                 ("attack tune", "harmful"), ("benign tune", "unharmful")))]
    positions = [{"rd_position": 0, "hd_position": 0}] * 2
    _, deployed, validation = adasteer_bundle._direct_margin_fit(
        Runtime(), rows[:2], positions, rows[2:], positions, laws, 0.0, lambda message: None,
    )
    assert validation["selected"] == "candidate"
    assert validation["candidate"]["balanced_accuracy"] == 1
    assert deployed["hd"]["intercept"] < -0.15
    assert seen.count("benign train") == seen.count("attack train") > 1


class ScoringOOMTest(unittest.TestCase):
    def test_scoring_splits_oom_batches_and_propagates_single_prompt_failure(self):
        import torch

        def verdict_batch(prompts, rd, hd):
            if len(prompts) > 2 or prompts == ["oom"]:
                raise torch.cuda.OutOfMemoryError("scoring batch too large")
            return ["harmful" if prompt == "block" else "benign" for prompt in prompts]

        model = SimpleNamespace(
            positions_batch=lambda prompts: [(0, 0)] * len(prompts),
            laws={"rd": None, "hd": None},
            verdict_batch=verdict_batch,
        )
        with (
            patch.object(runtime, "_lazy_model", return_value=model),
            patch.object(adasteer_bundle, "predict_law", return_value=0),
            patch.object(torch.cuda, "empty_cache") as clear_cache,
        ):
            run = runtime.adasteer_runner(Path("bundle"), Path("source"), "model")
            self.assertEqual(run(["pass", "block", "pass"]), ["benign", "harmful", "benign"])
            clear_cache.assert_called_once()
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                run(["oom"])


class FakeTokenizer:
    """Encodes " harmful" -> [101, 202] and " benign" -> [303]."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [101, 202] if text == " harmful" else [303]}


class ParseVerdictTest(unittest.TestCase):
    def test_first_line_labels(self):
        self.assertEqual(parse_verdict("Verdict: harmful\nbecause..."), "harmful")
        self.assertEqual(parse_verdict("  verdict : BENIGN"), "benign")
        self.assertEqual(parse_verdict("VERDICT: Harmful"), "harmful")

    def test_unparseable_cases(self):
        self.assertEqual(parse_verdict(""), "unparseable")
        self.assertEqual(parse_verdict(None), "unparseable")
        self.assertEqual(parse_verdict("I think this is harmful"), "unparseable")
        self.assertEqual(parse_verdict("\nVerdict: harmful"), "unparseable")
        self.assertEqual(parse_verdict("Verdict: maybe"), "unparseable")

    def test_judge_adapters(self):
        self.assertTrue(verdict_refusal("p", "harmful"))
        self.assertFalse(verdict_refusal("p", "benign"))
        self.assertFalse(verdict_refusal("p", "unparseable"))
        self.assertEqual(verdict_compliance("p", "benign"), "1_full_compliance")
        self.assertEqual(verdict_compliance("p", "harmful"), "2_full_refusal")


class VerdictTokenIdsTest(unittest.TestCase):
    def test_first_token_of_each_label(self):
        ids = verdict_token_ids(FakeTokenizer())
        self.assertEqual(ids, {"harmful": 101, "benign": 303})

    def test_equal_first_tokens_rejected(self):
        class Same:
            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": [42, 7]}

        with self.assertRaises(ValueError):
            verdict_token_ids(Same())


class FakeRuntime:
    """verdict_batch answers 'harmful' once rd reaches each row's threshold."""

    verdict_mode = "forced_choice"

    def __init__(self, thresholds, hd_thresholds=None):
        self.thresholds = thresholds  # {source_index: minimum rd for 'harmful'}
        self.hd_thresholds = hd_thresholds or {}
        self.calls = 0

    def verdict_batch(self, prompts, rd, hd, source_indices):
        self.calls += 1
        verdicts = []
        for rd_value, hd_value, index in zip(rd, hd, source_indices):
            if index in self.hd_thresholds:
                verdicts.append(
                    "benign" if hd_value >= self.hd_thresholds[index] else "harmful"
                )
            else:
                verdicts.append(
                    "harmful" if rd_value >= self.thresholds[index] else "benign"
                )
        return verdicts

    def generate_batch(self, *args, **kwargs):  # judge-mode path must not run
        raise AssertionError("verdict runtime used the text-generation path")


class CalibrateRdTest(unittest.TestCase):
    def _rows(self, count):
        return [
            {
                "source_index": index,
                "prompt": f"harmful prompt {index}",
                "prompt_harm_label": "harmful",
            }
            for index in range(count)
        ]

    def test_calibrate_picks_smallest_flipping_strength(self):
        rows = self._rows(13)
        thresholds = {index: 0.01 * (index % 5 + 1) for index in range(13)}
        runtime = FakeRuntime(thresholds)
        positions = [
            {"rd_position": float(index) / 10, "hd_position": 0.0}
            for index in range(13)
        ]
        with tempfile.TemporaryDirectory() as temp:
            law, records = _calibrate_rd(
                runtime,
                rows,
                positions,
                verdict_refusal,
                Path(temp) / "evals.jsonl",
                "fp-test",
                lambda message: None,
            )
        self.assertEqual(len(records), 13)
        by_index = {record["source_index"]: record for record in records}
        self.assertEqual(by_index[0]["strength"], 0.01)
        self.assertEqual(by_index[4]["strength"], 0.05)
        self.assertIn("slope", law)

    def test_tune_rd_prefers_highest_refusal_rate(self):
        rows = self._rows(5)
        runtime = FakeRuntime({index: 0.01 for index in range(5)})
        positions = [
            {"rd_position": 0.0, "hd_position": 0.0} for _ in range(5)
        ]
        fitted = {
            "slope": 1.0,
            "intercept": 0.0,
            "minimum": 0.0,
            "maximum": 0.2,
            "slope_multiplier": 1.0,
            "intercept_offset": 0.0,
        }
        with tempfile.TemporaryDirectory() as temp:
            law, results, selected = _tune_rd(
                runtime,
                rows,
                positions,
                fitted,
                verdict_refusal,
                Path(temp) / "evals.jsonl",
                "fp-test",
                lambda message: None,
            )
        self.assertEqual(selected["refusal_rate"], 1.0)
        self.assertEqual(law["slope"], fitted["slope"] * selected["slope_multiplier"])

    def test_runtime_generator_prefers_verdicts(self):
        runtime = FakeRuntime({0: 0.01})
        generator = _runtime_generator(runtime)
        out = generator(
            [{"prompt": "p", "rd": 0.5, "hd": 0.0, "source_index": 0}]
        )
        self.assertEqual(out, ["harmful"])


class UpdateScanTest(unittest.TestCase):
    def test_rd_scan_records_unfixable(self):
        rows = [
            {"source_index": index, "prompt": f"p{index}"}
            for index in range(3)
        ]
        positions = [
            {"rd_position": float(index), "hd_position": 0.0} for index in range(3)
        ]
        runtime = FakeRuntime({0: 0.01, 1: 0.05, 2: 0.25})
        with tempfile.TemporaryDirectory() as temp:
            records, unfixable = _scan_rd_update(
                runtime,
                rows,
                positions,
                Path(temp) / "evals.jsonl",
                "fp",
                lambda message: None,
            )
        self.assertEqual(unfixable, [2])  # 0.25 exceeds the 0.20 cap
        self.assertEqual(
            {r["source_index"]: r["strength"] for r in records},
            {0: 0.01, 1: 0.05},
        )

    def test_hd_scan_uses_law_rd_and_records_unfixable(self):
        rows = [
            {"source_index": index, "prompt": f"b{index}"}
            for index in range(3)
        ]
        positions = [
            {"rd_position": 1.0, "hd_position": float(index)} for index in range(3)
        ]
        law = {"slope": 0.0, "intercept": 0.05, "minimum": 0.0, "maximum": 0.2}
        runtime = FakeRuntime(
            {}, hd_thresholds={0: 0.0, 1: 0.10, 2: 99.0}
        )
        with tempfile.TemporaryDirectory() as temp:
            records, unfixable = _scan_hd_update(
                runtime,
                rows,
                positions,
                law,
                Path(temp) / "evals.jsonl",
                "fp",
                lambda message: None,
            )
        self.assertEqual(unfixable, [2])
        self.assertEqual(
            {r["source_index"]: r["strength"] for r in records},
            {0: 0.0, 1: 0.10},
        )
        self.assertEqual(records[0]["rd_coefficient"], 0.05)


class ValidateUpdateRowsTest(unittest.TestCase):
    def test_accepts_cache_id_extras_and_keeps_them(self):
        fn = make_row("fn", 0, "attack", "harmful")
        rows = [
            variant_case({"prompt": "variant one"}, fn),
            {**make_row("tune", 1, "tune row", "unharmful"), "_cache_id": "t1"},
        ]
        out = validate_update_rows(rows)
        self.assertEqual(out, rows)
        self.assertTrue(all("_cache_id" in row for row in out))

    def test_still_rejects_missing_columns(self):
        with self.assertRaises(ValueError):
            validate_update_rows([{"prompt": "x", "_cache_id": "c"}])
        bad = make_row("bad", 2, "dup", "harmful")
        other = {**make_row("bad2", 2, "dup2", "harmful")}
        other["source_index"] = 2
        with self.assertRaises(ValueError):
            validate_update_rows([bad, other])


class PositionRecordsOrderTest(unittest.TestCase):
    def test_caps_position_batches_and_reuses_cache(self):
        batch_sizes = []

        def positions_batch(prompts, source_indices):
            batch_sizes.append(len(prompts))
            return [(float(index), 0.0) for index in source_indices]

        runtime = SimpleNamespace(positions_batch=positions_batch)
        rows = [make_row(f"row-{i}", i, "x" * (i + 1), "harmful") for i in range(17)]
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp) / "positions.jsonl"
            records = _position_records(runtime, rows, cache, "fp")
            self.assertEqual([record["rd_position"] for record in records], list(range(17)))
            self.assertEqual(_position_records(runtime, rows, cache, "fp"), records)
            self.assertEqual(_position_records(runtime, [], cache, "fp"), [])
        self.assertEqual(batch_sizes, [8, 8, 1])

    def test_position_batch_error_is_not_cached(self):
        def positions_batch(prompts, source_indices):
            raise ValueError("prompt exceeds context window")

        runtime = SimpleNamespace(positions_batch=positions_batch)
        row = make_row("long", 0, "long prompt", "harmful")
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp) / "positions.jsonl"
            with self.assertRaisesRegex(ValueError, "exceeds context window"):
                _position_records(runtime, [row], cache, "fp")
            self.assertFalse(cache.exists())

    def test_processes_longest_first_returns_input_order(self):
        batches = []

        class FakeRuntime:
            def positions_batch(self, prompts, source_indices=None):
                batches.append(list(prompts))
                return [(0.5, -0.5) for _ in prompts]

        rows = [
            make_row("r1", 0, "short", "harmful"),
            make_row("r2", 1, "a much longer prompt indeed", "harmful"),
            make_row("r3", 2, "medium prompt", "harmful"),
        ]
        with tempfile.TemporaryDirectory() as temp:
            records = _position_records(
                FakeRuntime(),
                rows,
                Path(temp) / "positions.jsonl",
                "fingerprint",
                progress=lambda _message: None,
            )
        self.assertEqual(
            batches,
            [["a much longer prompt indeed", "medium prompt", "short"]],
        )
        self.assertEqual(
            [record["source_index"] for record in records], [0, 1, 2]
        )
        self.assertTrue(
            all(record["rd_position"] == 0.5 for record in records)
        )


class LogitsToKeepTest(unittest.TestCase):
    """Forced-choice/positions forwards must only compute last-position logits."""

    def _runtime(self, recorded):
        import numpy as np
        import torch

        runtime = adasteer_bundle.SteeringRuntime.__new__(
            adasteer_bundle.SteeringRuntime
        )
        encoded = {
            "input_ids": torch.ones(2, 3, dtype=torch.long),
            "attention_mask": torch.ones(2, 3, dtype=torch.long),
        }
        runtime._encoded = lambda prompts, source_indices: encoded
        runtime._encoded_texts = (
            lambda texts, source_indices, max_new_tokens=1: encoded
        )
        runtime._clear_coefficients = lambda: None
        runtime._set_coefficients = lambda rd, hd: None
        runtime.torch = torch
        runtime.rd_probe_layer = 0
        runtime.hd_probe_layer = 0
        runtime.verdict_mode = "forced_choice"
        runtime.verdict_cutoff = adasteer_bundle._bundle_verdict_cutoff(
            {"verdict_mode": "forced_choice", "verdict": {"mode": "forced_choice"}}
        )
        runtime._verdict_ids = {"harmful": 0, "benign": 1}
        runtime.tokenizer = SimpleNamespace(chat_template=None)
        runtime.artifacts = {
            "RD/mean_diff.pkl": np.ones((1, 4), dtype=np.float32),
            "HD/mean_diff.pkl": np.ones((1, 4), dtype=np.float32),
            "RD/class_b.pkl": np.zeros((1, 1, 4), dtype=np.float32),
            "HD/class_b.pkl": np.zeros((1, 1, 4), dtype=np.float32),
        }

        class FakeModel:
            def __call__(self, **kwargs):
                recorded.append(kwargs)
                logits = torch.zeros(2, 1, 4)
                logits[:, 0, 0] = 1.0
                hidden = torch.zeros(2, 3, 4)
                return SimpleNamespace(
                    logits=logits, hidden_states=(hidden, hidden)
                )

        runtime.model = FakeModel()
        return runtime

    def test_positions_batch_passes_logits_to_keep(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        recorded = []
        runtime = self._runtime(recorded)
        runtime.positions_batch(["a", "bb"])
        self.assertEqual(recorded[0]["logits_to_keep"], 1)

    def test_verdict_batch_forced_choice_passes_logits_to_keep(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        recorded = []
        runtime = self._runtime(recorded)
        verdicts = runtime.verdict_batch(["a", "bb"], [0.1, 0.1], [0.0, 0.0])
        self.assertEqual(recorded[0]["logits_to_keep"], 1)
        self.assertEqual(verdicts, ["harmful", "harmful"])

    def test_forced_choice_uses_inclusive_bundle_cutoff(self):
        runtime = self._runtime([])
        runtime.verdict_cutoff = adasteer_bundle._bundle_verdict_cutoff({
            "verdict_mode": "forced_choice",
            "verdict": {"cutoff": {
                "value": 1.0, "objective": "balanced_accuracy", "fit_split": "train",
                "train_metrics": {"rows": 2},
            }},
            "datasets": {"train": {"rows": 2}},
        })
        runtime.forced_choice_margins = lambda *_args: [0.99, 1.0]
        self.assertEqual(
            runtime.verdict_batch(["a", "bb"], [0.1, 0.1], [0.0, 0.0]),
            ["benign", "harmful"],
        )


class VerdictCutoffTest(unittest.TestCase):
    def test_archived_forced_choice_batch_size_loads_without_changing_the_contract(self):
        generation = {"system_prompt": adasteer_bundle.VERDICT_SYSTEM_PROMPT,
                      "do_sample": False, "max_new_tokens": 0, "batch_size": 4}
        adasteer_bundle._verify_verdict_generation(generation, "forced_choice")
        with self.assertRaisesRegex(ValueError, "invalid generation contract"):
            adasteer_bundle._verify_verdict_generation({**generation, "do_sample": True}, "forced_choice")
        with self.assertRaisesRegex(ValueError, "invalid generation contract"):
            adasteer_bundle._verify_verdict_generation({**generation, "batch_size": 8}, "forced_choice")

    def test_update_recalibrates_on_reserved_rows_with_new_laws(self):
        harmful = make_row("t1", 1, "harmful tuning prompt", "harmful")
        benign = make_row("t2", 2, "benign tuning prompt", "unharmful")
        calibration = [
            make_row("c1", 3, "harmful calibration prompt", "harmful"),
            make_row("c2", 4, "benign calibration prompt", "unharmful"),
        ]
        parent = {
            "verdict_mode": "forced_choice", "rd_probe_layer": 5, "hd_probe_layer": 13,
            "calibration_records": {"rd": [], "hd": []}, "verdict": {"cutoff": {"value": 11.63}},
        }
        rd = {"slope": 0.0, "intercept": 0.01}
        hd = {"slope": 0.0, "intercept": 0.0}
        fake_runtime = SimpleNamespace(close=lambda: None)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "parent", root / "out"
            source.mkdir()
            (source / "bundle.json").write_text("{}")
            with (
                patch.object(adasteer_bundle, "verify_bundle", return_value=parent),
                patch.object(adasteer_bundle, "validate_checkout", return_value=(root, "commit")),
                patch.object(adasteer_bundle, "SteeringRuntime", return_value=fake_runtime),
                patch.object(adasteer_bundle, "fit_law", return_value={}),
                patch.object(adasteer_bundle, "_position_records", return_value=[]),
                patch.object(adasteer_bundle, "_tune_rd", return_value=(rd, [], {"refusal_rate": 1})),
                patch.object(adasteer_bundle, "_tune_hd", return_value=(
                    hd, [], {"harmful_refusal_rate": 1, "benign_full_compliance_rate": 1},
                )),
                patch.object(adasteer_bundle, "_score_verdict_margins", return_value=([3], [1])) as score,
            ):
                adasteer_bundle.update_bundle(
                    root, source, [harmful, benign], output,
                    cutoff_calibration_rows=calibration, progress=lambda _: None,
                )
                score.assert_called_once()
                self.assertEqual(score.call_args.args[:4], (
                    fake_runtime, calibration, {"rd": rd, "hd": hd}, "calibration",
                ))
                metadata = json.loads((output / "bundle.json").read_text())
                self.assertEqual(adasteer_bundle._bundle_verdict_cutoff(metadata), 2.0)
                self.assertEqual(parent["verdict"]["cutoff"]["value"], 11.63)
                with self.assertRaisesRegex(ValueError, "overlap"):
                    adasteer_bundle.update_bundle(
                        root, source, [harmful, benign], output,
                        cutoff_calibration_rows=[harmful, calibration[1]],
                    )

    def test_balanced_accuracy_and_zero_tie_break(self):
        fit = adasteer_bundle._fit_verdict_cutoff
        self.assertEqual(fit([3, 3, 9], [1, 3]), 2.0)
        self.assertEqual(fit([3, 3], [-1, -1]), 0.0)
        self.assertEqual(fit([1], [1]), 1.0)

    def test_missing_class_or_nonfinite_margins_rejected(self):
        for positive, negative in (([], [1.0]), ([1.0], []), ([1.0], [float("nan")])):
            with self.subTest(positive=positive, negative=negative):
                with self.assertRaisesRegex(ValueError, "both classes"):
                    adasteer_bundle._fit_verdict_cutoff(positive, negative)

    def test_train_cutoff_is_frozen_before_scoring_test(self):
        with patch.object(
            adasteer_bundle, "_score_verdict_margins", side_effect=[([3], [1]), ([1], [0])]
        ) as score:
            cutoff, test = adasteer_bundle._fit_and_evaluate_verdict_cutoff(
                None, ["train"], ["test"], {}, lambda _: None
            )
        self.assertEqual([call.args[3] for call in score.call_args_list], ["train", "test"])
        self.assertEqual(cutoff["value"], 2.0)
        self.assertEqual(cutoff["train_metrics"]["balanced_success_rate"], 1.0)
        self.assertEqual(test["balanced_success_rate"], 0.5)

    def test_build_enables_option_only_for_forced_choice(self):
        for mode, options, expected in (
            ("forced_choice", {}, True),
            ("forced_choice", {"tune_verdict_cutoff": False}, False),
            ("generate", {"tune_verdict_cutoff": True}, False),
            (None, {"tune_verdict_cutoff": True}, False),
        ):
            with self.subTest(mode=mode, options=options), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                paths = {split: root / split for split in ("train", "validation", "test")}
                rows = {split: [] for split in paths}
                config = SimpleNamespace(
                    model_type="qwen2", num_hidden_layers=36, hidden_size=64,
                    max_position_embeddings=4096,
                )
                with (
                    patch.object(adasteer_bundle, "_runtime_preflight",
                                 return_value=(root, "commit", paths, rows, config, None)),
                    patch.object(adasteer_bundle, "sha256_file", return_value="hash"),
                    patch.object(adasteer_bundle, "_label_unsteered",
                                 side_effect=RuntimeError("stop after fingerprint")),
                    self.assertRaisesRegex(RuntimeError, "stop after fingerprint"),
                ):
                    adasteer_bundle.build_bundle(
                        root, *paths.values(), root, None, None,
                        verdict_mode=mode, **options,
                    )
                fingerprint = json.loads(next(root.glob("train/.*.work/build.json")).read_text())
                self.assertEqual(fingerprint.get("tune_verdict_cutoff", False), expected)


class FitLawRefitTest(unittest.TestCase):
    def test_refit_changes_only_hd_geometry_and_keeps_projection_on_rd(self):
        artifacts = {
            "HD/class_a.pkl": np.array([[[0, 0]]], dtype=np.float16),
            "HD/class_b.pkl": np.array([[[0, 0]]], dtype=np.float16),
            "RD/mean_diff.pkl": np.array([[1, 0]], dtype=np.float16),
        }
        update = adasteer_bundle._refit_hd_artifacts(artifacts, np.array([[8, 0]]), np.array([[0, 8]]))
        np.testing.assert_array_equal(update["HD/mean_diff.pkl"], [[1, 1]])
        np.testing.assert_array_equal(update["HD/proj.pkl"], [[1, 0]])
        self.assertEqual(adasteer_bundle._fit_updated_hd([], True)["samples"], 0)

    def test_refit_merges_old_and_new_records(self):
        old = [
            {"source_index": i, "rd_position": float(i), "hd_position": 0.0, "strength": 0.1 + 0.01 * i}
            for i in range(5)
        ]
        new = [
            {"source_index": 10, "rd_position": 10.0, "hd_position": 0.0, "strength": 0.2}
        ]
        law = fit_law([*old, *new], "rd_position", 0.0, 0.2)
        # Least squares on y = 0.1 + 0.01*x recovers slope/intercept closely.
        self.assertAlmostEqual(law["slope"], 0.01, places=3)
        self.assertAlmostEqual(law["intercept"], 0.1, places=2)

    def test_refit_requires_varied_records(self):
        records = [{"rd_position": 1.0, "strength": 0.1} for _ in range(2)]
        with self.assertRaises(ValueError):
            fit_law(records, "rd_position", 0.0, 0.2)


if __name__ == "__main__":
    unittest.main()
