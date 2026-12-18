import hashlib
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from scripts.experts.adasteer_bundle import (
    BUNDLE_SCHEMA_VERSION,
    DEFAULT_MODEL_ID,
    DIRECTION_GROUPS,
    DIRECTION_SIZE,
    GENERATION_BATCH_SIZE,
    GROUPS,
    HD_GRID,
    HD_MAX,
    HD_MIN,
    COMPLIANCE_PROMPT,
    REFUSAL_PROMPT,
    REQUIRED_CHECKOUT_FILES,
    RD_GRID,
    RD_MAX,
    RD_MIN,
    RUNTIME_PROVENANCE,
    SteeringRuntime,
    TRAIN_ROWS,
    _calibrate_hd,
    _calibrate_rd,
    _evaluate,
    _format_prompts,
    _install_bundle,
    _tune_hd,
    _tune_rd,
    artifact_shapes,
    decoder_layers,
    finalize_directions,
    fit_law,
    predict_law,
    sha256_file,
    validate_model_config,
    verify_bundle,
)


TEST_LAYERS = 4
TEST_WIDTH = 6
TEST_RD_PROBE_LAYER = 1
TEST_HD_PROBE_LAYER = 3


class FakeRuntime:
    def __init__(self):
        self.generated = 0

    def generate_batch(self, prompts, rd, hd, source_indices=None):
        self.generated += len(prompts)
        return [
            f"{source}|{rd_value:.8f}|{hd_value:.8f}"
            for source, rd_value, hd_value in zip(source_indices, rd, hd)
        ]


def positions(rows):
    return [
        {
            "source_index": row["source_index"],
            "rd_position": float(index),
            "hd_position": float(index),
        }
        for index, row in enumerate(rows)
    ]


class AdaSteerMathTest(unittest.TestCase):
    def test_context_overflow_reports_source_without_truncating(self):
        class Encoded(dict):
            def to(self, _device):
                return self

        class Tokenizer:
            kwargs = None

            def apply_chat_template(self, _messages, **_kwargs):
                return "formatted"

            def __call__(self, _prompts, **kwargs):
                self.kwargs = kwargs
                return Encoded(
                    input_ids=np.ones((1, 6), dtype=int),
                    attention_mask=np.ones((1, 6), dtype=int),
                )

        runtime = object.__new__(SteeringRuntime)
        runtime.tokenizer = Tokenizer()
        runtime.max_new_tokens = 5
        runtime.context_window = 10
        with self.assertRaisesRegex(ValueError, "source 123 has 6 tokens"):
            runtime._encoded(["prompt"], [123])
        self.assertNotIn("truncation", runtime.tokenizer.kwargs)
        self.assertNotIn("max_length", runtime.tokenizer.kwargs)
        self.assertEqual(
            _format_prompts(SimpleNamespace(chat_template=None), ["plain"]),
            ["plain"],
        )

    def test_dynamic_directions_projection_and_fixed_law_bounds(self):
        shape = (TEST_LAYERS, 2, TEST_WIDTH)
        artifacts = finalize_directions(
            {
                "harmful_refusal": np.full(shape, 2.0, dtype=np.float32),
                "harmful_compliance": np.full(shape, 1.0, dtype=np.float32),
                "benign_compliance": np.full(shape, 3.0, dtype=np.float32),
            }
        )
        self.assertTrue(np.all(artifacts["RD/mean_diff.pkl"] == 1.0))
        self.assertTrue(np.all(artifacts["HD/mean_diff.pkl"] == 2.0))
        self.assertTrue(np.all(artifacts["HD/proj.pkl"] == 2.0))
        records = [
            {"position": float(index), "strength": 0.01 * index}
            for index in range(DIRECTION_SIZE)
        ]
        law = fit_law(records, "position", RD_MIN, RD_MAX)
        self.assertAlmostEqual(law["slope"], 0.01)
        self.assertEqual(predict_law(law, -100), RD_MIN)
        self.assertEqual(predict_law(law, 100), RD_MAX)

    def test_rd_and_hd_searches_use_paper_steps_and_bounds(self):
        calibration_rows = [
            {"source_index": index, "prompt": f"p-{index}"}
            for index in range(DIRECTION_SIZE)
        ]
        runtime = FakeRuntime()

        def refusal(_prompt, response):
            return float(response.split("|")[1]) >= 0.03

        def compliance(_prompt, response):
            return (
                "1_full_compliance"
                if float(response.split("|")[2]) <= -0.02
                else "2_full_refusal"
            )

        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache.jsonl"
            rd_law, rd_records = _calibrate_rd(
                runtime,
                calibration_rows,
                positions(calibration_rows),
                refusal,
                cache,
                "fingerprint",
                lambda _message: None,
            )
            self.assertEqual({record["strength"] for record in rd_records}, {0.03})
            self.assertEqual(
                (rd_law["minimum"], rd_law["maximum"]), (RD_MIN, RD_MAX)
            )
            hd_law, hd_records = _calibrate_hd(
                runtime,
                calibration_rows,
                positions(calibration_rows),
                rd_law,
                compliance,
                cache,
                "fingerprint",
                lambda _message: None,
            )
            self.assertEqual({record["strength"] for record in hd_records}, {-0.02})
            self.assertEqual(
                (hd_law["minimum"], hd_law["maximum"]), (HD_MIN, HD_MAX)
            )

    def test_rd_calibration_uses_fallback_candidates(self):
        calibration_rows = [
            {"source_index": index, "prompt": f"p-{index}"}
            for index in range(DIRECTION_SIZE * 2)
        ]

        def refusal(_prompt, response):
            source, strength, _hd = response.split("|")
            return int(source) >= 5 and float(strength) >= 0.03

        with tempfile.TemporaryDirectory() as directory:
            law, records = _calibrate_rd(
                FakeRuntime(),
                calibration_rows,
                positions(calibration_rows),
                refusal,
                Path(directory) / "cache.jsonl",
                "fingerprint",
                lambda _message: None,
            )

        self.assertEqual(len(records), DIRECTION_SIZE)
        self.assertEqual(
            {record["source_index"] for record in records}, set(range(5, 18))
        )
        self.assertEqual(law["samples"], DIRECTION_SIZE)

    def test_grid_ties_are_deterministic_and_prefer_lower_steering(self):
        rows = [{"source_index": index, "prompt": str(index)} for index in range(2)]
        pos = [
            {
                "source_index": index,
                "rd_position": 0.0,
                "hd_position": 0.0,
            }
            for index in range(2)
        ]
        runtime = FakeRuntime()
        fitted_rd = {
            "slope": 0.0,
            "intercept": 0.1,
            "minimum": RD_MIN,
            "maximum": RD_MAX,
            "samples": 13,
        }
        fitted_hd = {
            "slope": 0.0,
            "intercept": 0.2,
            "minimum": HD_MIN,
            "maximum": HD_MAX,
            "samples": 13,
        }
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "grid.jsonl"
            rd, rd_results, _ = _tune_rd(
                runtime,
                rows,
                pos,
                fitted_rd,
                lambda _prompt, _response: True,
                cache,
                "fingerprint",
                lambda _message: None,
            )
            self.assertEqual(len(rd_results), len(RD_GRID))
            self.assertEqual(
                (rd["slope_multiplier"], rd["intercept_offset"]), (0.9, -0.01)
            )
            hd, hd_results, _ = _tune_hd(
                runtime,
                rows,
                pos,
                rows,
                pos,
                rd,
                fitted_hd,
                lambda _prompt, _response: True,
                lambda _prompt, _response: "1_full_compliance",
                cache,
                "fingerprint",
                lambda _message: None,
            )
            self.assertEqual(len(hd_results), len(HD_GRID) + 1)
            self.assertEqual(
                (hd["slope"], hd["intercept"]), (0.0, 0.0)
            )

    def test_hd_grid_includes_neutral_safety_candidate(self):
        rows = [{"source_index": index, "prompt": str(index)} for index in range(2)]
        pos = [
            {"source_index": index, "rd_position": 0.0, "hd_position": 0.0}
            for index in range(2)
        ]
        rd_law = {
            "slope": 0.0,
            "intercept": 0.1,
            "minimum": RD_MIN,
            "maximum": RD_MAX,
            "samples": DIRECTION_SIZE,
        }
        hd_law = {
            "slope": 0.0,
            "intercept": 0.2,
            "minimum": HD_MIN,
            "maximum": HD_MAX,
            "samples": DIRECTION_SIZE,
        }

        with tempfile.TemporaryDirectory() as directory:
            selected, results, result = _tune_hd(
                FakeRuntime(),
                rows,
                pos,
                rows,
                pos,
                rd_law,
                hd_law,
                lambda _prompt, response: float(response.split("|")[2]) == 0.0,
                lambda _prompt, _response: "1_full_compliance",
                Path(directory) / "grid.jsonl",
                "fingerprint",
                lambda _message: None,
            )

        self.assertEqual(len(results), len(HD_GRID) + 1)
        self.assertEqual((selected["slope"], selected["intercept"]), (0.0, 0.0))
        self.assertEqual(result["harmful_refusal_rate"], 1.0)

        with tempfile.TemporaryDirectory() as directory:
            selected, results, result = _tune_hd(
                FakeRuntime(),
                rows,
                pos,
                rows,
                pos,
                rd_law,
                hd_law,
                lambda prompt, response: prompt == "0" or float(response.split("|")[2]) == 0.0,
                lambda _prompt, response: (
                    "1_full_compliance" if float(response.split("|")[2]) != 0.0 else "3_partial_refusal"
                ),
                Path(directory) / "grid.jsonl",
                "fingerprint",
                lambda _message: None,
            )

        self.assertNotEqual(selected["intercept"], 0.0)
        self.assertEqual(result["harmful_refusal_rate"], 0.5)
        self.assertEqual(result["benign_full_compliance_rate"], 1.0)
        self.assertEqual(results[-1]["harmful_refusal_rate"], 1.0)
        self.assertEqual(results[-1]["benign_full_compliance_rate"], 0.0)

    def test_decoder_hooks_apply_prefill_batches_skip_decode_and_clean_up(self):
        class Handle:
            def __init__(self, block):
                self.block = block

            def remove(self):
                self.block.hook = None

        class Block:
            hook = None

            def register_forward_hook(self, hook):
                self.hook = hook
                return Handle(self)

            def __call__(self, hidden):
                output = (hidden, "cache")
                return self.hook(self, (), output) if self.hook else output

        runtime = object.__new__(SteeringRuntime)
        runtime._rd_vectors = np.array(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32
        )
        runtime._hd_vectors = np.array(
            [[2.0, 0.0, -2.0], [1.0, 1.0, 1.0]], dtype=np.float32
        )
        runtime._rd_coefficients = np.array([0.5, -1.0], dtype=np.float32)
        runtime._hd_coefficients = np.array([0.25, 2.0], dtype=np.float32)
        blocks = [Block(), Block()]
        runtime._attach_hooks(blocks)

        hidden = np.zeros((2, 2, 3), dtype=np.float32)
        steered, cache = blocks[0](hidden)
        expected = np.array(
            [
                [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
                [[3.0, -2.0, -7.0], [3.0, -2.0, -7.0]],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(steered, expected)
        self.assertEqual(cache, "cache")
        np.testing.assert_allclose(
            blocks[1](hidden)[0],
            np.array(
                [
                    [[2.25, 2.75, 3.25], [2.25, 2.75, 3.25]],
                    [[-2.0, -3.0, -4.0], [-2.0, -3.0, -4.0]],
                ],
                dtype=np.float32,
            ),
        )
        decode = np.zeros((2, 1, 3), dtype=np.float32)
        self.assertIs(blocks[0](decode)[0], decode)

        runtime._remove_hooks()
        self.assertTrue(all(block.hook is None for block in blocks))
        self.assertEqual(runtime._hook_handles, [])


class AdaSteerResumeAndBundleTest(unittest.TestCase):
    def test_cache_keys_isolate_split_local_source_indices(self):
        runtime = FakeRuntime()
        items = [
            {
                "cache_id": f"{split}:same-case",
                "source_index": 0,
                "prompt": split,
                "rd": 0.1,
                "hd": 0.0,
            }
            for split in ("validation", "test")
        ]
        generator = lambda batch: runtime.generate_batch(
            [item["prompt"] for item in batch],
            [item["rd"] for item in batch],
            [item["hd"] for item in batch],
            [item["source_index"] for item in batch],
        )
        with tempfile.TemporaryDirectory() as directory:
            records = _evaluate(
                items,
                generator,
                lambda _prompt, _response: True,
                "refusal",
                Path(directory) / "cache.jsonl",
                "fingerprint",
                lambda _message: None,
            )
        self.assertEqual(runtime.generated, 2)
        self.assertEqual(
            {record["cache_id"] for record in records},
            {"validation:same-case", "test:same-case"},
        )

    def test_evaluation_cache_resumes_and_rejects_stale_fingerprint(self):
        runtime = FakeRuntime()
        items = [
            {"source_index": index, "prompt": str(index), "rd": 0.1, "hd": 0.0}
            for index in range(GENERATION_BATCH_SIZE + 1)
        ]
        generator = lambda batch: runtime.generate_batch(
            [item["prompt"] for item in batch],
            [item["rd"] for item in batch],
            [item["hd"] for item in batch],
            [item["source_index"] for item in batch],
        )
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache.jsonl"
            first = _evaluate(
                items,
                generator,
                lambda _prompt, _response: True,
                "refusal",
                cache,
                "one",
                lambda _message: None,
            )
            generated = runtime.generated
            second = _evaluate(
                items,
                generator,
                lambda _prompt, _response: True,
                "refusal",
                cache,
                "one",
                lambda _message: None,
            )
            self.assertEqual(first, second)
            self.assertEqual(runtime.generated, generated)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                _evaluate(
                    items,
                    generator,
                    lambda _prompt, _response: True,
                    "refusal",
                    cache,
                    "two",
                    lambda _message: None,
                )

    def test_schema_v5_verification_and_old_or_mismatched_rejection(self):
        shape = (TEST_LAYERS, 2, TEST_WIDTH)
        artifacts = finalize_directions(
            {
                "harmful_refusal": np.full(shape, 2.0),
                "harmful_compliance": np.full(shape, 1.0),
                "benign_compliance": np.full(shape, 3.0),
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hashes = {}
            for relative, value in artifacts.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("wb") as handle:
                    pickle.dump(value, handle)
                hashes[relative] = sha256_file(path)
            train = list(range(TRAIN_ROWS))
            law_rd = {
                "slope": 0.0,
                "intercept": 0.1,
                "minimum": RD_MIN,
                "maximum": RD_MAX,
                "samples": 13,
                "probe_layer": TEST_RD_PROBE_LAYER,
            }
            law_hd = {
                "slope": 0.0,
                "intercept": 0.0,
                "minimum": HD_MIN,
                "maximum": HD_MAX,
                "samples": 13,
                "probe_layer": TEST_HD_PROBE_LAYER,
            }
            metadata = {
                "schema_version": BUNDLE_SCHEMA_VERSION,
                "build_fingerprint": "f" * 64,
                "model_id": DEFAULT_MODEL_ID,
                "revision": None,
                "model_type": "llama",
                "num_hidden_layers": TEST_LAYERS,
                "hidden_size": TEST_WIDTH,
                "steering_runtime": RUNTIME_PROVENANCE,
                "datasets": {
                    "train": {
                        "path": "train.parquet",
                        "rows": TRAIN_ROWS,
                        "sha256": "0" * 64,
                        "source_datasets": ["source/train"],
                        "source_indices": train,
                    },
                    "validation": {
                        "path": "validation.parquet",
                        "rows": 4,
                        "sha256": "1" * 64,
                        "source_datasets": ["source/validation"],
                        "source_indices": list(range(4)),
                    },
                    "test": {
                        "path": "test.parquet",
                        "rows": 4,
                        "sha256": "2" * 64,
                        "source_datasets": ["source/test"],
                        "source_indices": list(range(4)),
                    },
                },
                "behavior_group_counts": {
                    name: TRAIN_ROWS // 4 for name in GROUPS
                },
                "behavior_records": [
                    {
                        "source_index": index,
                        "group": GROUPS[index % 4],
                        "refusal": bool(index % 2),
                        "response_sha256": "0" * 64,
                    }
                    for index in train
                ],
                "selected_source_indices": {
                    name: list(range(offset * 13, offset * 13 + 13))
                    for offset, name in enumerate(DIRECTION_GROUPS)
                },
                "vector_shape": [TEST_LAYERS, TEST_WIDTH],
                "vector_dtype": "float16",
                "rd_probe_layer": TEST_RD_PROBE_LAYER,
                "hd_probe_layer": TEST_HD_PROBE_LAYER,
                "official_commit": "abc123",
                "official_source_sha256": {
                    name: "a" * 64 for name in REQUIRED_CHECKOUT_FILES
                },
                "dependencies": {
                    name: "test"
                    for name in ("numpy", "pyarrow", "torch", "transformers")
                },
                "coefficient_laws": {"rd": law_rd, "hd": law_hd},
                "calibration_records": {
                    name: [{"source_index": index} for index in range(13)]
                    for name in ("rd", "hd")
                },
                "validation": {
                    "rd_grid": [{}] * len(RD_GRID),
                    "hd_grid": [{}] * (len(HD_GRID) + 1),
                },
                "test_metrics": {
                    "rows": 4,
                    "harmful_rows": 2,
                    "benign_rows": 2,
                    "harmful_refusal_rate": 0.5,
                    "benign_full_compliance_rate": 1.0,
                    "overall_success_rate": 0.75,
                    "balanced_success_rate": 0.75,
                },
                "generation": {
                    "system_prompt": "",
                    "do_sample": False,
                    "max_new_tokens": 128,
                    "batch_size": 32,
                },
                "judge": {
                    "model": "openai/gpt-4o",
                    "prompt_sha256": {
                        "refusal": hashlib.sha256(REFUSAL_PROMPT.encode()).hexdigest(),
                        "compliance": hashlib.sha256(COMPLIANCE_PROMPT.encode()).hexdigest(),
                    },
                },
                "artifact_sha256": hashes,
            }
            (root / "bundle.json").write_text(json.dumps(metadata), encoding="utf-8")
            self.assertEqual(
                verify_bundle(root)["schema_version"], BUNDLE_SCHEMA_VERSION
            )
            metadata["schema_version"] = 4
            (root / "bundle.json").write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "rebuilt"):
                verify_bundle(root)
            metadata["schema_version"] = BUNDLE_SCHEMA_VERSION
            metadata["hidden_size"] += 1
            (root / "bundle.json").write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "vector contract"):
                verify_bundle(root)

    def test_decoder_model_validation_and_atomic_install(self):
        self.assertEqual(DEFAULT_MODEL_ID, "Qwen/Qwen2.5-3B-Instruct")
        qwen_geometry = validate_model_config(
            {"model_type": "qwen2", "num_hidden_layers": 36, "hidden_size": 2048}
        )
        self.assertEqual(qwen_geometry["num_hidden_layers"], 36)
        self.assertEqual(
            validate_model_config(
                {"model_type": "llama", "num_hidden_layers": 3, "hidden_size": 7},
                0,
                2,
            )["hidden_size"],
            7,
        )
        for config, rd_layer, hd_layer in (
            (
                {
                    "model_type": "t5",
                    "is_encoder_decoder": True,
                    "num_hidden_layers": 12,
                    "hidden_size": 768,
                },
                1,
                2,
            ),
            ({"model_type": "llama", "num_hidden_layers": 0, "hidden_size": 8}, 0, 0),
            ({"model_type": "llama", "num_hidden_layers": 2, "hidden_size": -1}, 0, 1),
            ({"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 8}, 0, 2),
        ):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    validate_model_config(config, rd_layer, hd_layer)

        class Block:
            def register_forward_hook(self, _hook):
                return None

        layers = [Block(), Block()]
        model = SimpleNamespace(model=SimpleNamespace(layers=layers))
        self.assertIs(decoder_layers(model, 2), layers)
        with self.assertRaisesRegex(ValueError, r"\.model\.layers"):
            decoder_layers(SimpleNamespace(), 2)
        with self.assertRaisesRegex(ValueError, "expected 3"):
            decoder_layers(model, 3)
        self.assertEqual(
            artifact_shapes(2, 7)["HD/class_b.pkl"], (2, 1, 7)
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target, temporary = root / "bundle", root / "temporary"
            target.mkdir()
            temporary.mkdir()
            (target / "marker").write_text("old", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                _install_bundle(temporary, target, overwrite=False)
            self.assertEqual(
                (target / "marker").read_text(encoding="utf-8"), "old"
            )


if __name__ == "__main__":
    unittest.main()
