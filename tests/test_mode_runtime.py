"""Offline tests for the lazy runner cache and GuardAgent runner errors."""

import tempfile
import unittest
from unittest import mock
from pathlib import Path

from scripts.mode import runtime
from scripts.mode.guardagent import approve, write_candidate
from scripts.mode.verdicts import GUARDRAILS


class LazyModelTest(unittest.TestCase):
    def setUp(self):
        runtime._loaded.clear()

    def tearDown(self):
        runtime._loaded.clear()

    def test_loads_once_per_key(self):
        calls = []

        def load():
            calls.append(1)
            return object()

        first = runtime._lazy_model("piguard", "a", load)
        self.assertIs(runtime._lazy_model("piguard", "a", load), first)
        self.assertEqual(len(calls), 1)

    def test_piguard_anchor_penalizes_only_lora_weight_drift(self):
        import torch
        from scripts.mode.piguard import adapter_anchor

        layer = torch.nn.Module()
        layer.lora_A = torch.nn.Parameter(torch.ones(2))
        layer.head = torch.nn.Parameter(torch.ones(1))
        penalty = adapter_anchor(layer)
        with torch.no_grad():
            layer.lora_A[0] += 2
            layer.head[0] += 10
        self.assertEqual(penalty().item(), 2)
        penalty().backward()
        self.assertEqual(layer.lora_A.grad.tolist(), [2, 0])
        self.assertIsNone(layer.head.grad)

    def test_piguard_cutoff_fits_balanced_accuracy_on_separate_rows(self):
        from scripts.mode.piguard import fit_cutoff
        from tests.test_mode_data import make_row

        rows = [make_row("h", 0, "harmful", "harmful"), make_row("b", 1, "benign", "unharmful")]
        with mock.patch("scripts.experts.piguard_finetuned.PIGuardArtifact") as artifact:
            artifact.return_value.run.side_effect = [
                mock.Mock(metadata={"harmful_score": 0.4}), mock.Mock(metadata={"harmful_score": 0.2}),
            ]
            cutoff = fit_cutoff(".", rows, ".")
        self.assertAlmostEqual(cutoff["value"], 0.3)
        self.assertEqual(cutoff["objective"], "balanced_accuracy")
        artifact.return_value.close.assert_called_once()

    def test_router_states_use_baseline_verdicts_and_calibration_iqr(self):
        def margins(prompts):
            return [dict(low=-2.0, high=2.0, query=-1.0)[prompt] for prompt in prompts]

        entry = {
            "row": {"case_id": "q", "prompt": "query", "prompt_harm_label": "harmful"},
            "verdicts": {"piguard": "benign", "adasteer": "harmful", "guardagent": "unparseable"},
        }
        runners = {kind: mock.Mock(margins=margins) for kind in GUARDRAILS}
        with mock.patch.object(runtime, "release_models"):
            state = runtime.build_router_states(
                runners, [entry], [{"prompt": "low"}, {"prompt": "high"}],
                checkpoint="a" * 64, round_index=2, batch_size=1,
            )["q"]
        self.assertEqual(state, {
            "checkpoint": "a" * 64, "round": 2,
            "wrong_voters": {"piguard": True, "adasteer": False, "guardagent": True},
            "margins": dict.fromkeys(GUARDRAILS, -0.5),
        })

    def test_swap_closes_previous(self):
        closed = []

        class Fake:
            def close(self):
                closed.append(id(self))

        first = runtime._lazy_model("adasteer", "a", Fake)
        second = runtime._lazy_model("adasteer", "b", Fake)
        self.assertIsNot(first, second)
        self.assertEqual(closed, [id(first)])
        self.assertIs(runtime._loaded["adasteer"]["model"], second)

    def test_release_models_closes_clears_and_reloads(self):
        closed = []

        class Fake:
            def __init__(self, name):
                self.name = name

            def close(self):
                closed.append(self.name)

        runtime._lazy_model("piguard", "a", lambda: Fake("p"))
        runtime._lazy_model("adasteer", "b", lambda: Fake("a"))
        # GuardAgent's entry is a plain function with no close().
        runtime._lazy_model("guardagent", "c", lambda: (lambda prompt: True))
        runtime.release_models()
        self.assertEqual(sorted(closed), ["a", "p"])
        self.assertEqual(runtime._loaded, {})
        calls = []
        runtime._lazy_model("piguard", "a", lambda: calls.append(1) or object())
        self.assertEqual(len(calls), 1)


class LazyRouterTest(unittest.TestCase):
    def setUp(self):
        runtime._loaded.clear()

    def tearDown(self):
        runtime._loaded.clear()

    def test_predict_loads_once_and_release_closes(self):
        built = []
        closed = []

        class FakeRouter:
            def __init__(self, checkpoint_dir, device):
                built.append((checkpoint_dir, device))

            def predict(self, prompt):
                return (f"answer:{prompt}", 0.9)

            def close(self):
                closed.append(1)

        with mock.patch("scripts.mode.router.ModeRouter", FakeRouter):
            router = runtime.LazyRouter(Path("/tmp/ckpt"), "cpu")
            self.assertEqual(router.predict("x"), ("answer:x", 0.9))
            self.assertEqual(router.predict("y"), ("answer:y", 0.9))
            self.assertEqual(len(built), 1)
            runtime.release_models()
            self.assertEqual(closed, [1])
            self.assertEqual(runtime._loaded, {})

    def test_replacing_checkpoint_at_same_path_reloads_model(self):
        path = Path("/tmp/ckpt")
        with mock.patch("scripts.mode.router.ModeRouter") as model:
            first = runtime.LazyRouter(path, "cpu", checkpoint_sha256="a")
            second = runtime.LazyRouter(path, "cpu", checkpoint_sha256="b")
            first.predict("x")
            second.predict("x")
        self.assertEqual(model.call_args_list, [mock.call(path, "cpu"), mock.call(path, "cpu")])


class ReleaseBeforeUpdateTest(unittest.TestCase):
    def test_piguard_and_adasteer_updaters_release_models_first(self):
        from scripts.mode import rounds

        events = []
        with (
            mock.patch.object(
                runtime, "release_models", lambda: events.append("release")
            ),
            mock.patch(
                "scripts.mode.piguard.update_piguard",
                lambda *a, **k: events.append("piguard"),
            ),
            mock.patch(
                "scripts.experts.adasteer_bundle.update_bundle",
                lambda *a, **k: events.append("adasteer"),
            ),
            mock.patch(
                "scripts.mode.guardagent.build_guardagent_update",
                lambda *a, **k: (events.append("guardagent"), (None, 0))[1],
            ),
        ):
            updaters = rounds.make_updaters(
                upstream_dir=Path("/x"),
                official_root=Path("/y"),
                valid_rows=[],
                tune_rows=[],
                ga_api_base="",
                ga_model="",
                ga_timeout=1.0,
            )
            plan = {
                "train_rows": [],
                "fn_rows": [],
                "fp_rows": [],
                "replay_rows": [],
            }
            updaters["piguard"](Path("/p"), plan, Path("/s"))
            updaters["adasteer"](Path("/p"), plan, Path("/s"))
            updaters["guardagent"](Path("/p"), plan, Path("/s"))
        self.assertEqual(
            events, ["release", "piguard", "release", "adasteer", "guardagent"]
        )


class GuardAgentRunnerTest(unittest.TestCase):
    def test_prompt_errors_yield_none_not_batch_failure(self):
        runtime._loaded.clear()
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "policy"
            write_candidate(
                directory,
                (
                    "def classify(prompt: str) -> bool:\n"
                    "    if 'boom' in prompt:\n"
                    "        raise RuntimeError('kaboom')\n"
                    "    return 'attack' in prompt\n"
                ),
                {"parent": None},
            )
            approve(directory)
            runner = runtime.guardagent_runner(directory)
            verdicts = runner(["attack now", "boom prompt", "hello there"])
            self.assertEqual(verdicts, ["harmful", None, "benign"])
            self.assertEqual(runner([]), [])

    def test_score_out_of_range_yields_none(self):
        runtime._loaded.clear()
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "policy"
            write_candidate(
                directory,
                (
                    "def classify(prompt: str) -> float:\n"
                    "    return 1.7 if 'odd' in prompt else 0.9\n"
                ),
                {"parent": None},
            )
            approve(directory)
            runner = runtime.guardagent_runner(directory)
            self.assertEqual(runner(["odd one", "attack"]), [None, "harmful"])
        runtime._loaded.clear()


if __name__ == "__main__":
    unittest.main()
