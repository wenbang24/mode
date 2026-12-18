"""Offline tests for the Drive create-or-overwrite upload path."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import marimo as mo
import mode_router
import mode_rounds

from scripts.mode import failures, generator, rounds, storage
from scripts.mode import router_labels
from scripts.mode.storage import drive_put_file, finish_step


class _Response:
    def __init__(self, payload):
        self._payload = payload

    def execute(self):
        return self._payload


class FakeFiles:
    """Drive v3 files resource that records list/create/update calls."""

    def __init__(self, listing=None):
        self.calls = []
        self.listing = {"files": []} if listing is None else listing

    def list(self, **kwargs):
        self.calls.append(("list", kwargs))
        return _Response(self.listing)

    def create(self, **kwargs):
        self.calls.append(("create", kwargs))
        return _Response({"id": "created-id"})

    def update(self, **kwargs):
        self.calls.append(("update", kwargs))
        return _Response({"id": kwargs.get("fileId")})


class DrivePutFileTest(unittest.TestCase):
    def test_creates_when_absent(self):
        files = FakeFiles()
        file_id = drive_put_file(
            files, "parent-1", "report.json", "/tmp/report.json", "media"
        )
        self.assertEqual(file_id, "created-id")
        create_calls = [call for name, call in files.calls if name == "create"]
        self.assertEqual(len(create_calls), 1)
        self.assertEqual(
            create_calls[0]["body"],
            {"name": "report.json", "parents": ["parent-1"]},
        )
        self.assertIs(create_calls[0]["media_body"], "media")
        self.assertFalse([call for name, call in files.calls if name == "update"])

    def test_updates_in_place_when_one_match(self):
        files = FakeFiles({"files": [{"id": "old-id"}]})
        file_id = drive_put_file(
            files, "parent-1", "report.json", "/tmp/report.json", "media"
        )
        self.assertEqual(file_id, "old-id")
        update_calls = [call for name, call in files.calls if name == "update"]
        self.assertEqual(len(update_calls), 1)
        self.assertEqual(update_calls[0]["fileId"], "old-id")
        self.assertIs(update_calls[0]["media_body"], "media")
        self.assertFalse([call for name, call in files.calls if name == "create"])

    def test_raises_on_duplicates(self):
        files = FakeFiles({"files": [{"id": "a"}, {"id": "b"}]})
        with self.assertRaises(ValueError) as context:
            drive_put_file(files, "parent-1", "report.json", "/tmp/x", "media")
        self.assertIn("report.json", str(context.exception))
        self.assertFalse([call for name, call in files.calls if name == "update"])
        self.assertFalse([call for name, call in files.calls if name == "create"])

    def test_escapes_quotes_and_backslashes_in_query(self):
        files = FakeFiles()
        drive_put_file(files, "parent-1", "it's a \\b.json", "/tmp/x", "media")
        list_call = next(call for name, call in files.calls if name == "list")
        self.assertIn("it\\'s a \\\\b.json", list_call["q"])
        self.assertIn("'parent-1' in parents", list_call["q"])
        self.assertIn("trashed = false", list_call["q"])


class _FakeMemoryFS:
    def __init__(self):
        self.files = {}
        self.directories = set()

    def makedirs(self, path, exist_ok=False):
        self.directories.add(path.rstrip("/"))

    def put_file(self, source, destination):
        self.files[destination] = Path(source).read_bytes()
        parent = destination.rsplit("/", 1)[0] if "/" in destination else ""
        self.makedirs(parent, exist_ok=True)


class FinishStepTest(unittest.TestCase):
    router_metadata = router_labels.profile_metadata("split-a", {}, guardagent_generator=generator.identity())

    def router_completion(self, output, metadata=None):
        metadata = self.router_metadata if metadata is None else metadata
        profile = output.with_name("profile.json")
        storage.write_json(profile, {"metadata": metadata, "plan": {}})
        _, provenance = router_labels.load_profile(profile, metadata)
        storage.write_json(output / "data" / "train.jsonl", {"case_id": "training"})
        storage.write_json(output / "data" / "validation.jsonl", {"case_id": "validation"})
        provenance["label_dataset_sha256"] = router_labels.label_dataset_hashes(output / "data")
        storage.write_json(output / "data" / "provenance.json", provenance)
        return provenance

    def test_rq2_default_upload_excludes_working_files(self):
        fs = _FakeMemoryFS()
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            _, paths = mode_router.router_paths.run(
                Path=Path, WORKSPACE=workspace,
                mode_rounds=SimpleNamespace(
                    verdicts_path=lambda workspace: workspace / "verdicts.jsonl",
                    shared_dir=lambda root, *_: root / "shared",
                ),
                mode_verdicts=SimpleNamespace(VerdictStore=lambda path: path),
                router_dir_control=SimpleNamespace(value=workspace / "artifacts/mode/router/majority"),
                stateful_router_control=SimpleNamespace(value=False),
                s0={},
                splits={"manifest": {"fingerprint": "split-a"}},
            )
            root, output = paths["root"], paths["router_dir"]
            for name in ("piguard_cache/bundle.json", "updates/piguard/fold/version/best_model.pth"):
                artifact = root / name
                artifact.parent.mkdir(parents=True, exist_ok=True)
                artifact.write_bytes(b"working file")
            storage.write_json(output / "done.json", self.router_completion(output))
            (output / "labeling_summary.json").write_bytes(b"labels")
            storage.write_json(output / "stateful/data/train.jsonl", {"case_id": "rebuilt"})
            stateful = "MoDE/rq2/guardrail-mistakes-v1/stateful/data/train.jsonl"
            fs.files[stateful] = b"verified stateful labels"
            mode_router.upload.run(
                drive_control=SimpleNamespace(value=True), fs=fs, mo=mo,
                router_dir=output, mode_storage=storage, json=json,
                mode_failures=failures, router_labels=router_labels,
                metadata=self.router_metadata, profile_path=output.with_name("profile.json"),
            )
            self.assertEqual(set(fs.files), {
                stateful,
                "MoDE/rq2/guardrail-mistakes-v1/done.json", "MoDE/rq2/guardrail-mistakes-v1/labeling_summary.json",
                "MoDE/rq2/guardrail-mistakes-v1/data/train.jsonl",
                "MoDE/rq2/guardrail-mistakes-v1/data/validation.jsonl",
                "MoDE/rq2/guardrail-mistakes-v1/data/provenance.json",
            })
            self.assertEqual(fs.files[stateful], b"verified stateful labels")

    def test_rq2_upload_rejects_legacy_or_veto_completion(self):
        fs = _FakeMemoryFS()
        destination = "MoDE/rq2/guardrail-mistakes-v1/labeling_summary.json"
        fs.files[destination] = b"existing majority labels"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "router"
            root.mkdir()
            (root / "labeling_summary.json").write_bytes(b"selected output")
            stale_metadata = router_labels.profile_metadata("split-a", {})
            stale = self.router_completion(root, stale_metadata)
            current = self.router_completion(root)
            for done in ({}, {"primary_vote": "veto"}, {"primary_vote": "majority"},
                         {"primary_vote": "majority", "label_recipe": router_labels.LABEL_RECIPE},
                         stale, current):
                with self.subTest(done=done):
                    if done == stale:
                        self.router_completion(root, stale_metadata)
                    elif done == current:
                        self.router_completion(root)
                    storage.write_json(root / "done.json", done)
                    mode_router.upload.run(
                        drive_control=SimpleNamespace(value=True), fs=fs, mo=mo,
                        router_dir=root, mode_storage=storage, json=json,
                        mode_failures=failures, router_labels=router_labels,
                        metadata=self.router_metadata, profile_path=root.with_name("profile.json"),
                    )
                    expected = (b"selected output" if done == current
                                else b"existing majority labels")
                    self.assertEqual(fs.files[destination], expected)
                    self.assertEqual(json.loads((root / "done.json").read_bytes()), done)

    def test_recovered_router_labels_invalidate_prior_training(self):
        fs = _FakeMemoryFS()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "router"
            checkpoint = root / "checkpoint"
            storage.write_json(checkpoint / "config.json", {"mock_model": True})
            storage.write_json(root / "done.json", self.router_completion(root))
            rounds.router_checkpoint_sha256(checkpoint)
            storage.append_jsonl(root / "data" / "validation.jsonl", {"case_id": "recovered"})
            storage.write_json(root / "labeling_summary.json", {"validation": 2})
            storage.write_json(root / "training_summary.json", {"validation": 1})
            with self.assertRaisesRegex(ValueError, "Router checkpoint is stale"):
                rounds.router_checkpoint_sha256(checkpoint)
            mode_router.upload.run(
                drive_control=SimpleNamespace(value=True), fs=fs, mo=mo,
                router_dir=root, mode_storage=storage, json=json,
                mode_failures=failures, router_labels=router_labels,
                metadata=self.router_metadata, profile_path=root.with_name("profile.json"),
            )
            self.assertFalse(fs.files)

    def test_rq1_notebook_upload_preserves_legacy_files(self):
        fs = _FakeMemoryFS()
        report = "arms/P-fn_only/round_1/measure/measures.json"
        legacy = f"MoDE/{report}"
        fs.files[legacy] = b"legacy"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / report
            path.parent.mkdir(parents=True)
            path.write_bytes(b"frozen")
            mode_rounds.upload.run(
                drive_control=SimpleNamespace(value=True), fs=fs, mo=mo,
                root=root, mode_storage=storage,
            )
        self.assertEqual(fs.files[legacy], b"legacy")
        self.assertEqual(fs.files[f"MoDE/rq1/frozen-experts/majority/{report}"], b"frozen")

    def test_finish_step_uploads_done_marker_last_and_skips_checkpoints(self):
        if importlib.util.find_spec("fsspec"):
            import fsspec

            fs = fsspec.filesystem("memory")
        else:
            fs = _FakeMemoryFS()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            completed = root / "completed"
            (completed / "nested").mkdir(parents=True)
            (completed / "nested" / "result.jsonl").write_text('{"id": 1}\n')
            (completed / "checkpoint").mkdir()
            (completed / "checkpoint" / "weights.bin").write_bytes(b"do not upload")
            (completed / "epochs").mkdir()
            (completed / "epochs" / "checkpoint").write_bytes(b"do not upload")
            upload_order = []
            put_file = fs.put_file

            def track_upload(source, destination):
                upload_order.append(destination)
                put_file(source, destination)

            fs.put_file = track_upload
            finish_step(completed, {"complete": True}, fs, "MoDE/upsampling/prep/completed")
            self.assertTrue(upload_order[-1].endswith("/done.json"))
            self.assertFalse(any("checkpoint" in path or "/epochs/" in path for path in upload_order))


if __name__ == "__main__":
    unittest.main()
