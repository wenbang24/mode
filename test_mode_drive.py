"""Offline tests for the Drive create-or-overwrite upload path."""

import unittest

from scripts.upsampling import drive_put_file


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


if __name__ == "__main__":
    unittest.main()
