"""Offline transfer, interrupted-write and release rotation tests."""

import io
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import backup


class BackupTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "run"
        self.folder = Path(tmp.name) / "saved"
        self.source.mkdir()
        self.folder.mkdir()
        self.state = {"release": "test"}
        self.args = Namespace(host=None, remote=str(self.source))
        self.published = {}
        self.count = 0

    def fake_gh(self, *args):
        if args[0] == "api":
            if "?" in args[1]:
                return "[]"
            return json.dumps(
                {
                    "tag_name": "test",
                    "prerelease": True,
                    "assets": list(self.published.values()),
                }
            )
        if args[1] == "create":
            return ""
        self.assertEqual(args[1], "upload")
        path = Path(args[3])
        self.assertEqual("--clobber" in args, path.name in self.published)
        self.count += 1
        self.published[path.name] = {
            "name": path.name,
            "digest": "sha256:" + backup.sha(path),
            "updated_at": str(self.count),
            "id": self.count,
        }
        return ""

    def test_rotation(self):
        (self.source / "adapter-1.safetensors").write_bytes(b"adapter")
        (self.source / "sample.jsonl").write_bytes(b"do not upload")
        with patch.object(backup, "gh", self.fake_gh):
            for value in [b"one", b"two", b"three", b"three"]:
                (self.source / "latest.pt").write_bytes(value)
                for name in backup.FILES:
                    backup.pull(self.args, self.folder, self.state, name)
                backup.mirror(self.folder, self.state)
        self.assertEqual(self.count, 4)
        self.assertEqual(
            set(self.published), {"resume-a.pt", "resume-b.pt", "adapter-1.safetensors"}
        )
        self.assertEqual(
            (self.folder / self.state["latest.pt"]["file"]).read_bytes(), b"three"
        )
        self.assertEqual(
            (self.folder / self.state["previous"]["file"]).read_bytes(), b"two"
        )
        self.assertFalse((self.folder / "sample.jsonl").exists())
        for name, item in self.published.items():
            self.assertEqual(item["digest"], "sha256:" + backup.sha(self.folder / name))

    def test_corruption(self):
        (self.source / "latest.pt").write_bytes(b"valid")
        backup.pull(self.args, self.folder, self.state, "latest.pt")
        for data in (b"bad", b"ba"):
            with self.assertRaises(ValueError):
                backup.receive(
                    io.BytesIO(b"0" * 64 + b" 3\n" + data), self.folder, "latest.pt"
                )
        self.assertFalse((self.folder / "latest.pt.partial").exists())
        self.assertEqual((self.folder / "resume-a.pt").read_bytes(), b"valid")


if __name__ == "__main__":
    unittest.main()
