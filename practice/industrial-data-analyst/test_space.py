"""Test the static, four-file Space export without an account or network access."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import build_space
from case_replay import CASES, replay


class SpaceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "site"
        self.files = build_space.build(self.folder)

    def read(self, name):
        return (self.folder / name).read_text(encoding="utf-8")

    def test_static_assets_and_digest(self):
        self.assertEqual(set(self.files), {"index.html", "data.js", "README.md", "SHA256SUMS"})
        self.assertEqual(set(self.files), {p.name for p in self.folder.iterdir()})
        self.assertEqual((self.folder / "index.html").read_bytes(), build_space.PAGE.read_text(encoding="utf-8").encode("utf-8"))
        self.assertIn("data.js", self.read("index.html"))
        self.assertIn("sdk: static\n", self.read("README.md"))
        self.assertIn("app_file: index.html\n", self.read("README.md"))
        self.assertIn("只读存档", self.read("README.md"))
        lines = self.read("SHA256SUMS").splitlines()
        self.assertEqual([row.split("  ")[1] for row in lines], sorted(set(self.files) - {"SHA256SUMS"}))
        for line in lines:
            digest, name = line.split("  ")
            self.assertEqual(digest, hashlib.sha256((self.folder / name).read_bytes()).hexdigest())
        release = build_space.ROOT/"results/2026-12-29/space.json"
        digests = {n: hashlib.sha256((self.folder/n).read_bytes()).hexdigest() for n in self.files}
        self.assertEqual(digests, json.loads(release.read_text("utf-8"))["file_sha256"])
        html = self.folder.parent/"windows.html"
        html.write_bytes(self.read("index.html").replace("\n", "\r\n").encode())
        second = self.folder.parent / "second"
        with patch.object(build_space, "PAGE", html):
            build_space.build(second)
        self.assertEqual(self.read("SHA256SUMS"), (second / "SHA256SUMS").read_text("utf-8"))
        with self.assertRaises(FileExistsError):
            build_space.build(self.folder)

    def test_frozen_cases_and_full_week(self):
        js = self.read("data.js").strip()
        self.assertTrue(js.startswith("window.REPORT = ") and js.endswith(";"))
        data = json.loads(js.removeprefix("window.REPORT = ")[:-1])
        self.assertEqual(set(data), {"week", "cases"})
        self.assertEqual(len(data["cases"]), 16)
        self.assertEqual(data["cases"], [replay(uid) for uid in CASES])
        self.assertEqual(sum(r["executions"] for r in data["cases"]), 9)
        week = data["week"]
        self.assertEqual((week["stops"], week["minutes"]), (32, 1475))
        self.assertEqual(sum(r["stops"] for r in week["daily"]), 34)
        for key, size in (("timeline", 32), ("by_line", 4), ("by_cause", 5), ("daily", 7)):
            self.assertEqual(len(week[key]), size)
            self.assertEqual(sum(r["minutes"] for r in week[key]), 1475)

    def test_private_markers_block_export(self):
        path = self.folder.parent / "bad"
        for marker in ("hf_" + "z"*32, "ghp_" + "x"*24, "/home/" + "example/files",
                       "D" + ":/demo/model", "REPORT_SNAPSHOT", "holdout_events.json"):
            with self.subTest(marker=marker[:3]), patch.object(build_space, "CARD", marker):
                with self.assertRaisesRegex(ValueError, "Unexpected private marker"):
                    build_space.build(path)
                self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
