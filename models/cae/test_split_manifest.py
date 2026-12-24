"""Exercise CAE split checks without loading PyTorch or running inference."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .split_manifest import require_split


ROOT = Path(__file__).resolve().parents[2]
LF = b'{\n  "seed": 42,\n  "train": ["001", "002"],\n  "validation": ["003"]\n}\n'
CRLF = LF.replace(b"\n", b"\r\n")


class SplitManifestTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "sample.json"

    def test_lf_and_crlf_in_both_directions(self):
        for current in (LF, CRLF):
            self.path.write_bytes(current)
            for archived in (LF, CRLF):
                self.assertEqual(require_split(self.path, sha256(archived).hexdigest()),
                                 sha256(current).hexdigest())
            self.assertEqual(self.path.read_bytes(), current)

    def test_changed_content_or_order_is_rejected(self):
        for changed in (LF.replace(b"001", b"004"), LF.replace(b"42", b"43"),
                        LF.replace(b'"001", "002"', b'"002", "001"'), LF.rstrip(b"\n")):
            with self.subTest(changed=changed):
                self.path.write_bytes(changed)
                with self.assertRaises(ValueError):
                    require_split(self.path, sha256(CRLF).hexdigest())

    def test_irregular_line_endings_are_rejected(self):
        for raw in (LF.replace(b"\n", b"\r\n", 1), LF.replace(b"\n", b"\r")):
            self.path.write_bytes(raw)
            for archived in (LF, raw):
                with self.assertRaises(ValueError):
                    require_split(self.path, sha256(archived).hexdigest())

    def test_both_published_runs_match_all_15_splits(self):
        paths = {p.stem: p for p in (ROOT / "splits").glob("*.json")}
        self.assertEqual(len(paths), 15)
        for name in ("reference-cae16", "adjusted-cae16"):
            report = ROOT / "outputs" / "cae" / name / "run.json"
            categories = json.loads(report.read_text(encoding="utf-8"))["categories"]
            self.assertEqual(set(categories), set(paths))
            for cat, entry in categories.items():
                with self.subTest(run=name, category=cat):
                    require_split(paths[cat], entry["split_sha256"])
