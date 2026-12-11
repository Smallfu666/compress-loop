"""CPU-only comparison contract: python -m unittest discover -s kvhack/tests."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.compare import match_rows


def row(i="a", **kw):
    return dict(id=i, item_hash=i, protocol="agnostic:mask=normal") | kw


class CompareTests(unittest.TestCase):
    def test_same_items(self):
        base, run = match_rows([row(), row("b")], [row("b"), row()])
        self.assertEqual(set(base), set(run))

    def test_incomplete_requires_explicit_partial(self):
        with self.assertRaisesRegex(ValueError, "item sets differ"):
            match_rows([row(), row("b")], [row()])
        match_rows([row(), row("b")], [row()], partial=True)

    def test_partial_cannot_hide_extra_items(self):
        with self.assertRaisesRegex(ValueError, "extra=1"):
            match_rows([row()], [row(), row("b")], partial=True)

    def test_changed_item(self):
        with self.assertRaisesRegex(ValueError, "item_hash differs"):
            match_rows([row()], [row(item_hash="other")])

    def test_wrong_protocol(self):
        with self.assertRaisesRegex(ValueError, "protocol differs"):
            match_rows([row()], [row(protocol="legacy")])

    def test_mixed_protocols(self):
        with self.assertRaisesRegex(ValueError, "mixed"):
            match_rows([row(), row("b", protocol="legacy")], [row()])

    def test_duplicate_and_legacy(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            match_rows([row(), row()], [row()])
        with self.assertRaisesRegex(ValueError, "missing item identity"):
            match_rows([{"id": "a"}], [row()])
