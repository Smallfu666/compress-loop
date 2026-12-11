"""CPU-only contract for scoring a subset against a complete baseline: python -m unittest discover -s kvhack/tests."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.compare import baseline_reference, match_identities


def row(i="a", **kw):
    return dict(id=i, item_hash=i, protocol="agnostic:mask=normal") | kw


def identity(i="a"):
    # What the harness knows before the model revision, and therefore the protocol, is available.
    return dict(id=i, item_hash=i)


class PartialBaselineTests(unittest.TestCase):
    def test_subset_matches_a_complete_baseline(self):
        base_rows = [row(score=0.0), row("b", score=0.5), row("c", score=0.0)]
        match_identities(base_rows, [identity("b")])
        scores, coverage = baseline_reference(base_rows, [row("b", score=1.0)])
        self.assertEqual(scores, {"b": 0.5})
        self.assertEqual(coverage, "PARTIAL 1/3")

    def test_complete_run_is_labelled_complete(self):
        _, coverage = baseline_reference([row(score=1.0), row("b", score=1.0)],
                                         [row(score=1.0), row("b", score=1.0)])
        self.assertEqual(coverage, "COMPLETE 2/2")

    def test_baseline_missing_an_item_is_still_rejected(self):
        with self.assertRaisesRegex(ValueError, "extra=1"):
            match_identities([row()], [identity("a"), identity("b")])

    def test_hash_mismatch_is_caught_before_the_model(self):
        with self.assertRaisesRegex(ValueError, "item_hash differs"):
            match_identities([row()], [dict(id="a", item_hash="other")])

    def test_protocol_mismatch_is_still_rejected(self):
        with self.assertRaisesRegex(ValueError, "protocol differs"):
            baseline_reference([row()], [row(protocol="legacy")])

    def test_zero_baseline_sum_only_counts_this_run(self):
        base_rows = [row("a", score=0.0), row("b", score=2.0)]
        scores, _ = baseline_reference(base_rows, [row("b", score=1.0)])
        self.assertEqual(scores, {"b": 2.0})
        with self.assertRaisesRegex(ValueError, "baseline score sum"):
            baseline_reference(base_rows, [row("a", score=1.0)])

    def test_harness_checks_identities_before_loading_the_model(self):
        src = (Path(__file__).resolve().parents[1] / "harness.py").read_text()
        self.assertLess(src.index("match_identities("), src.index("AutoTokenizer.from_pretrained"))


if __name__ == "__main__":
    unittest.main()
