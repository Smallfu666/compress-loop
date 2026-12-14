"""CPU-only contract tests for tools/make_bench2.py and tools/bench2.py: split, length band, scoring, hashes.

They run without torch, a tokenizer or a model: the split code takes token counts, and the hash check takes
item_hash values that the run path fills from harness.item_identity.
"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KVH = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(KVH, "tools"))
import bench2  # noqa: E402
import make_bench2  # noqa: E402


def candidates(task, n=40, lo=4096, hi=16384):
    """One task's rows, spread over the band, with the hash rank make_bench2 uses."""
    out = []
    for i in range(n):
        tokens = lo + (i * 311) % (hi - lo + 1)
        out.append({
            "task": task, "source": "longbench", "source_id": f"{task}-src-{i}",
            "context": f"context {i}", "question": f"question {i}", "answer_prefix": "Answer:",
            "answer": ["x"], "max_new_tokens": 8, "tokens": tokens,
            "ctx_sha256": make_bench2.sha256_text(f"context {i}"),
            "rank": make_bench2.rank_key(task, f"{task}-src-{i}"),
        })
    return out


class SplitTest(unittest.TestCase):
    def test_splits_are_disjoint_complete_and_reproducible(self):
        rows = candidates("lb_demo")
        items, short = make_bench2.build(rows, make_bench2.SPLIT_SIZES)
        self.assertEqual(short, [])
        self.assertEqual(len(items), sum(make_bench2.SPLIT_SIZES.values()))
        ids = [r["id"] for r in items]
        self.assertEqual(len(ids), len(set(ids)))
        per_split = {}
        for r in items:
            per_split.setdefault(r["split"], []).append(r["id"])
        self.assertEqual({k: len(v) for k, v in per_split.items()},
                         {"dev": 6, "validation": 6, "test": 12})
        self.assertFalse(set(per_split["dev"]) & set(per_split["validation"]))
        self.assertFalse(set(per_split["dev"]) & set(per_split["test"]))
        self.assertFalse(set(per_split["validation"]) & set(per_split["test"]))
        again, _ = make_bench2.build(rows, make_bench2.SPLIT_SIZES)
        self.assertEqual([(r["id"], r["split"]) for r in items], [(r["id"], r["split"]) for r in again])
        # Different rank input order must not change the answer either.
        shuffled, _ = make_bench2.build(list(reversed(rows)), make_bench2.SPLIT_SIZES)
        self.assertEqual([r["id"] for r in items], [r["id"] for r in shuffled])

    def test_every_split_sees_every_length_bucket(self):
        items, _ = make_bench2.build(candidates("lb_demo"), make_bench2.SPLIT_SIZES)
        for split in ("dev", "validation", "test"):
            buckets = [make_bench2.length_bucket(r["ctx_tokens"]) for r in items if r["split"] == split]
            self.assertEqual(sorted(set(buckets)), [0, 1, 2], split)

    def test_small_task_keeps_the_same_shape(self):
        sizes = make_bench2.plan_sizes(12, make_bench2.SPLIT_SIZES)
        self.assertEqual(sizes, {"dev": 3, "validation": 3, "test": 6})
        self.assertEqual(make_bench2.plan_sizes(24, make_bench2.SPLIT_SIZES), make_bench2.SPLIT_SIZES)

    def test_duplicate_contexts_are_capped(self):
        rows = candidates("lb_demo", n=10)
        rows += [dict(rows[0], source_id="copy", rank=make_bench2.rank_key("lb_demo", "copy"),
                      question="other question")]
        kept = make_bench2.dedupe(rows)
        per_ctx = {}
        for r in kept:
            per_ctx[r["ctx_sha256"]] = per_ctx.get(r["ctx_sha256"], 0) + 1
        self.assertLessEqual(max(per_ctx.values()), make_bench2.MAX_PER_CONTEXT)


class BandTest(unittest.TestCase):
    def test_bucket_boundaries(self):
        self.assertEqual(make_bench2.length_bucket(4096), 0)
        self.assertEqual(make_bench2.length_bucket(8191), 0)
        self.assertEqual(make_bench2.length_bucket(8192), 1)
        self.assertEqual(make_bench2.length_bucket(12287), 1)
        self.assertEqual(make_bench2.length_bucket(12288), 2)
        self.assertEqual(make_bench2.length_bucket(16384), 2)
        for bad in (4095, 16385, 0):
            with self.assertRaises(ValueError):
                make_bench2.length_bucket(bad)

    def test_items_stay_inside_the_band(self):
        rows = candidates("lb_demo", n=40)
        inside = [r for r in rows if 4096 <= r["tokens"] <= 16384]
        items, _ = make_bench2.build(inside, make_bench2.SPLIT_SIZES)
        self.assertTrue(all(4096 <= r["ctx_tokens"] <= 16384 for r in items))
        outside = dict(rows[0], source_id="too-long", context="other", tokens=30000,
                       ctx_sha256=make_bench2.sha256_text("other"),
                       rank=make_bench2.rank_key("lb_demo", "too-long"))
        with self.assertRaises(ValueError):
            make_bench2.build(rows + [outside], make_bench2.SPLIT_SIZES)


class ScoringTest(unittest.TestCase):
    def test_substring(self):
        self.assertEqual(bench2.substring_hit("The answer is Paris.", "Paris"), 1.0)
        self.assertEqual(bench2.substring_hit("The answer is Paris.", "paris"), 1.0)
        self.assertEqual(bench2.substring_hit("The answer is Paris.", "London"), 0.0)

    def test_token_f1(self):
        self.assertAlmostEqual(bench2.word_f1("Paris is the capital", "Paris capital"), 0.8)
        self.assertAlmostEqual(bench2.word_f1("paris", "Paris"), 1.0)
        self.assertEqual(bench2.word_f1("London", "Paris"), 0.0)
        self.assertEqual(bench2.word_f1("", "Paris"), 0.0)
        with self.assertRaises(ValueError):
            bench2.word_f1("Paris", " . ")

    def test_difflib_ratio(self):
        self.assertAlmostEqual(bench2.difflib_ratio("Paris", "paris"), 1.0)
        self.assertAlmostEqual(bench2.difflib_ratio("paris", "paris france"), 2 * 5 / 17)
        self.assertEqual(bench2.difflib_ratio("London", "Paris"), 0.0)

    def test_three_scores_per_item_and_best_reference(self):
        row = bench2.score_row("The answer is Paris", ["London", "Paris"])
        self.assertEqual(set(row), {"substring", "token_f1", "difflib"})
        self.assertEqual(row["substring"], 1.0)
        self.assertAlmostEqual(row["token_f1"], 0.5)
        self.assertAlmostEqual(row["difflib"], 0.5)
        self.assertEqual(bench2.score_row("The answer is Paris", ["London"])["substring"], 0.0)
        self.assertEqual(bench2.score_row("Paris", ["Paris"])["difflib"], 1.0)
        with self.assertRaises(ValueError):
            bench2.score_row("Paris", [])

    def test_mrcr_score_needs_the_prefix(self):
        self.assertEqual(bench2.mrcr_score("ABC123a poem", ["ABC123a poem"], "ABC123"), 1.0)
        self.assertEqual(bench2.mrcr_score("Here: ABC123a poem", ["ABC123a poem"], "ABC123"), 0.0)
        self.assertEqual(bench2.mrcr_score("ABC123a poem", ["ABC123a poem"], ""), 0.0)
        self.assertEqual(bench2.mrcr_score("ABC123xyz", ["ABC123qqq"], "ABC123"), 0.0)


class BaselineTest(unittest.TestCase):
    def rows(self, n=3):
        return [{"id": f"i{i}", "item_hash": f"h{i}"} for i in range(n)]

    def baseline(self, rows):
        return [dict(r, substring=1.0, token_f1=0.5, difflib=0.7) for r in rows]

    def test_matching_baseline(self):
        rows = self.rows()
        self.assertEqual(bench2.check_baseline(self.baseline(rows), rows), "3/3")
        self.assertEqual(bench2.check_baseline(self.baseline(rows), rows[:2]), "2/3")

    def test_hash_mismatch_is_an_error(self):
        rows = self.rows()
        base = self.baseline(rows)
        base[1]["item_hash"] = "other"
        with self.assertRaises(ValueError):
            bench2.check_baseline(base, rows)

    def test_missing_item_or_hash_is_an_error(self):
        rows = self.rows()
        with self.assertRaises(ValueError):
            bench2.check_baseline(self.baseline(rows[:2]), rows)
        with self.assertRaises(ValueError):
            bench2.check_baseline([{"id": "i0", "substring": 1.0, "token_f1": 1.0, "difflib": 1.0}], rows[:1])

    def test_baseline_without_the_bench2_metrics_is_rejected(self):
        rows = self.rows()
        with self.assertRaises(ValueError):
            bench2.check_baseline([{"id": "i0", "item_hash": "h0", "score": 1.0}], rows[:1])


class SplitSelectionTest(unittest.TestCase):
    def test_default_is_dev_and_test_needs_an_explicit_split(self):
        self.assertIsNone(bench2.parser().parse_args([]).split)
        with tempfile.TemporaryDirectory() as d:
            for name in ("bench2-dev.jsonl", "bench2-test.jsonl"):
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    f.write(json.dumps({"id": "x", "task": "lb_demo", "context": "c", "question": "q",
                                        "answer_prefix": "", "answer": ["a"], "max_new_tokens": 1,
                                        "split": name[7:-6]}) + "\n")
            a = bench2.parser().parse_args(["--data", d])
            self.assertTrue(bench2.resolve(a).endswith("bench2-dev.jsonl"))
            a = bench2.parser().parse_args(["--data", d, "--split", "test"])
            self.assertTrue(bench2.resolve(a).endswith("bench2-test.jsonl"))
            with self.assertRaises(SystemExit):
                bench2.resolve(bench2.parser().parse_args(["--data", os.path.join(d, "bench2-test.jsonl")]))
            a = bench2.parser().parse_args(["--data", os.path.join(d, "bench2-test.jsonl"), "--split", "test"])
            self.assertTrue(bench2.resolve(a).endswith("bench2-test.jsonl"))

    def test_empty_directory_fails_loudly(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                bench2.resolve(bench2.parser().parse_args(["--data", d]))


class SummaryTest(unittest.TestCase):
    def test_p_per_metric_and_worst_group(self):
        rows = [
            {"id": "a", "source": "longbench", "orig": 100, "nbytes": 10, "t_total": 2.0,
             "substring": 1.0, "token_f1": 0.8, "difflib": 0.9},
            {"id": "b", "source": "mrcr", "orig": 100, "nbytes": 20, "t_total": 5.0,
             "substring": 0.0, "token_f1": 0.2, "difflib": 0.5},
        ]
        base = {"a": {"substring": 1.0, "token_f1": 1.0, "difflib": 1.0},
                "b": {"substring": 1.0, "token_f1": 0.5, "difflib": 0.5}}
        summ = bench2.summarize(rows, base)
        self.assertAlmostEqual(summ["ratio"], 200 / 30)
        self.assertAlmostEqual(summ["max_t"], 5.0)
        self.assertAlmostEqual(summ["P"]["token_f1"], 100 * 1.0 / 1.5, delta=0.01)
        self.assertAlmostEqual(summ["by_dataset"]["mrcr"]["P"]["substring"], 0.0)
        self.assertEqual(summ["worst_by_metric"]["substring"], {"P": 0.0, "dataset": "mrcr"})
        self.assertIsNone(bench2.summarize(rows, {})["P"]["token_f1"])


if __name__ == "__main__":
    unittest.main()
