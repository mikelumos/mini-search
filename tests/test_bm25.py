import importlib.util
import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from mini_search.bm25 import bm25_score, idf, ndcg_at_k, recall_at_k, search
from mini_search.index import build_index
from mini_search.tokenize import tokenize_bigram

HAS_JIEBA = importlib.util.find_spec("jieba") is not None

DOCS = [
    {"doc_id": "d1", "title": "足球", "body": "足球 足球 足球"},
    {"doc_id": "d2", "title": "足球", "body": "比赛 开始"},
    {"doc_id": "d3", "title": "火锅", "body": "火锅 好吃"},
]


def ws(text):
    return text.split()


class TestBM25(unittest.TestCase):
    def setUp(self):
        self.idx = build_index(DOCS, ws, "ws")

    def test_idf_rare_term_higher_and_nonnegative(self):
        self.assertGreater(idf(self.idx, "火锅"), idf(self.idx, "足球"))
        self.assertGreaterEqual(idf(self.idx, "足球"), 0.0)
        self.assertEqual(idf(self.idx, "不存在"), 0.0)

    def test_tf_saturation(self):
        # More occurrences score higher, but each extra one adds less.
        docs = [{"doc_id": f"d{i}", "title": "", "body": " ".join(["球"] * i)}
                for i in (1, 2, 4, 8)]
        idx = build_index(docs, ws, "ws")
        scores = [bm25_score(idx, f"d{i}", ["球"], k1=1.2, b=0.0)
                  for i in (1, 2, 4, 8)]
        self.assertEqual(scores, sorted(scores))
        gains = [scores[i + 1] - scores[i] for i in range(3)]
        self.assertGreater(gains[0], gains[1])
        self.assertGreater(gains[1], gains[2])

    def test_length_normalization(self):
        docs = [{"doc_id": "short", "title": "", "body": "球"},
                {"doc_id": "long", "title": "",
                 "body": "球 " + " ".join([" filler"] * 20)}]
        idx = build_index(docs, ws, "ws")
        self.assertGreater(bm25_score(idx, "short", ["球"], b=0.75),
                           bm25_score(idx, "long", ["球"], b=0.75))
        # b=0 turns length normalization off: same tf -> same score
        self.assertAlmostEqual(bm25_score(idx, "short", ["球"], b=0.0),
                               bm25_score(idx, "long", ["球"], b=0.0))

    def test_search_order_and_tiebreak(self):
        ranked = search(self.idx, ["足球"], topk=10)
        self.assertEqual(ranked[0][0], "d1")       # highest tf
        self.assertNotIn("d3", [d for d, _ in ranked])
        self.assertEqual(search(self.idx, ["不存在"]), [])

    def test_metrics_hand_computed(self):
        qrels = {"a": 2, "b": 1, "c": 1}
        self.assertAlmostEqual(recall_at_k(["a", "x"], qrels, 2), 1 / 3)
        self.assertAlmostEqual(ndcg_at_k(["a", "b", "c"], qrels, 3), 1.0)
        expected = ((2 ** 1 - 1) / math.log2(2)
                    + (2 ** 2 - 1) / math.log2(3)) / (
                    (2 ** 2 - 1) / math.log2(2)
                    + (2 ** 1 - 1) / math.log2(3)
                    + (2 ** 1 - 1) / math.log2(4))
        self.assertAlmostEqual(ndcg_at_k(["b", "a"], qrels, 3), expected)


@unittest.skipUnless(HAS_JIEBA, "jieba not installed (main arm needs it)")
class TestJiebaArm(unittest.TestCase):
    def test_jieba_keeps_stopwords_no_custom_dict(self):
        from mini_search.tokenize import tokenize_jieba
        toks = tokenize_jieba("足球的比赛开始了")
        self.assertIn("的", toks)          # no stopword removal (symmetry)
        self.assertIn("足球", toks)        # standard dictionary word

    def test_jieba_info_coverage_shape(self):
        from mini_search.corpus import TOPICS
        from mini_search.tokenize import jieba_info
        planted = sorted({k for v in TOPICS.values() for k in v})
        info = jieba_info(planted)
        self.assertEqual(info["planted_keywords_total"], 64)
        self.assertEqual(
            info["planted_keywords_in_default_dictionary"]
            + len(info["planted_keywords_missing"]), 64)
        self.assertEqual(len(info["default_dictionary_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
