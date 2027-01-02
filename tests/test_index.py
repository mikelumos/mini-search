import hashlib
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from mini_search.corpus import TOPICS
from mini_search.index import InvertedIndex, build_index
from mini_search.tokenize import load_dictionary, tokenize_bigram, tokenize_dict

ROOT = pathlib.Path(__file__).resolve().parents[1]
DICT = set(load_dictionary())


class TestTokenize(unittest.TestCase):
    def test_dictionary_has_no_planted_keywords(self):
        planted = {k for v in TOPICS.values() for k in v}
        self.assertEqual(DICT & planted, set())

    def test_dict_maxmatch_prefers_longest(self):
        toks = tokenize_dict("近年来许多人开始关注", DICT)
        self.assertEqual(toks, ["近年来", "许多人", "开始关注"])

    def test_dict_splits_planted_keyword_into_subwords(self):
        # 人工智能 is a planted keyword and must NOT be a dictionary token;
        # it falls back to sub-words / single chars.
        toks = tokenize_dict("人工智能", DICT)
        self.assertNotIn("人工智能", toks)
        self.assertEqual("".join(toks), "人工智能")

    def test_dict_drops_stopwords_and_punctuation(self):
        toks = tokenize_dict("足球的比赛，开始了！", DICT)
        self.assertNotIn("的", toks)
        self.assertNotIn("，", toks)
        self.assertIn("比赛", toks)

    def test_dict_ascii_token(self):
        self.assertIn("ai2027", tokenize_dict("AI2027 发布", DICT))

    def test_bigram_overlapping(self):
        self.assertEqual(tokenize_bigram("人工智能"),
                         ["人工", "工智", "智能"])

    def test_bigram_no_cross_punctuation_and_single_char(self):
        self.assertEqual(tokenize_bigram("球，比赛"), ["球", "比赛"])

    def test_empty_text(self):
        self.assertEqual(tokenize_dict("", DICT), [])
        self.assertEqual(tokenize_bigram("，。 "), [])


class TestIndex(unittest.TestCase):
    DOCS = [
        {"doc_id": "d1", "title": "足球比赛", "body": "足球 足球 比赛开始"},
        {"doc_id": "d2", "title": "火锅", "body": "火锅好吃"},
        {"doc_id": "d3", "title": "比赛", "body": "篮球比赛"},
    ]

    def test_postings_tf_df_doclen(self):
        idx = build_index(self.DOCS, tokenize_bigram, "char_bigram")
        self.assertEqual(idx.n_docs, 3)
        self.assertEqual(idx.df("比赛"), 2)          # d1, d3
        self.assertGreaterEqual(idx.tf("足球", "d1"), 2)
        self.assertEqual(idx.doc_len["d2"],
                         len(tokenize_bigram("火锅")) + len(tokenize_bigram("火锅好吃")))
        # format v2: per-field positions, 0-based within the field
        entry = idx.postings["足球"]["d1"]
        self.assertEqual(entry["tf"], len(entry["title"]) + len(entry["body"]))
        self.assertEqual(entry["title"], [0])
        self.assertEqual(idx.format_version, 2)
        self.assertEqual(idx.field_len["d1"]["title"],
                         len(tokenize_bigram("足球比赛")))
        self.assertAlmostEqual(
            idx.avgdl, sum(idx.doc_len.values()) / 3)

    def test_candidates_union_and_oov(self):
        idx = build_index(self.DOCS, tokenize_bigram, "char_bigram")
        self.assertEqual(idx.candidates(["火锅", "不存在词"]), {"d2"})
        self.assertEqual(idx.candidates([]), set())

    def test_duplicate_doc_id_rejected(self):
        idx = InvertedIndex("x")
        idx.add("d1", {"title": ["a"], "body": []})
        with self.assertRaises(ValueError):
            idx.add("d1", {"title": ["b"], "body": []})

    def test_save_load_roundtrip(self):
        idx = build_index(self.DOCS, tokenize_bigram, "char_bigram")
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "idx.json"
            idx.save(p)
            back = InvertedIndex.load(p)
        self.assertEqual(back.to_dict(), idx.to_dict())


class TestPreregistration(unittest.TestCase):
    def test_robustness_frozen_shape(self):
        data = json.loads(
            (ROOT / "data/robustness_queries.json").read_text(encoding="utf-8"))
        self.assertEqual(data["preregistered_on"], "2027-01-01")
        self.assertEqual(len(data["queries"]), 64)
        self.assertEqual(set(data["counts"].values()), {16})
        # synonym queries must not contain a planted keyword or category name
        planted = [k for v in TOPICS.values() for k in v]
        for q in data["queries"]:
            if q["type"] == "synonym_rewrite":
                self.assertFalse(any(k in q["query"] for k in planted), q)
                self.assertFalse(any(c in q["query"] for c in TOPICS), q)
            if q["type"] == "no_relevant_result":
                self.assertIsNone(q["intended_category"])


if __name__ == "__main__":
    unittest.main()
