import pathlib, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from mini_search.corpus import generate_docs, inject_dirty, generate_queries, TOPICS
from mini_search.cleaning import clean, normalize

class TestCorpus(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(generate_docs(n=50), generate_docs(n=50))
    def test_categories_covered(self):
        docs = generate_docs(n=200)
        self.assertEqual({d["category"] for d in docs}, set(TOPICS))
    def test_cleaning_recovers_base(self):
        docs = generate_docs(n=300)
        rows, dirty = inject_dirty(docs)
        out, stats = clean(rows)
        self.assertEqual(len(out), 300)
        self.assertEqual(stats["dropped_duplicate"], dirty["duplicate"])
        self.assertEqual(stats["dropped_empty_or_short"], dirty["empty"])
        self.assertEqual(stats["dropped_spam"], dirty["spam"])
    def test_normalize_fullwidth(self):
        self.assertEqual(normalize("ＡＢＣ　  测试"), "ABC 测试")
    def test_queries_have_qrels(self):
        docs = generate_docs(n=500)
        qs = generate_queries(docs, n=64)
        self.assertTrue(all(len(q["qrels"]) > 0 for q in qs))
        self.assertTrue(all(g in (1, 2) for q in qs for g in q["qrels"].values()))
    def test_doc_ids_unique(self):
        docs = generate_docs()
        self.assertEqual(len({d["doc_id"] for d in docs}), len(docs))

if __name__ == "__main__":
    unittest.main()
