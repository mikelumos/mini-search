"""Slice 3: BM25 ranking on the three indexes (2027-01-02).

Parameter selection on dev ONLY (100 queries, planted-keyword qrels =
pipeline validation, not real search quality). Test queries and the
preregistered robustness subset are not touched; formal evaluation is
slice 4.

Grid: k1 in [0.9, 1.2, 1.5, 2.0], b in [0.3, 0.5, 0.75, 1.0], selected per
arm by dev NDCG@10 (macro average; ties -> smaller k1, then smaller b).
The textbook default (k1=1.2, b=0.75) is reported alongside so the gain
from tuning on dev is visible and not overstated.
"""
import hashlib
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from mini_search.bm25 import ndcg_at_k, recall_at_k, search
from mini_search.pipeline import OUT, build_all_indexes, load_corpus_and_dev

K1_GRID = [0.9, 1.2, 1.5, 2.0]
B_GRID = [0.3, 0.5, 0.75, 1.0]
DEFAULT = (1.2, 0.75)


def evaluate(index, dev, tokenize_fn, k1, b):
    ndcgs, recalls, cand_recalls = [], [], []
    for q in dev:
        qtokens = tokenize_fn(q["query"])
        ranked = [d for d, _ in search(index, qtokens, k1, b, topk=10)]
        ndcgs.append(ndcg_at_k(ranked, q["qrels"], 10))
        recalls.append(recall_at_k(ranked, q["qrels"], 10))
        cand = index.candidates(qtokens)
        cand_recalls.append(len(cand & set(q["qrels"])) / len(q["qrels"]))
    return {
        "ndcg_at_10": round(statistics.mean(ndcgs), 4),
        "recall_at_10": round(statistics.mean(recalls), 4),
        "candidate_recall_ceiling": round(statistics.mean(cand_recalls), 4),
    }


def main():
    docs, dev = load_corpus_and_dev()
    assert len(docs) == 2000 and len(dev) == 100
    OUT.mkdir(parents=True, exist_ok=True)

    summary = {
        "synthetic_corpus": True,
        "selection_set": "dev 100 queries, planted-keyword qrels "
                         "(pipeline validation only, not real search quality)",
        "untouched": "test queries + preregistered robustness subset "
                     "(first evaluated in slice 4)",
        "idf": "ln(1 + (N - df + 0.5) / (df + 0.5))",
        "query_terms": "deduplicated; ties break by doc_id ascending",
        "grid": {"k1": K1_GRID, "b": B_GRID,
                 "selection_metric": "dev NDCG@10 macro average, "
                                     "ties -> smaller k1 then smaller b"},
        "arms": {},
    }
    indexes = build_all_indexes(docs)
    for name, (index, fn) in indexes.items():
        path = OUT / f"index_{name}.json"
        index.save(path)  # keep on-disk indexes in sync with format v2
        grid = []
        for k1 in K1_GRID:
            for b in B_GRID:
                m = evaluate(index, dev, fn, k1, b)
                grid.append({"k1": k1, "b": b, **m})
        best = max(grid, key=lambda r: (r["ndcg_at_10"], -r["k1"], -r["b"]))
        default = next(r for r in grid
                       if (r["k1"], r["b"]) == DEFAULT)
        summary["arms"][name] = {
            "role": "main" if name in ("jieba", "char_bigram")
                    else "learning (third arm, not main conclusion)",
            "best_on_dev": best,
            "default_params": default,
            "grid": grid,
        }
        print(f"{name}: best k1={best['k1']} b={best['b']} "
              f"NDCG@10={best['ndcg_at_10']} Recall@10={best['recall_at_10']} "
              f"(default NDCG@10={default['ndcg_at_10']}, "
              f"candidate ceiling={best['candidate_recall_ceiling']})")

    # One worked example so a reader can see scores, not just metrics.
    index, fn = indexes["jieba"]
    example_query = dev[0]["query"]
    best = summary["arms"]["jieba"]["best_on_dev"]
    summary["example"] = {
        "query": example_query,
        "query_tokens_jieba": fn(example_query),
        "params": {"k1": best["k1"], "b": best["b"]},
        "top5": [{"doc_id": d, "score": round(s, 4),
                  "grade": dev[0]["qrels"].get(d, 0)}
                 for d, s in search(index, fn(example_query),
                                    best["k1"], best["b"], topk=5)],
    }
    out = OUT / "bm25_summary.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
    print("wrote", out, "md5", hashlib.md5(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
