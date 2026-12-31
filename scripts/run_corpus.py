"""Slice 1 pipeline: generate -> inject dirty -> clean -> queries -> summary."""
import csv, hashlib, json, pathlib, statistics, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from mini_search.corpus import SEED, generate_docs, inject_dirty, generate_queries
from mini_search.cleaning import clean

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"

def main():
    docs = generate_docs()
    rows, dirty = inject_dirty(docs)
    clean_docs, stats = clean(rows)
    # quality gates
    assert stats["clean"] == len(docs), stats
    assert len({d["doc_id"] for d in clean_docs}) == len(clean_docs)
    assert all(len(d["body"]) >= 20 for d in clean_docs)
    queries = generate_queries(clean_docs)
    dev, test = queries[::2], queries[1::2]  # deterministic interleaved split
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "corpus.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "title", "body", "category", "keywords", "day"])
        for d in clean_docs:
            w.writerow([d["doc_id"], d["title"], d["body"], d["category"],
                        " ".join(d["keywords"]), d["day"]])
    with open(OUT / "queries.json", "w", encoding="utf-8") as f:
        json.dump({"dev": dev, "test": test}, f, ensure_ascii=False, sort_keys=True)
    cats = {}
    for d in clean_docs:
        cats[d["category"]] = cats.get(d["category"], 0) + 1
    lens = [len(d["title"]) + len(d["body"]) for d in clean_docs]
    rel = [len(q["qrels"]) for q in queries]
    summary = {
        "seed": SEED, "synthetic": True, "dirty_injected": dirty,
        "cleaning": stats, "categories": dict(sorted(cats.items())),
        "doc_len_chars": {"mean": round(statistics.mean(lens), 1),
                          "min": min(lens), "max": max(lens)},
        "queries": {"total": len(queries), "dev": len(dev), "test": len(test),
                    "mean_relevant_per_query": round(statistics.mean(rel), 1),
                    "min_relevant": min(rel), "max_relevant": max(rel)},
    }
    with open(OUT / "corpus_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
    for name in ["corpus.csv", "queries.json", "corpus_summary.json"]:
        md5 = hashlib.md5((OUT / name).read_bytes()).hexdigest()
        print(f"{name} md5={md5}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
