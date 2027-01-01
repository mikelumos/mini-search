"""Slice 2: tokenization ablation (dictionary max-matching vs char bigram)
+ inverted index construction for both.

jieba is not installed in this environment (verified 2027-01-01); the
dictionary tokenizer is a hand-written maximum-matching substitute and is
labelled as such. No jieba run is claimed.

Ablation is measured on the main dev queries only (planted-keyword qrels =
pipeline validation, not real search quality). The preregistered robustness
subset (data/robustness_queries.json) is NOT touched here: it is not used
for tuning and is first evaluated in slice 4.
"""
import csv
import hashlib
import json
import pathlib
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from mini_search.cleaning import clean
from mini_search.corpus import TOPICS, generate_docs, generate_queries, inject_dirty
from mini_search.index import build_index
from mini_search.tokenize import (
    DICT_VERSION, load_dictionary, tokenize_bigram, tokenize_dict,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"


def load_corpus_and_dev():
    corpus_csv, queries_json = OUT / "corpus.csv", OUT / "queries.json"
    if corpus_csv.exists() and queries_json.exists():
        with open(corpus_csv, encoding="utf-8") as f:
            docs = list(csv.DictReader(f))
        dev = json.loads(queries_json.read_text(encoding="utf-8"))["dev"]
        return docs, dev
    # Deterministic regeneration (same seed/pipeline as slice 1) so a fresh
    # clone without the gitignored CSV/JSON can still build the index.
    docs, _ = clean(inject_dirty(generate_docs())[0])
    return docs, generate_queries(docs)[::2]


def ablation(index, dev, tokenize_fn, docs_by_id):
    cand_sizes, cand_recalls, oov, verbatim = [], [], [], []
    for q in dev:
        qtokens = tokenize_fn(q["query"])
        oov.append(sum(1 for t in qtokens if index.df(t) == 0) / len(qtokens)
                   if qtokens else 1.0)
        cand = index.candidates(qtokens)
        relevant = set(q["qrels"])
        cand_sizes.append(len(cand))
        cand_recalls.append(len(cand & relevant) / len(relevant))
        # Ceiling check: a planted keyword does not always appear in the
        # document text (sentences sample from the keyword list), so even
        # perfect verbatim matching cannot reach candidate recall 1.0.
        verbatim.append(sum(
            1 for d in relevant
            if q["query"] in docs_by_id[d]["title"] + docs_by_id[d]["body"])
            / len(relevant))
    return {
        "mean_relevant_containing_query_verbatim": round(
            statistics.mean(verbatim), 4),
        "dev_queries": len(dev),
        "mean_candidate_set_size": round(statistics.mean(cand_sizes), 1),
        "mean_candidate_recall_planted_qrels": round(
            statistics.mean(cand_recalls), 4),
        "mean_query_oov_token_rate": round(statistics.mean(oov), 4),
        "note": "planted-keyword qrels: pipeline validation only, "
                "not real search quality",
    }


def main():
    dictionary = set(load_dictionary())
    planted = {k for v in TOPICS.values() for k in v}
    overlap = dictionary & planted
    assert not overlap, f"dictionary contains planted keywords: {overlap}"

    robust = ROOT / "data" / "robustness_queries.json"
    assert robust.exists(), "robustness preregistration must exist before indexing"
    robust_sha = hashlib.sha256(robust.read_bytes()).hexdigest()

    docs, dev = load_corpus_and_dev()
    assert len(docs) == 2000, len(docs)
    OUT.mkdir(parents=True, exist_ok=True)

    summary = {
        "synthetic_corpus": True,
        "n_docs": len(docs),
        "dictionary": {"version": DICT_VERSION, "size": len(dictionary),
                       "planted_keyword_overlap": sorted(overlap)},
        "jieba_installed": False,
        "dictionary_tokenizer": "hand-written forward maximum matching "
                                "(jieba substitute, not jieba)",
        "robustness_preregistration_sha256": robust_sha,
        "indexes": {},
    }
    tokenizers = [
        ("dict_maxmatch", lambda t: tokenize_dict(t, dictionary)),
        ("char_bigram", tokenize_bigram),
    ]
    for name, fn in tokenizers:
        t0 = time.perf_counter()
        index = build_index(docs, fn, name)
        build_s = time.perf_counter() - t0
        path = OUT / f"index_{name}.json"
        index.save(path)
        entry = index.stats()
        entry["index_file_bytes"] = path.stat().st_size
        entry["index_file_md5"] = hashlib.md5(path.read_bytes()).hexdigest()
        entry["dev_ablation"] = ablation(
            index, dev, fn, {d["doc_id"]: d for d in docs})
        summary["indexes"][name] = entry
        print(f"{name}: build {build_s:.2f}s (stdout only, not in summary) "
              f"vocab={entry['vocab_size']} postings={entry['posting_entries']} "
              f"avg_doc_len={entry['avg_doc_len_tokens']} "
              f"cand_recall={entry['dev_ablation']['mean_candidate_recall_planted_qrels']} "
              f"mean_cand={entry['dev_ablation']['mean_candidate_set_size']}")

    examples = ["人工智能最近有什么新变化吗", "足球比赛什么时候开始", "火锅底料怎么选"]
    summary["tokenization_examples"] = {
        q: {"dict_maxmatch": tokenize_dict(q, dictionary),
            "char_bigram": tokenize_bigram(q)} for q in examples}
    with open(OUT / "index_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
