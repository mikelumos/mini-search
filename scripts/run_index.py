"""Slice 2 remediated (2027-01-02): three tokenization arms + index v2.

Main contrast: jieba (real, default dictionary, no custom dict, no
stopword removal) vs char_bigram (no stopword removal -- symmetric).
dict_maxmatch (hand-written maximum matching) is a learning implementation
only, third arm, never the main conclusion.

Index format v2 stores per-field (title/body) positions + tf.
Ablation is measured on the main dev queries only (planted-keyword qrels =
pipeline validation, not real search quality). The preregistered robustness
subset is NOT touched here.
"""
import hashlib
import json
import pathlib
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from mini_search.corpus import TOPICS
from mini_search.pipeline import OUT, ROOT, build_all_indexes, \
    load_corpus_and_dev
from mini_search.tokenize import DICT_VERSION, jieba_info, load_dictionary, \
    tokenize_bigram, tokenize_dict, tokenize_jieba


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
    assert not overlap, f"hand dictionary contains planted keywords: {overlap}"

    robust = ROOT / "data" / "robustness_queries.json"
    assert robust.exists(), "robustness preregistration must exist"
    robust_sha = hashlib.sha256(robust.read_bytes()).hexdigest()

    docs, dev = load_corpus_and_dev()
    assert len(docs) == 2000, len(docs)
    OUT.mkdir(parents=True, exist_ok=True)
    docs_by_id = {d["doc_id"]: d for d in docs}

    summary = {
        "synthetic_corpus": True,
        "n_docs": len(docs),
        "index_format_version": 2,
        "main_contrast": "jieba vs char_bigram (both no stopword removal)",
        "learning_arm": "dict_maxmatch (hand-written, third arm only)",
        "jieba": jieba_info(sorted(planted)),
        "hand_dictionary": {"version": DICT_VERSION,
                            "size": len(dictionary),
                            "planted_keyword_overlap": sorted(overlap)},
        "robustness_preregistration_sha256": robust_sha,
        "indexes": {},
    }
    for name, (index, fn) in build_all_indexes(docs).items():
        t0 = time.perf_counter()
        path = OUT / f"index_{name}.json"
        index.save(path)
        entry = index.stats()
        entry["index_file_bytes"] = path.stat().st_size
        entry["index_file_md5"] = hashlib.md5(path.read_bytes()).hexdigest()
        entry["dev_ablation"] = ablation(index, dev, fn, docs_by_id)
        summary["indexes"][name] = entry
        print(f"{name}: vocab={entry['vocab_size']} "
              f"postings={entry['posting_entries']} "
              f"avg_doc_len={entry['avg_doc_len_tokens']} "
              f"cand_recall={entry['dev_ablation']['mean_candidate_recall_planted_qrels']} "
              f"mean_cand={entry['dev_ablation']['mean_candidate_set_size']}")
    print(f"jieba {summary['jieba']['version']}, default dict sha256 "
          f"{summary['jieba']['default_dictionary_sha256'][:16]}..., "
          f"planted coverage "
          f"{summary['jieba']['planted_keywords_in_default_dictionary']}/64, "
          f"missing {summary['jieba']['planted_keywords_missing']}")

    examples = ["人工智能最近有什么新变化吗", "足球比赛什么时候开始",
                "火锅底料怎么选"]
    summary["tokenization_examples"] = {
        q: {"jieba": tokenize_jieba(q),
            "char_bigram": tokenize_bigram(q),
            "dict_maxmatch": tokenize_dict(q, dictionary)}
        for q in examples}
    with open(OUT / "index_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
    print("wrote", OUT / "index_summary.json")


if __name__ == "__main__":
    main()
