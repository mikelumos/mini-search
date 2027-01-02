"""BM25 ranking (slice 3) + dev-selection metrics.

Plain-language picture: a document scores higher when it contains rare
query words (IDF), when a query word appears more often but with
diminishing returns (tf saturation, controlled by k1), and when the
document is not just long (length normalization, controlled by b).

IDF variant (fixed here, stated in docs/bm25.md):
    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
This is the non-negative Robertson form: a term in every document still
gets a small positive weight instead of a negative one.

Query terms are deduplicated (query tf is not modelled; dev queries are
single planted keywords). Ties break by doc_id ascending, deterministically.

Metrics here are ONLY for dev parameter selection in slice 3. The formal
offline evaluation (test + preregistered robustness subset) is slice 4.
Dev qrels come from planted keywords: pipeline validation, not real
search quality.
"""
import math


def idf(index, term):
    df = index.df(term)
    if df == 0:
        return 0.0
    return math.log(1.0 + (index.n_docs - df + 0.5) / (df + 0.5))


def bm25_score(index, doc_id, query_tokens, k1=1.2, b=0.75):
    dl = index.doc_len[doc_id]
    avgdl = index.avgdl or 1.0
    score = 0.0
    for term in dict.fromkeys(query_tokens):  # unique, order-stable
        tf = index.tf(term, doc_id)
        if tf == 0:
            continue
        denom = tf + k1 * (1.0 - b + b * dl / avgdl)
        score += idf(index, term) * (tf * (k1 + 1.0)) / denom
    return score


def search(index, query_tokens, k1=1.2, b=0.75, topk=10):
    """Return [(doc_id, score), ...] over the candidate union, best first."""
    scored = [(d, bm25_score(index, d, query_tokens, k1, b))
              for d in index.candidates(query_tokens)]
    scored.sort(key=lambda x: (-x[1], x[0]))
    return scored[:topk]


def recall_at_k(ranked_doc_ids, qrels, k=10):
    if not qrels:
        return 0.0
    hits = sum(1 for d in ranked_doc_ids[:k] if d in qrels)
    return hits / len(qrels)


def ndcg_at_k(ranked_doc_ids, qrels, k=10):
    """Graded NDCG: gain = 2^grade - 1, discount = log2(rank + 1)."""
    dcg = sum((2 ** qrels.get(d, 0) - 1) / math.log2(i + 2)
              for i, d in enumerate(ranked_doc_ids[:k]))
    ideal = sorted(qrels.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0
