"""Inverted index (slice 2): term -> {doc_id: tf}, plus doc lengths.

Plain-language picture: a book's index at the back. For every word, list
which documents contain it and how many times (tf = term frequency).
doc_len / avgdl are stored now because BM25 (slice 3) needs them for
length normalization; df (document frequency) is len(postings[term]).

Title and body are indexed together as one text (title + body) in v1;
field-weighted scoring is a later decision, not silently baked in here.
"""
import collections
import json


class InvertedIndex:
    def __init__(self, tokenizer_name):
        self.tokenizer_name = tokenizer_name
        self.postings = {}          # term -> {doc_id: tf}
        self.doc_len = {}           # doc_id -> token count
        self.n_docs = 0

    @property
    def avgdl(self):
        return sum(self.doc_len.values()) / self.n_docs if self.n_docs else 0.0

    def df(self, term):
        return len(self.postings.get(term, {}))

    def add(self, doc_id, tokens):
        if doc_id in self.doc_len:
            raise ValueError(f"duplicate doc_id {doc_id}")
        self.doc_len[doc_id] = len(tokens)
        self.n_docs += 1
        for term, tf in collections.Counter(tokens).items():
            self.postings.setdefault(term, {})[doc_id] = tf

    def candidates(self, query_tokens):
        """Union of posting lists: every doc containing >=1 query term."""
        out = set()
        for term in set(query_tokens):
            out.update(self.postings.get(term, {}))
        return out

    def stats(self):
        posting_entries = sum(len(v) for v in self.postings.values())
        total_tokens = sum(self.doc_len.values())
        singletons = sum(1 for v in self.postings.values() if len(v) == 1)
        return {
            "tokenizer": self.tokenizer_name,
            "n_docs": self.n_docs,
            "vocab_size": len(self.postings),
            "posting_entries": posting_entries,
            "total_tokens": total_tokens,
            "avg_doc_len_tokens": round(self.avgdl, 2),
            "avg_df": round(posting_entries / len(self.postings), 2)
                      if self.postings else 0.0,
            "singleton_terms": singletons,
        }

    def to_dict(self):
        return {
            "tokenizer": self.tokenizer_name,
            "n_docs": self.n_docs,
            "doc_len": dict(sorted(self.doc_len.items())),
            "postings": {t: dict(sorted(d.items()))
                         for t, d in sorted(self.postings.items())},
        }

    @classmethod
    def from_dict(cls, data):
        idx = cls(data["tokenizer"])
        idx.n_docs = data["n_docs"]
        idx.doc_len = dict(data["doc_len"])
        idx.postings = {t: dict(d) for t, d in data["postings"].items()}
        assert idx.n_docs == len(idx.doc_len)
        return idx

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, sort_keys=True)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def build_index(docs, tokenize_fn, tokenizer_name):
    """docs: iterable of dicts with doc_id/title/body."""
    idx = InvertedIndex(tokenizer_name)
    for d in docs:
        idx.add(d["doc_id"], tokenize_fn(d["title"] + " " + d["body"]))
    return idx
