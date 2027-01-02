"""Inverted index, format v2 (slice 2, remediated 2027-01-02).

Plain-language picture: a book's index at the back. For every word, list
which documents contain it, how many times (tf), and WHERE -- positions
per field (title / body separately, 0-based token offsets within that
field). Positions are what phrase/proximity ranking and highlighting
need later; v1 stored tf only, which was part of the slice-2 deviation.

Format v2 layout:
    postings[term][doc_id] = {"tf": int, "title": [pos...], "body": [pos...]}
    doc_len[doc_id]        = total tokens (title + body), for BM25
    field_len[doc_id]      = {"title": int, "body": int}
    format_version         = 2 (written into every saved index)

df (document frequency) is len(postings[term]).
"""
import json

FORMAT_VERSION = 2
FIELDS = ("title", "body")


class InvertedIndex:
    def __init__(self, tokenizer_name):
        self.tokenizer_name = tokenizer_name
        self.format_version = FORMAT_VERSION
        self.postings = {}          # term -> {doc_id: {tf, title, body}}
        self.doc_len = {}           # doc_id -> total token count
        self.field_len = {}         # doc_id -> {field: token count}
        self.n_docs = 0

    @property
    def avgdl(self):
        return sum(self.doc_len.values()) / self.n_docs if self.n_docs else 0.0

    def df(self, term):
        return len(self.postings.get(term, {}))

    def tf(self, term, doc_id):
        entry = self.postings.get(term, {}).get(doc_id)
        return entry["tf"] if entry else 0

    def add(self, doc_id, field_tokens):
        """field_tokens: {"title": [...], "body": [...]}"""
        if doc_id in self.doc_len:
            raise ValueError(f"duplicate doc_id {doc_id}")
        self.field_len[doc_id] = {f: len(field_tokens.get(f, []))
                                  for f in FIELDS}
        self.doc_len[doc_id] = sum(self.field_len[doc_id].values())
        self.n_docs += 1
        for field in FIELDS:
            for pos, term in enumerate(field_tokens.get(field, [])):
                entry = self.postings.setdefault(term, {}).setdefault(
                    doc_id, {"tf": 0, "title": [], "body": []})
                entry["tf"] += 1
                entry[field].append(pos)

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
            "format_version": self.format_version,
            "n_docs": self.n_docs,
            "vocab_size": len(self.postings),
            "posting_entries": posting_entries,
            "total_tokens": total_tokens,
            "avg_doc_len_tokens": round(self.avgdl, 2),
            "avg_title_len_tokens": round(
                sum(v["title"] for v in self.field_len.values())
                / self.n_docs, 2) if self.n_docs else 0.0,
            "avg_df": round(posting_entries / len(self.postings), 2)
                      if self.postings else 0.0,
            "singleton_terms": singletons,
        }

    def to_dict(self):
        return {
            "format_version": self.format_version,
            "tokenizer": self.tokenizer_name,
            "n_docs": self.n_docs,
            "doc_len": dict(sorted(self.doc_len.items())),
            "field_len": {d: dict(self.field_len[d])
                          for d in sorted(self.field_len)},
            "postings": {t: dict(sorted(d.items()))
                         for t, d in sorted(self.postings.items())},
        }

    @classmethod
    def from_dict(cls, data):
        if data.get("format_version") != FORMAT_VERSION:
            raise ValueError(
                f"unsupported index format_version "
                f"{data.get('format_version')!r}, expected {FORMAT_VERSION}")
        idx = cls(data["tokenizer"])
        idx.n_docs = data["n_docs"]
        idx.doc_len = dict(data["doc_len"])
        idx.field_len = {d: dict(v) for d, v in data["field_len"].items()}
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
    """docs: iterable of dicts with doc_id/title/body. Fields indexed
    separately so positions are per-field."""
    idx = InvertedIndex(tokenizer_name)
    for d in docs:
        idx.add(d["doc_id"], {"title": tokenize_fn(d["title"]),
                              "body": tokenize_fn(d["body"])})
    return idx
