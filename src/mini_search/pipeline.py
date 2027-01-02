"""Shared loading + arm definitions for run_index / run_bm25.

Arms (roles fixed 2027-01-02 remediation):
- jieba: main dictionary arm (real jieba, default dict, no stopword removal)
- char_bigram: main contrast arm (no stopword removal -- symmetric)
- dict_maxmatch: hand-written learning implementation, third arm only
"""
import csv
import json
import pathlib

from .cleaning import clean
from .corpus import generate_docs, generate_queries, inject_dirty
from .index import build_index
from .tokenize import load_dictionary, tokenize_bigram, tokenize_dict, \
    tokenize_jieba

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "processed"

MAIN_ARMS = ("jieba", "char_bigram")
LEARNING_ARM = "dict_maxmatch"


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


def arm_tokenizers():
    dictionary = set(load_dictionary())
    return {
        "jieba": tokenize_jieba,
        "char_bigram": tokenize_bigram,
        "dict_maxmatch": lambda t: tokenize_dict(t, dictionary),
    }


def build_all_indexes(docs):
    """Return {arm_name: (index, tokenize_fn)} for all three arms."""
    out = {}
    for name, fn in arm_tokenizers().items():
        out[name] = (build_index(docs, fn, name), fn)
    return out
