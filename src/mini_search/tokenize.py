"""Chinese tokenization arms (slice 2, remediated 2027-01-02).

Three arms, roles fixed by the adopted method (cocoo adoption after mutual
review, disclosed to the user, not the user choice):
- ``jieba`` -- MAIN dictionary arm. Real jieba, version locked in
  requirements.txt, default dictionary only, NO custom dictionary added.
  Its default dictionary is a standard public dictionary that predates this
  corpus; planted keywords are ordinary Chinese words and most of them are
  naturally in it. Coverage is measured and reported, not hidden.
- ``char_bigram`` -- MAIN contrast arm.
- ``dict_maxmatch`` -- hand-written forward maximum matching over
  data/general_dictionary_v1.txt, DEMOTED to a learning implementation
  (third arm). Slice 2 ran it as a jieba substitute, which deviated from
  the adopted method; it is never the main conclusion.

Main-contrast symmetry: jieba and bigram both keep stopwords (no stopword
removal on either side). Only the learning arm drops stopwords, as before.

Hand dictionary: data/general_dictionary_v1.txt, frozen 2027-01-01. It must
never contain a planted topic keyword (that would copy the answer into the
tokenizer); tests + run_index assert disjointness.
"""
import pathlib
import re
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parents[2]
DICT_PATH = ROOT / "data" / "general_dictionary_v1.txt"
DICT_VERSION = "general_dictionary_v1 (frozen 2027-01-01)"

# Small closed stopword list for the dictionary tokenizer only. Bigram
# tokenization has no stopword step; that asymmetry is part of the ablation
# and is stated in docs/indexing.md.
STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "或", "之", "等", "被", "把", "让",
    "给", "对", "于", "从", "到", "也", "都", "就", "还", "很", "更", "最",
    "不", "没", "有", "为", "以", "而", "但", "吗", "呢", "吧", "啊", "这",
    "那", "我", "你", "他", "她", "它", "们", "个", "些", "上", "下", "中",
    "里", "外", "前", "后", "时", "会", "要", "能", "可", "得", "地", "着",
    "过", "来", "去", "说", "看", "想", "用", "做", "如", "若", "则", "因",
}

_CJK = re.compile(r"[\u4e00-\u9fff]")
_ASCII_WORD = re.compile(r"[a-z0-9]+")


def load_dictionary(path=DICT_PATH):
    words = []
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            words.append(line)
    return words


def _normalize(text):
    return unicodedata.normalize("NFKC", text or "").lower()


def tokenize_dict(text, dictionary):
    """Forward maximum matching against `dictionary` (a set of words).

    ASCII/digit runs are single tokens; punctuation/space are separators;
    unmatched CJK characters fall back to single-character tokens;
    stopwords are dropped.
    """
    text = _normalize(text)
    max_len = max((len(w) for w in dictionary), default=1)
    tokens, i, n = [], 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace() or not (_CJK.match(ch) or ch.isalnum()):
            i += 1
            continue
        if ch.isascii() and ch.isalnum():
            m = _ASCII_WORD.match(text, i)
            tokens.append(m.group(0))
            i = m.end()
            continue
        matched = None
        for length in range(min(max_len, n - i), 1, -1):
            cand = text[i:i + length]
            if cand in dictionary:
                matched = cand
                break
        if matched is None:
            matched = ch
        if matched not in STOPWORDS:
            tokens.append(matched)
        i += len(matched)
    return tokens


def tokenize_bigram(text):
    """Character-bigram tokenization over CJK runs.

    Overlapping bigrams (人工智能 -> 人工/工智/智能); a lone CJK character
    stays a unigram; ASCII/digit runs are single tokens; punctuation and
    spaces break runs (no bigram crosses a separator).
    """
    text = _normalize(text)
    tokens, run = [], []

    def flush(run):
        if len(run) == 1:
            tokens.append(run[0])
        else:
            tokens.extend(run[j] + run[j + 1] for j in range(len(run) - 1))

    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if _CJK.match(ch):
            run.append(ch)
            i += 1
            continue
        if run:
            flush(run)
            run = []
        if ch.isascii() and ch.isalnum():
            m = _ASCII_WORD.match(text, i)
            tokens.append(m.group(0))
            i = m.end()
            continue
        i += 1
    if run:
        flush(run)
    return tokens


def tokenize_jieba(text):
    """Main dictionary arm: real jieba, default dictionary, no custom dict.

    No stopword removal (main-contrast symmetry with char_bigram).
    Punctuation/whitespace-only tokens are dropped; everything else kept.
    Raises ImportError if jieba is not installed -- never silently
    substitutes another tokenizer.
    """
    import jieba  # local import: learning/bigram arms stay stdlib-only
    tokens = []
    for tok in jieba.cut(_normalize(text)):
        tok = tok.strip()
        if tok and any(_CJK.match(c) or c.isalnum() for c in tok):
            tokens.append(tok)
    return tokens


def jieba_info(planted_keywords):
    """Version + default-dictionary hash + planted-keyword coverage."""
    import hashlib
    import importlib.metadata
    import jieba
    dict_path = pathlib.Path(jieba.__file__).parent / "dict.txt"
    raw = dict_path.read_bytes()
    entries = set()
    for line in raw.decode("utf-8").splitlines():
        parts = line.split()
        if parts:
            entries.add(parts[0])
    covered = sorted(k for k in planted_keywords if k in entries)
    missing = sorted(k for k in planted_keywords if k not in entries)
    return {
        "version": importlib.metadata.version("jieba"),
        "default_dictionary_file": "jieba/dict.txt (package default, "
                                   "no custom dictionary added)",
        "default_dictionary_sha256": hashlib.sha256(raw).hexdigest(),
        "default_dictionary_entries": len(entries),
        "planted_keywords_total": len(planted_keywords),
        "planted_keywords_in_default_dictionary": len(covered),
        "planted_keywords_missing": missing,
        "note": "coverage is a property of the standard public dictionary, "
                "reported for honesty; nothing was added to it",
    }
