"""Chinese tokenization, two ways, for an ablation (slice 2).

Honest boundary: jieba is NOT installed in this environment (verified
2027-01-01, import fails). The dictionary tokenizer below is a hand-written
forward maximum-matching substitute, labelled as such everywhere; it is not
jieba and no jieba numbers are claimed. Decision recorded in progress log:
not installing a new dependency for this slice -- stdlib-only keeps the
project reproducible in one command, and maximum matching is the teaching
point here; a real system would use a maintained segmenter + real dictionary.

Dictionary: data/general_dictionary_v1.txt, frozen 2027-01-01. It must never
contain a planted topic keyword from corpus generation (that would copy the
answer into the tokenizer); tests + run_index assert disjointness.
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
