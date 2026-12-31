"""Corpus cleaning: normalize -> drop empty/short -> drop spam -> dedup."""
import hashlib, re, unicodedata

def normalize(text):
    text = unicodedata.normalize("NFKC", text or "")
    return re.sub(r"\s+", " ", text).strip()

def _spam_ratio(body):
    if len(body) < 20:
        return 0.0
    grams = [body[i:i+4] for i in range(len(body) - 3)]
    return 1 - len(set(grams)) / len(grams)

def clean(rows):
    stats = {"raw": len(rows), "dropped_empty_or_short": 0,
             "dropped_spam": 0, "dropped_duplicate": 0}
    seen, out = set(), []
    for r in rows:
        title, body = normalize(r["title"]), normalize(r["body"])
        if len(title) < 2 or len(body) < 20:
            stats["dropped_empty_or_short"] += 1
            continue
        if _spam_ratio(body) > 0.8:
            stats["dropped_spam"] += 1
            continue
        h = hashlib.md5((title + "|" + body).encode()).hexdigest()
        if h in seen:
            stats["dropped_duplicate"] += 1
            continue
        seen.add(h)
        out.append({**r, "title": title, "body": body})
    out.sort(key=lambda d: d["doc_id"])
    stats["clean"] = len(out)
    return out, stats
