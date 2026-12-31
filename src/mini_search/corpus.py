"""Synthetic Chinese document corpus generation (seed-fixed, reproducible).

Honest boundary: documents are generated from templates + topic vocabularies.
They are NOT real web pages. Relevance judgments in queries are derived from
the planted topic/keyword structure, so later NDCG numbers measure whether
the retrieval stack recovers planted structure, not real-world search quality.
"""
import random

SEED = 20261231
N_DOCS = 2000
N_QUERIES = 200

TOPICS = {
    "科技": ["人工智能","芯片","大模型","机器人","云计算","算法","开源","数据库"],
    "体育": ["足球","篮球","马拉松","奥运","网球","训练","联赛","冠军"],
    "美食": ["火锅","面条","烘焙","咖啡","烧烤","菜谱","餐厅","小吃"],
    "旅游": ["古镇","海岛","徒步","机票","酒店","攻略","自驾","景点"],
    "财经": ["股票","基金","利率","通胀","债券","财报","投资","银行"],
    "健康": ["睡眠","运动","营养","疫苗","体检","心理","康复","饮食"],
    "教育": ["考研","课程","教师","教材","考试","留学","培训","学校"],
    "娱乐": ["电影","音乐","综艺","游戏","小说","演唱会","动漫","剧集"],
}
FILLER = ["近年来","许多人开始关注","专家表示","数据显示","值得注意的是","与此同时",
          "在日常生活中","越来越多的案例表明","研究人员指出","从长远来看"]
TAIL = ["这一趋势仍在持续","相关讨论也越来越热烈","未来值得继续观察",
        "这为后续发展提供了参考","不同观点之间仍有争议","实践中需要结合具体情况"]

def generate_docs(seed=SEED, n=N_DOCS):
    rng = random.Random(seed)
    cats = list(TOPICS)
    docs = []
    for i in range(n):
        cat = cats[i % len(cats)] if i < len(cats) else rng.choice(cats)
        kws = rng.sample(TOPICS[cat], k=rng.randint(2, 4))
        # 10% cross-topic noise keywords (real corpora are not pure)
        if rng.random() < 0.10:
            other = rng.choice([c for c in cats if c != cat])
            kws.append(rng.choice(TOPICS[other]))
        title = f"{kws[0]}：{rng.choice(FILLER)}的新变化"
        sents = []
        for _ in range(rng.randint(3, 6)):
            kw = rng.choice(kws)
            sents.append(f"{rng.choice(FILLER)}，{kw}成为{cat}领域的重要话题，{rng.choice(TAIL)}。")
        docs.append({
            "doc_id": f"doc{i:05d}", "title": title, "body": "".join(sents),
            "category": cat, "keywords": kws, "day": rng.randint(0, 29),
        })
    return docs

def inject_dirty(docs, seed=SEED):
    """Append duplicates / empty / spam rows, return (rows, counts)."""
    rng = random.Random(seed + 1)
    rows = list(docs)
    dups = [dict(rng.choice(docs)) for _ in range(100)]
    empty = [{"doc_id": f"dirty_empty{i}", "title": "", "body": " ",
              "category": "未知", "keywords": [], "day": 0} for i in range(50)]
    spam = [{"doc_id": f"dirty_spam{i}", "title": "广告广告广告",
             "body": "点击购买点击购买" * 30, "category": "未知",
             "keywords": [], "day": 0} for i in range(50)]
    rows += dups + empty + spam
    rng.shuffle(rows)
    return rows, {"duplicate": len(dups), "empty": len(empty), "spam": len(spam)}

def generate_queries(docs, seed=SEED, n=N_QUERIES):
    """Queries from topic keywords; qrels = docs whose planted keywords contain
    the query keyword (grade 2 if also title contains it, else 1)."""
    rng = random.Random(seed + 2)
    pairs = [(c, k) for c, ks in TOPICS.items() for k in ks]
    queries = []
    for i in range(n):
        cat, kw = pairs[i % len(pairs)] if i < len(pairs) else rng.choice(pairs)
        qrels = {}
        for d in docs:
            if kw in d["keywords"]:
                qrels[d["doc_id"]] = 2 if kw in d["title"] else 1
        queries.append({"query_id": f"q{i:04d}", "query": kw, "category": cat,
                        "qrels": qrels})
    return queries
