# mini-search：端到端迷你搜索系统作品集（合成语料）

与 [mini-recommender](https://github.com/mikelumos/mini-recommender) 成对的搜索侧作品集：分词、倒排索引、BM25、离线评估、查询理解、在线服务、监控与索引更新，一条命令复现（复现脚本在切片 8 落地）。

**诚实边界（先说清）**：语料是种子固定的合成中文文档（模板+主题词表生成），不是真实网页；查询相关性标注来自生成时埋入的主题/关键词结构，后续 NDCG 衡量的是检索栈能否找回埋入结构，不代表真实搜索质量。真实语料下分词词典、相关性标注、点击日志都要另行建设。

## 切片进度
- [x] 切片 1 骨架 + 语料流水线（2026-12-31）
- [x] 切片 2 分词与倒排索引（2027-01-01）
- [x] 切片 3 BM25 排序（2027-01-02，含切片 2 补救：jieba 主臂 + 索引 v2 positions）
- [ ] 切片 4 离线评估（NDCG/MRR）
- [ ] 切片 5 查询理解/同义词与纠错
- [ ] 切片 6 在线服务接口
- [ ] 切片 7 监控与索引更新
- [ ] 切片 8 README 复现
- [ ] 切片 9 作品集收尾

## 切片 1 结果
见 docs/corpus.md 与 data/processed/corpus_summary.json。运行：`python3 scripts/run_corpus.py`，测试：`python3 -m unittest discover -s tests -v`。

## 切片 2 结果
分词消融 + 倒排索引，见 docs/indexing.md（含 2027-01-02 修订）；稳健性子集在建索引前预注册冻结，见 docs/robustness-preregistration.md。

## 切片 3 结果
先补救切片 2 口径偏差（jieba==0.42.1 真装作词典主臂、默认词典哈希、64 埋入关键词覆盖 61/64 如实报告；手写最大匹配降为学习臂；索引格式 v2 分字段 positions），再跑 BM25：主对照 jieba vs 字 bigram（两臂都不去停用词），dev 100 条选参（埋入 qrels 只算流水线验证），jieba NDCG@10=0.8118、bigram 0.8107，参数不敏感如实记录。见 docs/bm25.md。运行：`python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python scripts/run_index.py && .venv/bin/python scripts/run_bm25.py`。
