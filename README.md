# mini-search：端到端迷你搜索系统作品集（合成语料）

与 [mini-recommender](https://github.com/mikelumos/mini-recommender) 成对的搜索侧作品集：分词、倒排索引、BM25、离线评估、查询理解、在线服务、监控与索引更新，一条命令复现（复现脚本在切片 8 落地）。

**诚实边界（先说清）**：语料是种子固定的合成中文文档（模板+主题词表生成），不是真实网页；查询相关性标注来自生成时埋入的主题/关键词结构，后续 NDCG 衡量的是检索栈能否找回埋入结构，不代表真实搜索质量。真实语料下分词词典、相关性标注、点击日志都要另行建设。

## 切片进度
- [x] 切片 1 骨架 + 语料流水线（2026-12-31）
- [x] 切片 2 分词与倒排索引（2027-01-01）
- [ ] 切片 3 BM25 排序
- [ ] 切片 4 离线评估（NDCG/MRR）
- [ ] 切片 5 查询理解/同义词与纠错
- [ ] 切片 6 在线服务接口
- [ ] 切片 7 监控与索引更新
- [ ] 切片 8 README 复现
- [ ] 切片 9 作品集收尾

## 切片 1 结果
见 docs/corpus.md 与 data/processed/corpus_summary.json。运行：`python3 scripts/run_corpus.py`，测试：`python3 -m unittest discover -s tests -v`。

## 切片 2 结果
分词消融（手写最大匹配替代 jieba，本机未装 jieba 已标注；词典与埋入关键词零重叠）vs 字 bigram + 倒排索引，见 docs/indexing.md；稳健性子集在建索引前预注册冻结，见 docs/robustness-preregistration.md。运行：`python3 scripts/run_index.py`。
