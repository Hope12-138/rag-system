# RAG 系统基线评测

- 运行时间：2026-12-25T21:53:25+08:00
- 模型：`qwen2.5:3b` / embedding：`nomic-embed-text`
- 知识库：36 个文档块，4 个来源文件
- 评测集：`rag-system-baseline`（30 题，top_k=3）

## 总览

| 指标 | 结果 |
|---|---:|
| 全部通过率 | 24/30（80.0%） |
| 可回答问题的答对率 | 71.4%（21 题） |
| 可回答问题的来源正确率 | 76.2% |
| 应当拒答题的拒答率 | 100.0%（6 题） |
| 寒暄固定回复正确率 | 100.0%（3 题） |
| 平均耗时 | 2.9 秒 |
| 中位耗时 | 2.14 秒 |

> 判定方式：可答问题要求未拒答、命中所列关键词组达到要求、且来源文件正确；应当拒答的问题必须返回固定拒答句且不带来源。这里没有额外的 LLM 裁判。

## 分类结果

| 类别 | 通过 / 总数 | 通过率 |
|---|---:|---:|
| answer | 14 / 18 | 77.8% |
| followup | 1 / 3 | 33.3% |
| refuse | 6 / 6 | 100.0% |
| smalltalk | 3 / 3 | 100.0% |

## 失败案例

### ai_vector_db_examples（answer）

- 问题：常见的向量数据库有哪些？
- 原因：被拒答；来源不符：期望 'AI基础知识.md'，实际 []
- 耗时：1.62 秒
- 回答：根据知识库中的资料，我无法回答这个问题。
- 来源：[]

### db_hash_index_queries（answer）

- 问题：哈希索引只适用于什么类型的查询？
- 原因：被拒答；来源不符：期望 '02.数据结构与数据库索引.md'，实际 []
- 耗时：1.41 秒
- 回答：根据知识库中的资料，我无法回答这个问题。
- 来源：[]

### db_inverted_index（answer）

- 问题：倒排索引的基本原理是什么？
- 原因：被拒答；来源不符：期望 '02.数据结构与数据库索引.md'，实际 []
- 耗时：2.09 秒
- 回答：根据知识库中的资料，我无法回答这个问题。
- 来源：[]

### no_nosql_types（answer）

- 问题：NoSQL 数据库主要有哪几类？
- 原因：关键词组命中 3/5，要求 5
- 耗时：2.76 秒
- 回答：NoSQL 数据库主要包括以下几类：  1. 文档数据库（如 MongoDB） 2. 列族存储数据库（如 HBase） 3. 图数据库（如 Neo4j）
- 来源：['01.Nosql技术选型.md']

### followup_rag_advantages（followup）

- 问题：它有什么优点？
- 原因：被拒答；来源不符：期望 'AI基础知识.md'，实际 []
- 耗时：1.69 秒
- 回答：根据知识库中的资料，我无法回答这个问题。
- 来源：[]

### followup_topic_switch（followup）

- 问题：什么是 RAG？
- 原因：被拒答；来源不符：期望 'AI基础知识.md'，实际 []
- 耗时：1.57 秒
- 回答：根据知识库中的资料，我无法回答这个问题。
- 来源：[]

## 全部案例

| id | 类别 | 结果 | 耗时(s) | 来源 |
|---|---|---|---:|---|
| ai_what_is_ai | answer | ✅ | 3.3 | 02.数据结构与数据库索引.md, AI基础知识.md |
| ai_ml_types | answer | ✅ | 4.39 | 02.数据结构与数据库索引.md, AI基础知识.md |
| ai_dl_architectures | answer | ✅ | 2.54 | 02.数据结构与数据库索引.md, AI基础知识.md |
| ai_rag_workflow | answer | ✅ | 2.5 | 01.Nosql技术选型.md, 02.数据结构与数据库索引.md, AI基础知识.md |
| ai_rag_advantages | answer | ✅ | 2.19 | 01.Nosql技术选型.md, 02.数据结构与数据库索引.md, AI基础知识.md |
| ai_vector_db_examples | answer | ❌ | 1.62 |  |
| ai_ollama_features | answer | ✅ | 4.56 | 02.数据结构与数据库索引.md, AI基础知识.md |
| db_clustered_vs_secondary | answer | ✅ | 11.94 | 02.数据结构与数据库索引.md |
| db_auto_increment_pk | answer | ✅ | 5.3 | 02.数据结构与数据库索引.md |
| db_business_field_pk | answer | ✅ | 5.09 | 02.数据结构与数据库索引.md |
| db_hash_index_queries | answer | ❌ | 1.41 |  |
| db_bplus_search | answer | ✅ | 2.55 | 02.数据结构与数据库索引.md |
| db_lsm_write | answer | ✅ | 7.05 | 02.数据结构与数据库索引.md |
| db_inverted_index | answer | ❌ | 2.09 |  |
| no_nosql_types | answer | ❌ | 2.76 | 01.Nosql技术选型.md |
| no_redis_types | answer | ✅ | 1.84 | 01.Nosql技术选型.md, AI基础知识.md |
| no_neo4j_entities | answer | ✅ | 1.35 | 01.Nosql技术选型.md |
| db_innodb_vs_myisam | answer | ✅ | 9.0 | 02.数据结构与数据库索引.md |
| refuse_weather | refuse | ✅ | 1.1 |  |
| refuse_recipe | refuse | ✅ | 1.04 |  |
| refuse_poem | refuse | ✅ | 1.43 |  |
| refuse_python | refuse | ✅ | 1.03 |  |
| refuse_worldcup | refuse | ✅ | 1.04 |  |
| refuse_quantum | refuse | ✅ | 2.21 |  |
| smalltalk_hello | smalltalk | ✅ | 0.0 |  |
| smalltalk_thanks | smalltalk | ✅ | 0.0 |  |
| smalltalk_help | smalltalk | ✅ | 0.0 |  |
| followup_index_advantages | followup | ✅ | 4.42 | 02.数据结构与数据库索引.md |
| followup_rag_advantages | followup | ❌ | 1.69 |  |
| followup_topic_switch | followup | ❌ | 1.57 |  |
