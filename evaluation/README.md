# RAG 基线评测

评测集针对当前本地知识库快照（4 份资料，36 个文本块）编写，共 30 题：

- 18 条可回答问题
- 6 条应当拒答的问题
- 3 条寒暄/能力询问
- 3 条带历史的多轮追问（含一次换话题）

`run_eval.py` 会把 `data/` 复制到临时目录，把 `RAG_DATA_DIR`、`RAG_CHROMA_DIR`、`RAG_UPLOAD_DIR`、`RAG_CHAT_DB` 指向该副本后再构造 `RAGEngine`，所以不会改动真实知识库或会话历史。评测使用真实 Ollama（默认 qwen2.5:3b + nomic-embed-text），不是假模型。

## 运行

先在 WSL 中启动 Ollama，然后在项目根目录执行：

```bash
./venv/bin/python evaluation/run_eval.py \
  --output evaluation/reports/baseline-qwen2.5-3b.json \
  --markdown evaluation/reports/baseline-qwen2.5-3b.md
```

常用参数：

```text
--dataset PATH       评测集 JSON，默认 evaluation/eval_set.json
--data-dir PATH      要复制的知识库 data 目录，默认 <项目>/data
--output PATH        JSON 详细结果
--markdown PATH      Markdown 摘要
--case-id ID         只跑指定 id，可重复
--limit N            只跑前 N 条
--top-k N            覆盖默认检索段数
```

## 判定方式

不使用额外的 LLM 裁判，避免小模型裁判不稳定。全部是确定性检查：

- **answer / followup**：答案不能是拒答句，`keyword_groups` 中至少有 `min_group_hits` 组命中，并且返回的 `sources` 包含 `expected_source`。
- **refuse**：答案必须等于标准拒答句（`REFUSAL_ANSWER`），并且没有来源。
- **smalltalk**：答案必须等于 `smalltalk_reply(question)` 给出的固定回复，并且没有来源。

`keyword_groups` 里每个内层数组是同一概念的同义词，命中任意一个算该组命中；这不是语义评判，而是便于自动回归的启发式断言。新增事实、换 embedding 或改分块后，重新跑同一套题即可看指标变化。

## 指标

- **可回答问题答对率** = `answer_ok` 为真 / 18
- **来源正确率** = 可回答问题中 `source_ok` 为真 / 18
- **拒答率** = 6 条应拒答题全部按标准拒答 / 6
- **寒暄正确率** = 3 条固定回复正确 / 3
- **总体通过率** = 30 条全部通过 / 30
- 记录每条耗时，报告平均/中位数

模型回答有随机性：同一配置重复运行，个别题目的拒答/回答结果可能变化。因此单次结果只作为基线，后续比较建议多跑几次取均值，或把同一报告与原始逐题结果一起保留。

## 数据与隐私

评测集只包含问题和期望关键词，不包含原始文档全文或聊天历史。报告里只保留答案文本、来源文件名和相关度，不保留原始文档片段；若换了知识库文档，评测集需要同步更新。该目录会随项目代码一同提交。
