# 本地知识库问答系统（RAG）

一个基于 Ollama + ChromaDB 的本地 RAG 项目：上传 PDF / TXT / Markdown 文档，切分并向量化后存入 Chroma，提问时检索相关片段交给本地大模型回答，并返回参考来源。支持多轮对话记忆，Flask 界面的会话历史会持久化保存。

## 技术栈

- LLM / Embedding：Ollama（默认 `qwen2.5:3b` + `nomic-embed-text`）
- 向量库：ChromaDB（`data/chroma_db`，集合 `knowledge_base`）
- 会话记忆：SQLite（`data/chat_history.sqlite3`）
- 文档解析：PyMuPDF、Markdown
- Web：Flask（主界面，`app/flask_app.py`）、Gradio（`app/web.py`）
- 命令行：`app/cli.py`

## 安装

需要 Python 3.12、Ollama，以及拉取下来的两个模型。在新的 WSL 环境里：

```bash
git clone <仓库地址> ~/rag-system
cd ~/rag-system
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 启动

在 WSL 中：

```bash
cd ~/rag-system
./run.sh              # Flask Web，http://localhost:7860
./run.sh gradio       # Gradio Web（等价 ./run.sh web）
./run.sh cli          # 命令行
```

或者手动：

```bash
source venv/bin/activate
python -m app.flask_app
```

启动前确认 Ollama 在运行，且配置的两个模型已安装：

```bash
ollama serve &
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

启动不需要联网下载分词器：如果 `.cache/tiktoken/` 中存在 `cl100k_base` 缓存，分块器会直接使用它；本机 WSL 环境已经准备好该缓存。仓库默认不提交 `.cache/`，缺少缓存时会自动降级为按字符近似分块，不会卡在 tiktoken 的下载请求上。

模型名、地址和数据目录都可以用环境变量覆盖：

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `RAG_LLM_MODEL` | `qwen2.5:3b` | 生成回答的 Ollama 模型 |
| `RAG_EMBED_MODEL` | `nomic-embed-text` | 向量化模型 |
| `RAG_OLLAMA_HOST` | `http://localhost:11434` | Ollama 地址（未设置时兼容 `OLLAMA_HOST`） |
| `RAG_DATA_DIR` | `<项目>/data` | 数据根目录 |
| `RAG_CHROMA_DIR` | `<data>/chroma_db` | Chroma 持久化目录 |
| `RAG_UPLOAD_DIR` | `<data>/uploads` | 上传文件目录 |
| `RAG_WEB_HOST` | `127.0.0.1` | 监听地址；默认为仅本机可访问 |
| `RAG_WEB_PORT` | `7860` | 监听端口 |
| `RAG_TIKTOKEN_CACHE_DIR` | `<项目>/.cache/tiktoken` | tiktoken 离线缓存目录 |
| `RAG_CHAT_DB` | `<data>/chat_history.sqlite3` | 会话历史 SQLite 文件 |
| `RAG_MAX_HISTORY_MESSAGES` | `6` | 送给模型的最近消息条数（user/assistant 各算一条） |
| `RAG_MAX_HISTORY_CHARS` | `2000` | 每条历史消息最多带入的字符数 |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `500` / `50` | 分块 token 数 / 重叠 token 数 |

> 服务默认只监听 `127.0.0.1`，没有登录认证。只有确实需要局域网访问时才设置 `RAG_WEB_HOST=0.0.0.0`，并自行在可信网络中使用。

## 行为说明

- **幂等上传**：同一来源（`source`，默认是原始文件名）重复上传不会重复入库；内容变化时先写入新块，再删除旧块。Flask 上传会在磁盘上用随机文件名保存，原始文件名（包括中文）保留为 `source`，不会因为 `secure_filename` 丢扩展名。
- **模型健康**：`/api/status` 会实际查询 Ollama 是否可达以及两个模型是否安装，返回 `ready`、`health`；页面顶部状态会如实显示“模型不可用”。
- **错误返回**：API 出错时返回 JSON（`{"error": "..."}`）而不是 HTML；前端会显示具体原因。
- **安全相关**：来自文档的内容只用 `textContent` 渲染；上传文件只允许 PDF/TXT/MD，磁盘文件名使用随机 ASCII 名。
- **离线启动**：分词器只从本地缓存加载，不会在启动时请求外网；缺少缓存时使用字符近似分块作为降级。
- **多轮对话记忆**：Flask 界面每轮问答存入 SQLite；刷新页面会自动恢复上次会话，左侧“历史会话”可以切换、搜索、删除。追问时先用模型把“它有什么优点？”这类问题改写成独立检索查询（换话题则保持原问题），并把最近对话传给回答模型。寒暄、拒答轮次不进入模型历史。默认只带最近 6 条消息（可用 `RAG_MAX_HISTORY_MESSAGES` 调整）。
- **寒暄与拒答**：“你好 / 谢谢 / 再见 / 你能做什么”等整句寒暄、致谢、告别和能力询问使用本地固定回复，不检索知识库。其余问题若模型判断参考资料不足或与问题无关，会统一回复“根据知识库中的资料，我无法回答这个问题。”，并把 `sources` 清空，不展示无关来源。
- **流式输出**：Flask 页面通过 SSE 流式显示回答，生成期间可以点击停止按钮；被停止的一轮不会写入会话历史，回答完成后显示耗时。
- **界面差异**：Flask 的会话持久化保存在 SQLite；Gradio 和 CLI 的对话记忆只保存在当前页面状态 / 当前进程内，刷新或退出后清空。
- 旧数据兼容：已有的 `knowledge_base` 集合可以直接继续使用；再次上传同名文档时会按来源清理旧块。

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/status` | 文档块数、来源、模型配置及健康状态 |
| POST | `/api/upload` | `multipart/form-data`，字段 `files`（可多个） |
| POST | `/api/ask` | JSON：`{"question": "...", "top_k": 3, "conversation_id": "...（可选）"}`；不传 `conversation_id` 会新建会话，返回结果带 `conversation_id` |
| POST | `/api/ask/stream` | 与 `/api/ask` 相同的 JSON；返回 `text/event-stream`，依次发送 `token` 事件和带完整结果的 `done` 事件 |
| GET | `/api/conversations` | 历史会话列表（标题、更新时间、消息数） |
| GET | `/api/conversations/<id>` | 某个会话的完整消息（包含每条助手消息的 `sources`） |
| DELETE | `/api/conversations/<id>` | 删除会话及其全部消息 |
| POST | `/api/clear` | 清空知识库 |
| POST | `/api/documents/delete` | JSON：`{"source": "文件名"}`，按来源删除文档全部块 |

## 测试

```bash
./venv/bin/python -m unittest discover -s tests -v
```

测试使用假的 Embedding / LLM 和临时目录，不会调用 Ollama，也不会改动 `data/` 里的真实知识库。

仓库默认不提交 `data/`（知识库、上传文件和聊天记录）、`venv/`、`.cache/`、日志及 `rag-ui.design/` 设计稿；这些会在首次运行或本地开发时自动生成。

## 本地知识库评测

[evaluation/](evaluation/) 里有一套针对当前知识库快照的 30 题基线评测，覆盖 18 条可回答问题、6 条应拒答问题、3 条寒暄和 3 条多轮追问。先启动 Ollama，再运行：

```bash
./venv/bin/python evaluation/run_eval.py \
  --output evaluation/reports/baseline-qwen2.5-3b.json \
  --markdown evaluation/reports/baseline-qwen2.5-3b.md
```

评测会把 `data/` 复制到临时目录，不会修改真实知识库或会话。详细说明和判定规则见 [evaluation/README.md](evaluation/README.md)。

当前首次基线（2026-12-25，单次运行，`qwen2.5:3b` + `nomic-embed-text`）：24/30 通过，可回答问题答对率 71.4%，来源正确率 76.2%，应拒答题 100% 按标准拒答，寒暄 100% 正确。逐题结果和失败原因见 [baseline-qwen2.5-3b.md](evaluation/reports/baseline-qwen2.5-3b.md)。模型有随机性，重复运行个别题目的结果可能波动。

## 已知限制

- 扫描版 PDF 没有文字层，当前不支持 OCR；文本文件支持 UTF-8 与 GB18030。
- 对话记忆默认只带最近 6 条消息，不会自动做长期摘要；不同会话之间互不共享上下文。
- 没有专用 reranker、混合检索或相关度硬阈值；拒答主要依赖回答模型按提示词判断（实测让 3B 模型单独当相关性裁判会误拒正常问题，因此没有启用硬过滤）。
- 单进程内用锁串行化上传、提问、清空等操作；多进程部署需要外部持久化与分布式锁。
- 入库成功但之后删除文档时，只删除向量块，不会删除 `uploads` 中的原始文件。
