"""RAG 核心引擎：编排文档解析→分块→向量化→检索→生成"""

from __future__ import annotations

import re
import threading
from pathlib import Path

from . import config
from .document_loader import load_document
from .llm import OllamaLLM
from .smalltalk import smalltalk_reply
from .text_splitter import TextSplitter
from .vector_store import OllamaEmbeddingFunction, VectorStore

SYSTEM_PROMPT = """你是一个专业的知识库问答助手。请根据提供的参考资料回答用户问题。
规则：
1. 只能使用本次参考资料中明确写出的内容回答，不要用常识补全，不要编造信息。
2. 如果参考资料与问题无关、没有相关信息或不足以回答问题，必须只回复这句话，不要补充解释："根据知识库中的资料，我无法回答这个问题。"
3. 只有真正支持回答的参考资料才引用，并在回答时标注来源文件名。
4. 保持回答简洁、准确、有条理。
5. 对话历史只用于理解指代和上下文，不能当作知识库依据。"""

RAG_TEMPLATE = """参考资料：
{context}

用户问题：{question}

请严格依据以上参考资料回答；如果这些资料与问题无关或不足以回答问题，只回复"根据知识库中的资料，我无法回答这个问题。"："""

REFUSAL_ANSWER = "根据知识库中的资料，我无法回答这个问题。"

_REFUSAL_MARKERS = (
    "无法回答这个问题",
    "无法回答该问题",
    "不能回答这个问题",
    "无法回答您的",
    "无法从参考资料",
    "无法根据参考资料",
    "无法根据提供的资料",
    "参考资料中没有",
    "参考资料未提及",
    "参考资料没有提到",
    "参考资料中未提及",
    "知识库中没有",
    "知识库未提供",
    "知识库中没有找到",
    "知识库中没有相关",
    "资料中没有",
    "资料未提及",
    "资料不足",
    "信息不足",
    "不足以回答",
    "没有找到相关",
    "未找到相关",
    "没有相关信息",
    "无法提供相关信息",
)


def is_refusal_answer(answer: str) -> bool:
    """判断模型是否在表示“参考资料不足以回答”。"""
    compact = re.sub(r"\s+", "", answer or "")
    if not compact:
        return False
    canonical = re.sub(r"\s+", "", REFUSAL_ANSWER)
    if canonical in compact:
        return True
    return len(compact) <= 120 and any(marker in compact for marker in _REFUSAL_MARKERS)


class RAGEngine:
    def __init__(
        self,
        model: str | None = None,
        embed_model: str | None = None,
        vector_store: VectorStore | None = None,
        llm: OllamaLLM | None = None,
    ):
        # 本地服务可能同时处理多个请求（Flask 默认多线程），
        # 用锁把“读/写向量库 + 生成”串行化，避免 clear/upload/ask 互相踩数据。
        self._lock = threading.RLock()
        self.splitter = TextSplitter(
            chunk_size=config.chunk_size(), chunk_overlap=config.chunk_overlap()
        )
        if vector_store is not None:
            self.vector_store = vector_store
        else:
            embed_fn = (
                OllamaEmbeddingFunction(model_name=embed_model)
                if embed_model is not None
                else None
            )
            self.vector_store = VectorStore(embedding_function=embed_fn)
        self.llm = llm if llm is not None else OllamaLLM(model=model, embed_model=embed_model)

    def upload_document(self, file_path: str, source: str | None = None) -> dict:
        """上传文档：解析→分块→存入向量库。

        同一来源重复上传是幂等的；内容变化时替换该来源的旧块。
        `source` 是展示和去重用的来源名（默认取文件名），文件在磁盘上的存放名可以不同。
        """
        path = Path(file_path)
        display_name = source or path.name
        if not path.exists():
            return {"success": False, "filename": display_name, "error": f"文件不存在: {file_path}"}
        if not path.is_file():
            return {"success": False, "filename": display_name, "error": f"不是文件: {file_path}"}

        try:
            text = load_document(str(path))
            if not text.strip():
                return {"success": False, "filename": display_name, "error": "文件内容为空"}

            chunks = self.splitter.split_with_metadata(text, source=display_name)
            with self._lock:
                stats = self.vector_store.add_documents(chunks)
                total = self.vector_store.count()

            return {
                "success": True,
                "filename": display_name,
                "total_chunks": stats["added"],
                "replaced_chunks": stats["removed"],
                "total_in_db": total,
            }
        except Exception as e:
            return {"success": False, "filename": display_name, "error": str(e)}

    def delete_document(self, source: str) -> int:
        """按来源名删除文档的全部块。"""
        with self._lock:
            return self.vector_store.delete_by_source(source)

    def ask(
        self,
        question: str,
        top_k: int = 3,
        history: list[dict] | None = None,
    ) -> dict:
        """提问：结合最近对话历史 → 检索 → 拼接 → 生成。

        history 是之前的消息列表（含 role/content），不包含当前问题。
        参数不合法时抛 ValueError，模型错误抛 RuntimeError。
        """
        question = (question or "").strip()
        if not question:
            return {"answer": "请输入问题", "sources": []}

        try:
            top_k = int(top_k)
        except (TypeError, ValueError) as exc:
            raise ValueError("top_k 必须是整数") from exc
        if not 1 <= top_k <= config.MAX_TOP_K:
            raise ValueError(f"top_k 必须在 1 到 {config.MAX_TOP_K} 之间")

        # 只把最近若干轮带入上下文，并限制单条长度，避免把本地小模型上下文撑爆。
        max_messages = max(0, config.max_history_messages())
        max_chars = max(1, config.max_history_chars())
        recent_history: list[dict] = []
        for item in history or []:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role not in ("user", "assistant") or not isinstance(content, str):
                continue
            content = content.strip()
            if not content:
                continue
            recent_history.append({"role": role, "content": content[:max_chars]})
        if max_messages:
            recent_history = recent_history[-max_messages:]
        else:
            recent_history = []

        # 寒暄、致谢、告别、能力询问直接给出固定回复，不检索知识库。
        reply = smalltalk_reply(question)
        if reply is not None:
            return {
                "answer": reply,
                "sources": [],
                "history_used": len(recent_history),
            }

        with self._lock:
            if self.vector_store.count() == 0:
                return {
                    "answer": "知识库为空，请先上传文档。",
                    "sources": [],
                }

            # 指代型追问（“它有什么优点”）单独检索几乎找不到东西：
            # 把上一条用户问题也拼进检索查询，提高召回率。
            previous_question = next(
                (m["content"] for m in reversed(recent_history) if m["role"] == "user"),
                None,
            )
            search_query = (
                f"{previous_question}\n{question}" if previous_question else question
            )
            results = self.vector_store.search(search_query, top_k=top_k)

            context_parts = []
            sources = []
            for i, r in enumerate(results):
                context_parts.append(f"[{i+1}] 来源: {r['source']}\n{r['content']}")
                sources.append(
                    {
                        "source": r["source"],
                        "snippet": r["content"][:200] + "...",
                        "relevance": round(1 - r["distance"], 4),
                    }
                )

            context = "\n\n".join(context_parts)
            prompt = RAG_TEMPLATE.format(context=context, question=question)

            chat_method = getattr(self.llm, "chat", None)
            if callable(chat_method):
                messages = [{"role": "system", "content": SYSTEM_PROMPT}]
                messages.extend(recent_history)
                messages.append({"role": "user", "content": prompt})
                answer = chat_method(messages)
            else:
                # 兼容只实现 generate 的旧 LLM 封装 / 测试替身。
                if recent_history:
                    history_lines = [
                        ("用户" if m["role"] == "user" else "助手") + "：" + m["content"]
                        for m in recent_history
                    ]
                    prompt = (
                        "以下为之前的对话历史（仅用于理解当前问题的上下文）：\n"
                        + "\n".join(history_lines)
                        + "\n\n"
                        + prompt
                    )
                answer = self.llm.generate(prompt, system=SYSTEM_PROMPT)

            if is_refusal_answer(answer):
                answer = REFUSAL_ANSWER
                sources = []

        return {"answer": answer, "sources": sources, "history_used": len(recent_history)}

    def get_status(self) -> dict:
        """获取知识库状态以及 Ollama / 模型是否真的可用。"""
        with self._lock:
            count = self.vector_store.count()
            sources = self.vector_store.get_all_sources()

        check_health = getattr(self.llm, "check_health", None)
        health = (
            check_health()
            if callable(check_health)
            else {"ok": True, "error": None, "missing_models": [], "available_models": []}
        )
        return {
            "total_documents": count,
            "total_chunks": count,
            "sources": sources,
            "llm_model": getattr(self.llm, "model", None),
            "embed_model": getattr(self.llm, "embed_model", None),
            "ready": bool(health.get("ok")),
            "health": health,
        }

    def clear(self):
        """清空知识库"""
        with self._lock:
            self.vector_store.clear()
