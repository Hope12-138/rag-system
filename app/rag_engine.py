"""RAG 核心引擎：编排文档解析→分块→向量化→检索→生成"""

from __future__ import annotations

import re
import threading
from pathlib import Path

from . import config
from .document_loader import load_document
from .llm import OllamaLLM
from .smalltalk import is_smalltalk_reply, smalltalk_reply
from .text_splitter import TextSplitter
from .vector_store import OllamaEmbeddingFunction, VectorStore

SYSTEM_PROMPT = """你是一个专业的知识库问答助手。请根据提供的参考资料回答用户问题。
规则：
1. 只能使用本次参考资料中明确写出的内容回答，不要用常识补全，不要编造信息。
2. 如果参考资料与问题无关、没有相关信息或不足以回答问题，必须只回复这句话，不要补充解释："根据知识库中的资料，我无法回答这个问题。"
3. 只有真正支持回答的参考资料才引用，并在回答时标注来源文件名。
4. 保持回答简洁、准确、有条理。
5. 对话历史只用于理解指代和上下文，不能当作知识库依据。
6. 不要仅凭问题与参考资料有相同的词就当作相关资料；如果只能靠猜测或常识回答，请按规则 2 回复。"""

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

_FOLLOWUP_HINTS = (
    "它",
    "它们",
    "他们",
    "她们",
    "这个",
    "那个",
    "这些",
    "那些",
    "上述",
    "前面",
    "刚才",
    "该",
    "此",
    "这种",
    "那种",
    "还有",
    "另外",
    "继续",
    "展开",
    "详细",
    "举例",
    "例子",
    "为什么",
    "怎么",
    "如何",
    "优点",
    "缺点",
    "区别",
    "呢",
)

_UNRESOLVED_REFERENCE_RE = re.compile(
    r"(?:它们|(?<!其)它|他们|她们|这个|那个|这些|那些|上述|前面提到|刚才|这种|那种)"
)

_BAD_REWRITE_MARKERS = (
    "无需改写",
    "不需要改写",
    "无法改写",
    "当前问题不存在",
    "无法回答",
    "不能回答",
    "NONE",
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


def _looks_like_followup(question: str) -> bool:
    text = (question or "").strip().lower()
    if not text or len(text) > 24:
        return False
    return any(hint in text for hint in _FOLLOWUP_HINTS)


def _clean_rewritten_query(raw: str, original: str) -> str:
    text = (raw or "").strip()
    if not text:
        return original
    line = next((part.strip() for part in text.splitlines() if part.strip()), "")
    for prefix in (
        "检索查询：",
        "检索查询:",
        "改写后的查询：",
        "改写后的查询:",
        "改写后的问题：",
        "改写后的问题:",
        "独立问题：",
        "独立问题:",
        "查询：",
        "查询:",
    ):
        if line.startswith(prefix):
            line = line[len(prefix) :].strip()
            break
    line = line.strip(" \"'“”‘’`")
    if not line or len(line) > 200:
        return original
    if any(marker in line for marker in _BAD_REWRITE_MARKERS):
        return original
    return line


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

    def _clean_history(self, history: list[dict] | None) -> list[dict]:
        """只保留真正的知识问答轮次，去掉寒暄、拒答和非法条目。"""
        max_messages = max(0, config.max_history_messages())
        max_chars = max(1, config.max_history_chars())
        raw: list[dict] = []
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
            raw.append({"role": role, "content": content[:max_chars]})

        cleaned: list[dict] = []
        i = 0
        while i < len(raw):
            if raw[i]["role"] == "user":
                user_msg = raw[i]
                assistant_msg = (
                    raw[i + 1]
                    if i + 1 < len(raw) and raw[i + 1]["role"] == "assistant"
                    else None
                )
                skip = smalltalk_reply(user_msg["content"]) is not None
                if assistant_msg is not None:
                    assistant_content = assistant_msg["content"]
                    if is_smalltalk_reply(assistant_content) or is_refusal_answer(assistant_content):
                        skip = True
                if not skip:
                    cleaned.append(user_msg)
                    if assistant_msg is not None:
                        cleaned.append(assistant_msg)
                i += 2 if assistant_msg is not None else 1
            else:
                # 孤立的助手消息不能组成问答轮次，不把它当知识上下文。
                i += 1

        if max_messages <= 0:
            return []
        return cleaned[-max_messages:]

    def _build_search_query(self, question: str, recent_history: list[dict]) -> str:
        """把跟进问题改写成独立查询；换话题时保留原问题。"""
        previous_question = next(
            (m["content"] for m in reversed(recent_history) if m["role"] == "user"),
            None,
        )
        if not previous_question:
            return question

        rewrite = getattr(self.llm, "rewrite_query", None)
        if callable(rewrite):
            try:
                raw = rewrite(question, recent_history)
                cleaned = _clean_rewritten_query(raw, question)
                if cleaned and not _UNRESOLVED_REFERENCE_RE.search(cleaned):
                    return cleaned
            except Exception:
                # 改写只是检索优化，失败时退回下面的本地规则。
                pass

        if _looks_like_followup(question):
            return f"{previous_question}\n{question}"
        return question

    @staticmethod
    def _build_prompt_and_sources(question: str, results: list[dict]):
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
        return prompt, sources

    @staticmethod
    def _build_answer_messages(prompt: str, recent_history: list[dict]) -> list[dict]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(dict(item) for item in recent_history)
        messages.append({"role": "user", "content": prompt})
        return messages

    @staticmethod
    def _legacy_prompt_with_history(prompt: str, recent_history: list[dict]) -> str:
        if not recent_history:
            return prompt
        history_lines = [
            ("用户" if m["role"] == "user" else "助手") + "：" + m["content"]
            for m in recent_history
        ]
        return (
            "以下为之前的对话历史（仅用于理解当前问题的上下文）：\n"
            + "\n".join(history_lines)
            + "\n\n"
            + prompt
        )

    def ask_stream(self, question: str, top_k: int = 3, history: list[dict] | None = None):
        """流式问答：逐段 yield token，最后 yield 一个 done 事件。"""
        question = (question or "").strip()
        if not question:
            yield {"type": "done", "answer": "请输入问题", "sources": [], "history_used": 0}
            return

        try:
            top_k = int(top_k)
        except (TypeError, ValueError) as exc:
            raise ValueError("top_k 必须是整数") from exc
        if not 1 <= top_k <= config.MAX_TOP_K:
            raise ValueError(f"top_k 必须在 1 到 {config.MAX_TOP_K} 之间")

        recent_history = self._clean_history(history)

        # 寒暄、致谢、告别、能力询问直接给出固定回复，不检索知识库。
        reply = smalltalk_reply(question)
        if reply is not None:
            yield {
                "type": "done",
                "answer": reply,
                "sources": [],
                "history_used": len(recent_history),
            }
            return

        with self._lock:
            if self.vector_store.count() == 0:
                yield {
                    "type": "done",
                    "answer": "知识库为空，请先上传文档。",
                    "sources": [],
                    "history_used": len(recent_history),
                }
                return

            search_query = self._build_search_query(question, recent_history)
            results = self.vector_store.search(search_query, top_k=top_k)
            if not results:
                yield {
                    "type": "done",
                    "answer": REFUSAL_ANSWER,
                    "sources": [],
                    "history_used": len(recent_history),
                }
                return

            prompt, sources = self._build_prompt_and_sources(question, results)
            messages = self._build_answer_messages(prompt, recent_history)
            stream_method = getattr(self.llm, "stream_chat", None)
            chat_method = getattr(self.llm, "chat", None)

            if callable(stream_method):
                parts: list[str] = []
                for piece in stream_method(messages):
                    if not piece:
                        continue
                    parts.append(piece)
                    yield {"type": "token", "content": piece}
                answer = "".join(parts)
            elif callable(chat_method):
                answer = chat_method(messages)
            else:
                fallback_prompt = self._legacy_prompt_with_history(prompt, recent_history)
                answer = self.llm.generate(fallback_prompt, system=SYSTEM_PROMPT)

            if is_refusal_answer(answer):
                answer = REFUSAL_ANSWER
                sources = []

            yield {
                "type": "done",
                "answer": answer,
                "sources": sources,
                "history_used": len(recent_history),
            }

    def ask(
        self,
        question: str,
        top_k: int = 3,
        history: list[dict] | None = None,
    ) -> dict:
        """非流式问答：使用与流式相同的检索、筛选与拒答逻辑。"""
        final = None
        for event in self.ask_stream(question, top_k=top_k, history=history):
            if event.get("type") == "done":
                final = event
        if final is None:
            raise RuntimeError("没有生成回答")
        return {key: value for key, value in final.items() if key != "type"}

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
