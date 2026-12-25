"""Ollama 大模型封装：LLM 生成 + Embedding 向量化 + 模型健康检查"""

from __future__ import annotations

import ollama

from . import config

QUERY_REWRITE_SYSTEM_PROMPT = """你是检索查询改写器。根据对话历史，把“当前问题”改写成不依赖上下文、可以直接用于向量检索的完整问句。
必须遵守：
1. 用对话历史里的名词替换当前问题中的“它、它们、这个、那个”等指代词；只补全指代需要的词，不要添加历史里没有的信息。
2. 如果当前问题已经换了话题，和对话历史无关，就原样输出当前问题。
3. 只输出一行改写后的问句；不要解释，不要说“无需改写”，不要加引号或标签。

示例一：
对话历史：
用户：什么是数据库索引？
助手：数据库索引是一种为了加速数据查询而建立的数据结构。
当前问题：它有什么优点？
输出：数据库索引有什么优点？

示例二：
对话历史：
用户：什么是数据库索引？
助手：数据库索引是一种为了加速数据查询而建立的数据结构。
当前问题：什么是RAG？
输出：什么是RAG？

示例三：
对话历史：
用户：什么是RAG？
助手：RAG是检索增强生成。
当前问题：它的缺点呢？
输出：RAG的缺点有哪些？"""

def _normalize_model_name(name: str) -> str:
    """Ollama 列表里省略 tag 等价于 :latest。"""
    name = (name or "").strip()
    return name if ":" in name else f"{name}:latest"


class OllamaLLM:
    def __init__(
        self,
        model: str | None = None,
        embed_model: str | None = None,
        host: str | None = None,
    ):
        self.model = model or config.llm_model()
        self.embed_model = embed_model or config.embed_model()
        self.host = host or config.ollama_host()
        self.client = ollama.Client(host=self.host)

    def chat(self, messages: list[dict]) -> str:
        """发送一组对话消息（system/user/assistant）。"""
        try:
            response = self.client.chat(model=self.model, messages=messages)
        except Exception as exc:
            raise RuntimeError(f"调用 Ollama 生成失败（模型 {self.model}）：{exc}") from exc
        return response["message"]["content"]

    def stream_chat(self, messages: list[dict]):
        """流式生成回答，逐段 yield 文本。"""
        try:
            stream = self.client.chat(model=self.model, messages=messages, stream=True)
            try:
                for part in stream:
                    content = (part.get("message") or {}).get("content") or ""
                    if content:
                        yield content
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
        except Exception as exc:
            raise RuntimeError(f"调用 Ollama 流式生成失败（模型 {self.model}）：{exc}") from exc

    def rewrite_query(self, question: str, history: list[dict]) -> str:
        """结合对话历史把追问改写成独立检索查询。"""
        history_lines = []
        for message in history:
            role = message.get("role")
            content = (message.get("content") or "").strip()
            if not content or role not in ("user", "assistant"):
                continue
            label = "用户" if role == "user" else "助手"
            history_lines.append(f"{label}：{content}")
        prompt = (
            "对话历史：\n"
            + "\n".join(history_lines)
            + f"\n\n当前问题：{question}\n\n请输出独立检索查询："
        )
        return self.chat(
            [
                {"role": "system", "content": QUERY_REWRITE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
        )

    def generate(self, prompt: str, system: str = "") -> str:
        """生成回答。把底层异常统一包装成可读的提示，由 API 层转成 JSON 错误。"""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages)

    def embed(self, text: str) -> list[float]:
        """获取文本的向量表示"""
        try:
            response = self.client.embeddings(model=self.embed_model, prompt=text)
        except Exception as exc:
            raise RuntimeError(f"Ollama 向量化失败（模型 {self.embed_model}）：{exc}") from exc
        return response["embedding"]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """批量获取向量"""
        return [self.embed(t) for t in texts]

    def check_health(self) -> dict:
        """检查 Ollama 是否可达，以及配置的 LLM/Embedding 模型是否都已安装。"""
        try:
            listed = self.client.list()
            models = listed.get("models", []) if hasattr(listed, "get") else []
            available = sorted(
                {str(m.get("name") or m.get("model") or "") for m in models if (m.get("name") or m.get("model"))}
            )
        except Exception as exc:
            return {
                "ok": False,
                "error": f"无法连接 Ollama（{self.host}）：{exc}",
                "missing_models": [],
                "available_models": [],
            }

        normalized_available = {_normalize_model_name(name) for name in available}
        missing = [
            name
            for name in (self.model, self.embed_model)
            if _normalize_model_name(name) not in normalized_available
        ]
        return {
            "ok": not missing,
            "error": (f"Ollama 缺少模型：{', '.join(missing)}" if missing else None),
            "missing_models": missing,
            "available_models": available,
        }
