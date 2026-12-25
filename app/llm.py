"""Ollama 大模型封装：LLM 生成 + Embedding 向量化 + 模型健康检查"""

from __future__ import annotations

import ollama

from . import config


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
