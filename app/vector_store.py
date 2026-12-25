"""向量数据库：基于 Chroma 的文档存储与检索，使用 Ollama Embedding。"""

from __future__ import annotations

import hashlib
from typing import Any

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
import ollama

from . import config


class OllamaEmbeddingFunction(EmbeddingFunction):
    """使用 Ollama 的 embedding 模型生成向量。"""

    def __init__(self, model_name: str | None = None, host: str | None = None):
        self.client = ollama.Client(host=host or config.ollama_host())
        self.host = host or config.ollama_host()
        self.model_name = model_name or config.embed_model()

    def __call__(self, input: Documents) -> Embeddings:
        embeddings = []
        for text in input:
            try:
                response = self.client.embeddings(model=self.model_name, prompt=text)
            except Exception as exc:
                raise RuntimeError(f"Ollama 向量化失败（模型 {self.model_name}）：{exc}") from exc
            embeddings.append(response["embedding"])
        return embeddings

    @staticmethod
    def name() -> str:
        # Chroma 1.x 要求 EmbeddingFunction 提供可序列化的名称和配置。
        return "ollama_embedding"

    @staticmethod
    def build_from_config(values: dict[str, Any]) -> "OllamaEmbeddingFunction":
        return OllamaEmbeddingFunction(
            model_name=values.get("model_name"), host=values.get("host")
        )

    def get_config(self) -> dict[str, Any]:
        return {"model_name": self.model_name, "host": self.host}


class VectorStore:
    def __init__(
        self,
        persist_dir: str | None = None,
        embedding_function: EmbeddingFunction | None = None,
    ):
        self.persist_dir = str(persist_dir or config.chroma_dir())
        self.embed_fn = embedding_function or OllamaEmbeddingFunction()
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(
            name="knowledge_base",
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _chunk_id(source: str, chunk_index: int, content: str) -> str:
        """由来源 + 块序号 + 内容生成稳定 ID，用于幂等更新。"""
        payload = f"{source}\0{chunk_index}\0{content}".encode("utf-8")
        return "doc_" + hashlib.sha256(payload).hexdigest()[:32]

    def add_documents(self, chunks: list[dict]) -> dict:
        """新增或更新文档块。

        - 同一来源、同一内容的块 ID 不变，重复上传使用 upsert，不会重复入库；
        - 同一来源内容变化时，先 upsert 新块，再删除该来源下已不存在的旧块；
        - 向量在写库前统一计算，Ollama 不可用时旧数据保持原样。
        """
        if not chunks:
            return {"added": 0, "removed": 0}

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict] = []
        for i, chunk in enumerate(chunks):
            source = str(chunk.get("source") or "未知")
            chunk_index = int(chunk.get("chunk_index", i))
            content = chunk["content"]
            ids.append(self._chunk_id(source, chunk_index, content))
            documents.append(content)
            metadatas.append({"source": source, "chunk_index": chunk_index})

        embeddings = self.embed_fn(documents)
        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

        new_ids = set(ids)
        stale: list[str] = []
        for source in sorted({m["source"] for m in metadatas}):
            existing = self.collection.get(where={"source": source}, include=[])["ids"]
            stale.extend(chunk_id for chunk_id in existing if chunk_id not in new_ids)
        if stale:
            self.collection.delete(ids=stale)
        return {"added": len(ids), "removed": len(stale)}

    def delete_by_source(self, source: str) -> int:
        """删除某个来源的全部向量块，返回删除的块数。"""
        existing = self.collection.get(where={"source": source}, include=[])["ids"]
        if existing:
            self.collection.delete(ids=existing)
        return len(existing)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """检索与查询最相关的文档块"""
        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, self.collection.count()),
        )

        docs = []
        for i in range(len(results["documents"][0])):
            docs.append(
                {
                    "content": results["documents"][0][i],
                    "source": results["metadatas"][0][i].get("source", "未知"),
                    "distance": results["distances"][0][i],
                }
            )
        return docs

    def count(self) -> int:
        return self.collection.count()

    def clear(self):
        self.client.delete_collection("knowledge_base")
        self.collection = self.client.get_or_create_collection(
            name="knowledge_base",
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def get_all_sources(self) -> list[str]:
        """获取所有文档来源"""
        if self.collection.count() == 0:
            return []
        all_data = self.collection.get(include=["metadatas"])
        sources = set()
        for meta in all_data["metadatas"]:
            sources.add(meta.get("source", "未知"))
        return sorted(sources)
