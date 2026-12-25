"""RAG 核心单元测试。

使用假 Embedding 和假 LLM，不依赖 Ollama，也不会读写真实知识库。
运行：./venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from app import config
from app.document_loader import load_document, supported_extensions
from app.rag_engine import REFUSAL_ANSWER, RAGEngine
from app.smalltalk import GREETING_REPLY
from app.text_splitter import TextSplitter
from app.vector_store import VectorStore


class FakeEmbeddingFunction(EmbeddingFunction):
    """确定性的字符计数向量，仅用于测试，不需要模型。"""

    def __init__(self, dim: int = 16):
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        result = []
        for text in input:
            vec = [0.01] * self.dim
            for ch in text:
                vec[ord(ch) % self.dim] += 1.0
            result.append(vec)
        return result

    @staticmethod
    def name() -> str:
        return "test_fake_embedding"

    @staticmethod
    def build_from_config(values) -> "FakeEmbeddingFunction":
        return FakeEmbeddingFunction()

    def get_config(self):
        return {"dim": self.dim}


class FakeLLM:
    model = "fake-model"
    embed_model = "fake-embed"

    def __init__(self):
        self.last_prompt = None
        self.last_system = None
        self.last_messages = None
        self.reply = "这是测试回答"
        self.rewritten_query = None
        self.rewrite_calls = 0
        self.last_rewrite_history = None

    def generate(self, prompt: str, system: str = "") -> str:
        self.last_prompt = prompt
        self.last_system = system
        return self.reply

    def chat(self, messages: list[dict]) -> str:
        self.last_messages = messages
        self.last_prompt = messages[-1]["content"] if messages else ""
        self.last_system = (
            messages[0]["content"]
            if messages and messages[0]["role"] == "system"
            else ""
        )
        return self.reply

    def stream_chat(self, messages: list[dict]):
        self.last_messages = messages
        self.last_prompt = messages[-1]["content"] if messages else ""
        self.last_system = (
            messages[0]["content"]
            if messages and messages[0]["role"] == "system"
            else ""
        )
        yield self.reply

    def rewrite_query(self, question: str, history: list[dict]) -> str:
        self.rewrite_calls += 1
        self.last_rewrite_history = [dict(item) for item in history]
        return self.rewritten_query if self.rewritten_query is not None else question

    def check_health(self) -> dict:
        return {"ok": True, "error": None, "missing_models": [], "available_models": []}


class LoaderAndSplitterTests(unittest.TestCase):
    def test_supported_extensions(self):
        self.assertEqual(
            supported_extensions(), [".markdown", ".md", ".pdf", ".txt"]
        )

    def test_splitter_validation(self):
        with self.assertRaises(ValueError):
            TextSplitter(chunk_size=0)
        with self.assertRaises(ValueError):
            TextSplitter(chunk_size=10, chunk_overlap=10)

    def test_split_with_overlap(self):
        splitter = TextSplitter(chunk_size=20, chunk_overlap=5)
        chunks = splitter.split_with_metadata("hello world " * 20, source="a.txt")
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c["source"] == "a.txt" for c in chunks))
        self.assertEqual([c["chunk_index"] for c in chunks], list(range(len(chunks))))

    def test_split_works_without_tiktoken_cache_without_network(self):
        # 模拟缓存缺失：不应触发 tiktoken 无超时下载，而是快速降级为字符分块。
        with tempfile.TemporaryDirectory() as empty:
            empty_path = Path(empty)
            old = os.environ.get("TIKTOKEN_CACHE_DIR")
            try:
                os.environ["TIKTOKEN_CACHE_DIR"] = str(empty_path)
                with mock.patch.object(config, "tiktoken_cache_dir", return_value=empty_path):
                    splitter = TextSplitter(chunk_size=10, chunk_overlap=2)
                    self.assertTrue(splitter.uses_fallback)
                    self.assertIsNone(splitter.encoder)
                    chunks = splitter.split("一二三四五六七八九十十一十二十三")
                    self.assertGreater(len(chunks), 1)
                    self.assertTrue(all(isinstance(c, str) and c for c in chunks))
                    self.assertEqual(chunks[1][:2], chunks[0][-2:])
            finally:
                if old is None:
                    os.environ.pop("TIKTOKEN_CACHE_DIR", None)
                else:
                    os.environ["TIKTOKEN_CACHE_DIR"] = old

    def test_markdown_loading(self):
        text = load_document(str(ROOT / "tests" / "fixtures" / "sample.md"))
        self.assertIn("检索增强生成", text)

    def test_txt_encoding_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gbk.txt"
            path.write_bytes("中文 GBK 文本".encode("gb18030"))
            self.assertEqual(load_document(str(path)), "中文 GBK 文本")


class VectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = VectorStore(
            persist_dir=self.tmp.name, embedding_function=FakeEmbeddingFunction()
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_upsert_is_idempotent_and_replaces_changed_document(self):
        chunks = [
            {"content": "RAG 是检索增强生成。", "source": "doc.md", "chunk_index": 0},
            {"content": "Chroma 是向量数据库。", "source": "doc.md", "chunk_index": 1},
        ]
        first = self.store.add_documents(chunks)
        self.assertEqual(first, {"added": 2, "removed": 0})
        self.assertEqual(self.store.count(), 2)

        second = self.store.add_documents(chunks)
        self.assertEqual(second, {"added": 2, "removed": 0})
        self.assertEqual(self.store.count(), 2)

        changed = [
            {"content": "更新后的 RAG 文档内容", "source": "doc.md", "chunk_index": 0}
        ]
        updated = self.store.add_documents(changed)
        self.assertEqual(updated, {"added": 1, "removed": 2})
        self.assertEqual(self.store.count(), 1)

        hits = self.store.search("RAG", top_k=3)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["source"], "doc.md")
        self.assertEqual(hits[0]["content"], "更新后的 RAG 文档内容")

    def test_delete_by_source_keeps_other_documents(self):
        self.store.add_documents(
            [{"content": "A 文档内容", "source": "a.md", "chunk_index": 0}]
        )
        self.store.add_documents(
            [{"content": "B 文档内容", "source": "b.md", "chunk_index": 0}]
        )
        self.assertEqual(self.store.count(), 2)
        self.assertEqual(self.store.delete_by_source("a.md"), 1)
        self.assertEqual(self.store.get_all_sources(), ["b.md"])
        self.assertEqual(self.store.count(), 1)


class RAGEngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.store = VectorStore(
            persist_dir=str(self.tmp_path / "chroma"),
            embedding_function=FakeEmbeddingFunction(),
        )
        self.llm = FakeLLM()
        self.engine = RAGEngine(vector_store=self.store, llm=self.llm)

    def tearDown(self):
        self.tmp.cleanup()

    def test_upload_is_idempotent_and_ask_uses_retrieved_context(self):
        doc = self.tmp_path / "rag.md"
        doc.write_text("RAG 是检索增强生成，Chroma 用于保存向量。", encoding="utf-8")

        first = self.engine.upload_document(str(doc))
        self.assertTrue(first["success"])
        self.assertEqual(first["total_chunks"], 1)
        self.assertEqual(first["total_in_db"], 1)

        again = self.engine.upload_document(str(doc))
        self.assertTrue(again["success"])
        self.assertEqual(again["total_in_db"], 1)

        doc.write_text("RAG 的新版本内容：先检索，再生成。", encoding="utf-8")
        changed = self.engine.upload_document(str(doc))
        self.assertTrue(changed["success"])
        self.assertEqual(changed["total_in_db"], 1)
        self.assertEqual(changed["replaced_chunks"], 1)

        result = self.engine.ask("什么是 RAG？", top_k=2)
        self.assertEqual(result["answer"], "这是测试回答")
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["source"], "rag.md")
        self.assertIn("先检索，再生成", self.llm.last_prompt)
        self.assertIn("参考资料", self.llm.last_prompt)

    def test_ask_passes_recent_history_to_model(self):
        doc = self.tmp_path / "guide.md"
        doc.write_text("RAG 是检索增强生成，它能利用外部知识并减少幻觉。", encoding="utf-8")
        self.engine.upload_document(str(doc))
        history = [
            {"role": "user", "content": "什么是RAG？"},
            {"role": "assistant", "content": "RAG 是检索增强生成。"},
        ]

        result = self.engine.ask("它有什么优点？", top_k=2, history=history)
        self.assertEqual(result["history_used"], 2)
        messages = self.llm.last_messages
        self.assertEqual(
            [m["role"] for m in messages], ["system", "user", "assistant", "user"]
        )
        self.assertEqual(messages[1]["content"], "什么是RAG？")
        self.assertEqual(messages[2]["content"], "RAG 是检索增强生成。")
        self.assertIn("它有什么优点？", messages[3]["content"])
        self.assertIn("参考资料", messages[3]["content"])

    def test_history_is_trimmed_and_invalid_entries_ignored(self):
        doc = self.tmp_path / "guide.md"
        doc.write_text("这是一个用于历史裁剪测试的文档。", encoding="utf-8")
        self.engine.upload_document(str(doc))
        history = [
            {"role": "user", "content": "第一轮问题"},
            {"role": "assistant", "content": "第一轮回答"},
            {"role": "user", "content": "第二轮问题"},
            {"role": "assistant", "content": "第二轮回答"},
            {"role": "system", "content": "不应该被接受"},
            {"role": "user", "content": ""},
        ]
        with mock.patch.object(config, "max_history_messages", return_value=2), mock.patch.object(
            config, "max_history_chars", return_value=100
        ):
            result = self.engine.ask("第三轮问题", history=history)
        self.assertEqual(result["history_used"], 2)
        self.assertEqual(
            self.llm.last_messages[1:3],
            [
                {"role": "user", "content": "第二轮问题"},
                {"role": "assistant", "content": "第二轮回答"},
            ],
        )

    def test_smalltalk_does_not_retrieve_or_call_model(self):
        result = self.engine.ask("你好！", top_k=2)
        self.assertEqual(result["sources"], [])
        self.assertIn("本地知识库问答助手", result["answer"])
        self.assertIsNone(self.llm.last_messages)

    def test_greeting_plus_real_question_still_uses_rag(self):
        doc = self.tmp_path / "rag.md"
        doc.write_text("RAG 是检索增强生成。", encoding="utf-8")
        self.engine.upload_document(str(doc))
        result = self.engine.ask("你好，请问什么是 RAG？", top_k=2)
        self.assertEqual(result["answer"], "这是测试回答")
        self.assertIsNotNone(self.llm.last_messages)
        self.assertEqual(len(result["sources"]), 1)

    def test_refusal_answer_drops_unrelated_sources(self):
        doc = self.tmp_path / "db.md"
        doc.write_text("数据库索引用于加速查询。", encoding="utf-8")
        self.engine.upload_document(str(doc))
        self.llm.reply = "根据知识库中的资料，我无法回答这个问题。"
        result = self.engine.ask("今天天气怎么样？", top_k=2)
        self.assertEqual(result["answer"], REFUSAL_ANSWER)
        self.assertEqual(result["sources"], [])

    def test_history_filters_smalltalk_and_refusal_turns(self):
        doc = self.tmp_path / "db.md"
        doc.write_text("数据库索引用于加速查询。", encoding="utf-8")
        self.engine.upload_document(str(doc))
        history = [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": GREETING_REPLY},
            {"role": "user", "content": "什么是 RAG？"},
            {"role": "assistant", "content": REFUSAL_ANSWER},
            {"role": "user", "content": "什么是数据库索引？"},
            {"role": "assistant", "content": "数据库索引用于加速查询。"},
        ]
        result = self.engine.ask("它有什么优点？", top_k=2, history=history)
        self.assertEqual(result["history_used"], 2)
        self.assertEqual(
            self.llm.last_rewrite_history,
            [
                {"role": "user", "content": "什么是数据库索引？"},
                {"role": "assistant", "content": "数据库索引用于加速查询。"},
            ],
        )
        self.assertEqual(
            [m["role"] for m in self.llm.last_messages],
            ["system", "user", "assistant", "user"],
        )
        self.assertNotIn("你好", str(self.llm.last_messages))

    def test_rewritten_query_is_used_for_retrieval(self):
        doc = self.tmp_path / "rag.md"
        doc.write_text("RAG 是检索增强生成，它能利用外部知识。", encoding="utf-8")
        self.engine.upload_document(str(doc))
        history = [
            {"role": "user", "content": "什么是 RAG？"},
            {"role": "assistant", "content": "RAG 是检索增强生成。"},
        ]
        self.llm.rewritten_query = "RAG 有什么优点？"
        with mock.patch.object(self.store, "search", wraps=self.store.search) as search_mock:
            self.engine.ask("它有什么优点？", top_k=2, history=history)
        self.assertEqual(search_mock.call_args.args[0], "RAG 有什么优点？")
        self.assertEqual(self.llm.rewrite_calls, 1)

    def test_ask_stream_emits_tokens_and_done(self):
        doc = self.tmp_path / "rag.md"
        doc.write_text("RAG 是检索增强生成。", encoding="utf-8")
        self.engine.upload_document(str(doc))
        events = list(self.engine.ask_stream("什么是 RAG？", top_k=2))
        self.assertEqual([event["type"] for event in events], ["token", "done"])
        self.assertEqual(events[0]["content"], "这是测试回答")
        self.assertEqual(events[1]["answer"], "这是测试回答")
        self.assertEqual(len(events[1]["sources"]), 1)

    def test_ask_validates_top_k_and_empty_knowledge_base(self):
        with self.assertRaises(ValueError):
            self.engine.ask("hi", top_k=0)
        with self.assertRaises(ValueError):
            self.engine.ask("hi", top_k=999)
        result = self.engine.ask("没有文档时", top_k=3)
        self.assertIn("知识库为空", result["answer"])
        self.assertEqual(result["sources"], [])

    def test_status_reports_health_and_sources(self):
        doc = self.tmp_path / "info.txt"
        doc.write_text("本地知识库测试文档。", encoding="utf-8")
        self.engine.upload_document(str(doc))
        status = self.engine.get_status()
        self.assertTrue(status["ready"])
        self.assertEqual(status["sources"], ["info.txt"])
        self.assertEqual(status["total_documents"], 1)
        self.assertEqual(status["llm_model"], "fake-model")


if __name__ == "__main__":
    unittest.main()
