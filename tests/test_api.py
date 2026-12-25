"""Flask API 单元测试：使用假引擎，不调用 Ollama、不读写真实知识库。"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# app.flask_app 在 import 时会创建一个默认 app；先指向临时数据目录，避免触碰真实数据。
os.environ.setdefault("RAG_DATA_DIR", tempfile.mkdtemp(prefix="rag-unit-data-"))

from app.flask_app import create_app
from app.conversation_store import ConversationStore


class FakeEngine:
    def __init__(self):
        self.calls = []
        self.fail_ask = False
        self.fail_upload = False
        self.delete_result = 0
        self.last_history = []

    def get_status(self):
        return {
            "total_documents": 2,
            "total_chunks": 2,
            "sources": ["文档.md"],
            "llm_model": "fake-model",
            "embed_model": "fake-embed",
            "ready": True,
            "health": {"ok": True, "error": None, "missing_models": [], "available_models": []},
        }

    def ask(self, question, top_k=3, history=None):
        if self.fail_ask:
            raise RuntimeError("模型服务不可用")
        self.last_history = list(history or [])
        self.calls.append(("ask", question, top_k))
        return {"answer": "测试回答", "sources": [{"source": "文档.md", "snippet": "片段", "relevance": 0.9}]}

    def ask_stream(self, question, top_k=3, history=None):
        if self.fail_ask:
            raise RuntimeError("模型服务不可用")
        self.last_history = list(history or [])
        self.calls.append(("ask_stream", question, top_k))
        yield {"type": "token", "content": "测试"}
        yield {"type": "token", "content": "回答"}
        yield {
            "type": "done",
            "answer": "测试回答",
            "sources": [{"source": "文档.md", "snippet": "片段", "relevance": 0.9}],
            "history_used": len(self.last_history),
        }

    def upload_document(self, file_path, source=None):
        if self.fail_upload:
            return {"success": False, "filename": source, "error": "模拟入库失败"}
        self.calls.append(("upload", str(file_path), source))
        return {"success": True, "filename": source, "total_chunks": 1, "total_in_db": 1}

    def delete_document(self, source):
        self.calls.append(("delete", source))
        return self.delete_result

    def clear(self):
        self.calls.append(("clear",))


class FlaskApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.upload_dir = Path(self.tmp.name) / "uploads"
        self.engine = FakeEngine()
        self.store = ConversationStore(Path(self.tmp.name) / "chat.db")
        self.app = create_app(
            engine=self.engine,
            upload_dir=self.upload_dir,
            conversation_store=self.store,
        )
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def test_status_returns_json(self):
        response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["ready"])
        self.assertEqual(data["total_documents"], 2)

    def test_ask_validates_top_k_and_json_body(self):
        for bad in ("abc", 0, -1, 11, None, True, 2.5):
            response = self.client.post("/api/ask", json={"question": "hi", "top_k": bad})
            self.assertEqual(response.status_code, 400, f"top_k={bad!r}")
            self.assertIn("error", response.get_json())
        response = self.client.post("/api/ask", data="not json", content_type="application/json")
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())
        self.assertEqual(self.engine.calls, [])

    def test_ask_valid_and_string_top_k(self):
        response = self.client.post("/api/ask", json={"question": " 什么是 RAG？ ", "top_k": "3"})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["answer"], "测试回答")
        self.assertTrue(data["conversation_id"])
        self.assertEqual(self.engine.calls, [("ask", "什么是 RAG？", 3)])

    def test_ask_model_error_returns_json_not_html(self):
        self.engine.fail_ask = True
        response = self.client.post("/api/ask", json={"question": "hi", "top_k": 3})
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.content_type.split(";")[0], "application/json")
        self.assertIn("模型服务不可用", response.get_json()["error"])
        self.assertEqual(self.client.get("/api/conversations").get_json()["conversations"], [])

    def _sse_events(self, response):
        events = []
        for line in response.get_data(as_text=True).splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
        return events

    def test_stream_endpoint_streams_tokens_and_persists(self):
        response = self.client.post("/api/ask/stream", json={"question": "什么是 RAG？", "top_k": 2})
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/event-stream", response.content_type)
        events = self._sse_events(response)
        self.assertEqual([e["type"] for e in events], ["token", "token", "done"])
        self.assertEqual("".join(e["content"] for e in events if e["type"] == "token"), "测试回答")
        done = events[-1]
        self.assertEqual(done["answer"], "测试回答")
        self.assertTrue(done["conversation_id"])
        self.assertEqual(done["history_used"], 0)
        self.assertIn(("ask_stream", "什么是 RAG？", 2), self.engine.calls)
        detail = self.client.get("/api/conversations/" + done["conversation_id"]).get_json()
        self.assertEqual(len(detail["messages"]), 2)
        self.assertEqual(detail["messages"][1]["content"], "测试回答")
        self.assertEqual(detail["messages"][1]["sources"][0]["source"], "文档.md")

    def test_stream_follow_up_passes_history(self):
        first = self._sse_events(
            self.client.post("/api/ask/stream", json={"question": "什么是 RAG？", "top_k": 2})
        )[-1]
        conversation_id = first["conversation_id"]
        second = self._sse_events(
            self.client.post(
                "/api/ask/stream",
                json={"question": "它有什么优点？", "top_k": 2, "conversation_id": conversation_id},
            )
        )[-1]
        self.assertEqual(second["conversation_id"], conversation_id)
        self.assertEqual(second["history_used"], 2)
        self.assertEqual(len(self.engine.last_history), 2)
        self.assertEqual(self.engine.last_history[0]["content"], "什么是 RAG？")
        detail = self.client.get("/api/conversations/" + conversation_id).get_json()
        self.assertEqual(len(detail["messages"]), 4)

    def test_stream_endpoint_error_and_validation(self):
        bad = self.client.post("/api/ask/stream", json={"question": "hi", "top_k": "abc"})
        self.assertEqual(bad.status_code, 400)
        self.assertIn("error", bad.get_json())

        self.engine.fail_ask = True
        response = self.client.post("/api/ask/stream", json={"question": "hi", "top_k": 2})
        self.assertEqual(response.status_code, 200)
        events = self._sse_events(response)
        self.assertEqual(events[-1]["type"], "error")
        self.assertIn("模型服务不可用", events[-1]["error"])
        self.assertEqual(self.client.get("/api/conversations").get_json()["conversations"], [])

    def test_multi_turn_conversation_is_persisted(self):
        first = self.client.post("/api/ask", json={"question": "什么是 RAG？", "top_k": 2}).get_json()
        self.assertTrue(first["conversation_id"])
        self.assertEqual(self.engine.last_history, [])
        conversation_id = first["conversation_id"]

        second = self.client.post(
            "/api/ask",
            json={"question": "它有什么优点？", "top_k": 2, "conversation_id": conversation_id},
        ).get_json()
        self.assertEqual(second["conversation_id"], conversation_id)
        self.assertEqual(len(self.engine.last_history), 2)
        self.assertEqual(self.engine.last_history[0]["role"], "user")
        self.assertEqual(self.engine.last_history[0]["content"], "什么是 RAG？")
        self.assertEqual(self.engine.last_history[1]["role"], "assistant")
        self.assertEqual(self.engine.last_history[1]["content"], "测试回答")

        conversations = self.client.get("/api/conversations").get_json()["conversations"]
        self.assertEqual(len(conversations), 1)
        self.assertEqual(conversations[0]["id"], conversation_id)
        self.assertEqual(conversations[0]["title"], "什么是 RAG？")
        self.assertEqual(conversations[0]["message_count"], 4)

        detail = self.client.get(f"/api/conversations/{conversation_id}").get_json()
        messages = detail["messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user", "assistant"])
        self.assertEqual(messages[0]["content"], "什么是 RAG？")
        self.assertEqual(messages[2]["content"], "它有什么优点？")
        self.assertEqual(messages[1]["sources"][0]["source"], "文档.md")
        self.assertTrue(detail["conversation"]["message_count"] == 4)

    def test_unknown_conversation_returns_404_json(self):
        response = self.client.post(
            "/api/ask", json={"question": "hi", "top_k": 3, "conversation_id": "missing"}
        )
        self.assertEqual(response.status_code, 404)
        self.assertIsNotNone(response.get_json().get("error"))
        self.assertEqual(self.engine.calls, [])
        self.assertEqual(self.client.get("/api/conversations/missing").status_code, 404)
        self.assertEqual(self.client.delete("/api/conversations/missing").status_code, 404)

    def test_delete_conversation_removes_messages(self):
        first = self.client.post("/api/ask", json={"question": "第一问", "top_k": 3}).get_json()
        conversation_id = first["conversation_id"]
        response = self.client.delete(f"/api/conversations/{conversation_id}")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["success"])
        self.assertEqual(self.client.get("/api/conversations").get_json()["conversations"], [])
        self.assertEqual(self.client.get(f"/api/conversations/{conversation_id}").status_code, 404)
        self.assertEqual(self.store.get_messages(conversation_id), [])

    def test_upload_chinese_filename_is_preserved(self):
        content = "这是一份中文文件名的测试文档。".encode("utf-8")
        response = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(content), "知识库.md")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        result = response.get_json()["results"][0]
        self.assertTrue(result["success"])
        self.assertEqual(result["filename"], "知识库.md")

        upload_calls = [c for c in self.engine.calls if c[0] == "upload"]
        self.assertEqual(len(upload_calls), 1)
        stored_path = Path(upload_calls[0][1])
        self.assertEqual(stored_path.suffix, ".md")
        self.assertTrue(stored_path.exists())
        self.assertNotIn("知识库", stored_path.name)
        self.assertEqual(stored_path.read_bytes(), content)

    def test_upload_rejects_unsupported_extension(self):
        response = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(b"oops"), "evil.exe")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        result = response.get_json()["results"][0]
        self.assertFalse(result["success"])
        self.assertIn("不支持", result["error"])
        self.assertEqual([c for c in self.engine.calls if c[0] == "upload"], [])
        self.assertEqual(list(self.upload_dir.iterdir()), [])

    def test_failed_ingestion_removes_orphan_file(self):
        self.engine.fail_upload = True
        response = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(b"content"), "good.md")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.get_json()["results"][0]["success"])
        self.assertEqual(list(self.upload_dir.iterdir()), [])

    def test_delete_document_endpoint(self):
        self.engine.delete_result = 3
        response = self.client.post("/api/documents/delete", json={"source": "文档.md"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"success": True, "removed": 3})
        self.assertIn(("delete", "文档.md"), self.engine.calls)

        invalid = self.client.post("/api/documents/delete", json={"source": ""})
        self.assertEqual(invalid.status_code, 400)
        self.assertIn("error", invalid.get_json())

    def test_clear_endpoint(self):
        response = self.client.post("/api/clear")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["success"])
        self.assertIn(("clear",), self.engine.calls)


if __name__ == "__main__":
    unittest.main()
