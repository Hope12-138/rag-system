"""会话存储的单元测试（纯 SQLite，不依赖 Flask/Ollama）。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.conversation_store import ConversationStore, make_title


class ConversationStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = ConversationStore(Path(self.tmp.name) / "chat.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_make_title(self):
        self.assertEqual(make_title("  什么是 RAG？ "), "什么是 RAG？")
        self.assertEqual(make_title(" \n "), "新对话")
        self.assertTrue(make_title("长" * 100).endswith("…"))

    def test_add_exchange_creates_conversation_and_messages(self):
        conversation_id = self.store.add_exchange(
            None,
            "什么是RAG？",
            "RAG 是检索增强生成。",
            [{"source": "AI基础知识.md", "snippet": "片段", "relevance": 0.9}],
        )
        self.assertTrue(conversation_id)
        conversation = self.store.get_conversation(conversation_id)
        self.assertEqual(conversation["title"], "什么是RAG？")
        conversations = self.store.list_conversations()
        self.assertEqual(len(conversations), 1)
        self.assertEqual(conversations[0]["message_count"], 2)

        messages = self.store.get_messages(conversation_id)
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
        self.assertEqual(messages[0]["content"], "什么是RAG？")
        self.assertEqual(messages[1]["content"], "RAG 是检索增强生成。")
        self.assertEqual(messages[1]["sources"][0]["source"], "AI基础知识.md")
        self.assertEqual(messages[1]["sources"][0]["relevance"], 0.9)
        self.assertEqual(messages[0]["sources"], [])

    def test_follow_up_appends_to_same_conversation(self):
        conversation_id = self.store.add_exchange(None, "第一问", "第一答", [])
        returned_id = self.store.add_exchange(conversation_id, "它有什么优点？", "第二答", [])
        self.assertEqual(returned_id, conversation_id)
        messages = self.store.get_messages(conversation_id)
        self.assertEqual(len(messages), 4)
        self.assertEqual(messages[2]["content"], "它有什么优点？")
        self.assertEqual(messages[3]["content"], "第二答")
        conversation = self.store.get_conversation(conversation_id)
        self.assertEqual(conversation["title"], "第一问")
        self.assertEqual(len(self.store.list_conversations()), 1)

    def test_add_exchange_to_missing_conversation_raises(self):
        with self.assertRaises(KeyError):
            self.store.add_exchange("missing", "问题", "回答", [])

    def test_delete_conversation_cascades_messages(self):
        conversation_id = self.store.add_exchange(None, "问题", "回答", [])
        self.assertTrue(self.store.delete_conversation(conversation_id))
        self.assertIsNone(self.store.get_conversation(conversation_id))
        self.assertEqual(self.store.get_messages(conversation_id), [])
        self.assertEqual(self.store.list_conversations(), [])
        self.assertFalse(self.store.delete_conversation(conversation_id))

    def test_create_empty_conversation(self):
        conversation = self.store.create_conversation("手动标题")
        fetched = self.store.get_conversation(conversation["id"])
        self.assertEqual(fetched["title"], "手动标题")
        self.assertEqual(self.store.get_messages(conversation["id"]), [])


if __name__ == "__main__":
    unittest.main()
