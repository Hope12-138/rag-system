"""小问候/致谢/能力询问和拒答识别的单元测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.rag_engine import REFUSAL_ANSWER, is_refusal_answer
from app.smalltalk import (
    FAREWELL_REPLY,
    GREETING_REPLY,
    HELP_REPLY,
    THANKS_REPLY,
    normalize,
    smalltalk_reply,
)


class SmalltalkTests(unittest.TestCase):
    def test_greetings(self):
        for text in ["你好", "你好！", "您好呀", "嗨", "哈喽～", "hello!", "Hi there", "Good morning!", "在吗？", "你好吗？"]:
            with self.subTest(text=text):
                self.assertEqual(smalltalk_reply(text), GREETING_REPLY)

    def test_thanks(self):
        for text in ["谢谢", "谢谢你！", "多谢啦", "感谢您", "Thanks!", "Thank you!"]:
            with self.subTest(text=text):
                self.assertEqual(smalltalk_reply(text), THANKS_REPLY)

    def test_farewell_and_help(self):
        for text in ["再见", "拜拜！", "Bye", "Goodbye!"]:
            with self.subTest(text=text):
                self.assertEqual(smalltalk_reply(text), FAREWELL_REPLY)
        for text in ["你是谁？", "你能做什么", "介绍一下你自己", "帮助", "help"]:
            with self.subTest(text=text):
                self.assertEqual(smalltalk_reply(text), HELP_REPLY)

    def test_real_questions_are_not_smalltalk(self):
        for text in [
            "你好，请问什么是 RAG？",
            "hello world 是什么意思",
            "谢谢你的回答，请继续解释",
            "你能做什么？什么是数据库索引",
            "hi，帮我查一下主键和索引的区别",
        ]:
            with self.subTest(text=text):
                self.assertIsNone(smalltalk_reply(text))

    def test_normalize(self):
        self.assertEqual(normalize(" Ｈｅｌｌｏ！ "), "hello")
        self.assertEqual(smalltalk_reply("   "), None)

    def test_refusal_answer_detection(self):
        self.assertTrue(is_refusal_answer(REFUSAL_ANSWER))
        self.assertTrue(is_refusal_answer("根据知识库中的资料，我无法回答这个问题。"))
        self.assertTrue(is_refusal_answer("参考资料中没有相关信息，无法回答。"))
        self.assertFalse(is_refusal_answer("数据库索引用于加速查询，引用了来源文件。"))
        self.assertFalse(is_refusal_answer("这是一个正常的回答。"))


if __name__ == "__main__":
    unittest.main()
