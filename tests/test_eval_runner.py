"""评测集和确定性评测逻辑的单元测试（不调用 Ollama）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.run_eval import (
    DEFAULT_DATASET,
    grade_case,
    keyword_group_hits,
    load_dataset,
    summarize,
)
from app.rag_engine import REFUSAL_ANSWER
from app.smalltalk import GREETING_REPLY, smalltalk_reply


class EvaluationDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset(DEFAULT_DATASET)
        cls.cases = {case["id"]: case for case in cls.dataset["cases"]}

    def test_dataset_size_and_distribution(self):
        self.assertEqual(len(self.cases), 30)
        counts = {}
        for case in self.cases.values():
            counts[case["category"]] = counts.get(case["category"], 0) + 1
        self.assertEqual(
            counts,
            {"answer": 18, "refuse": 6, "smalltalk": 3, "followup": 3},
        )

    def test_answerable_schema(self):
        for case in self.cases.values():
            if case["category"] not in ("answer", "followup"):
                continue
            self.assertTrue(case["keyword_groups"], case["id"])
            self.assertTrue(case["expected_source"], case["id"])
            self.assertGreaterEqual(case["min_group_hits"], 1, case["id"])
            self.assertLessEqual(case["min_group_hits"], len(case["keyword_groups"]), case["id"])
            self.assertTrue(all(group for group in case["keyword_groups"]), case["id"])

    def test_followup_cases_have_history(self):
        for case in self.cases.values():
            if case["category"] == "followup":
                self.assertGreaterEqual(len(case.get("history", [])), 2, case["id"])


class EvaluationGradingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dataset = load_dataset(DEFAULT_DATASET)
        cls.cases = {case["id"]: case for case in dataset["cases"]}

    def test_keyword_group_hits_normalizes_case_and_spaces(self):
        case = self.cases["ai_dl_architectures"]
        self.assertEqual(
            keyword_group_hits("卷积神经网络（CNN）、RNN、transformer", case["keyword_groups"]),
            [True, True, True],
        )

    def test_answer_passes_with_keywords_and_source(self):
        case = self.cases["ai_what_is_ai"]
        result = grade_case(
            case,
            "人工智能是计算机科学的一个分支，致力于执行需要人类智能才能完成的任务。",
            [{"source": "AI基础知识.md", "snippet": "x"}],
        )
        self.assertTrue(result["passed"])
        self.assertTrue(result["answer_ok"])
        self.assertTrue(result["source_ok"])

    def test_answer_fails_with_wrong_source(self):
        case = self.cases["ai_what_is_ai"]
        result = grade_case(
            case,
            "人工智能是计算机科学的一个分支，致力于执行需要人类智能才能完成的任务。",
            [{"source": "README.md"}],
        )
        self.assertFalse(result["passed"])
        self.assertFalse(result["source_ok"])

    def test_answer_fails_when_refused(self):
        case = self.cases["ai_what_is_ai"]
        result = grade_case(case, REFUSAL_ANSWER, [])
        self.assertFalse(result["passed"])
        self.assertTrue(result["refused"])

    def test_refusal_passes_only_without_sources(self):
        case = self.cases["refuse_weather"]
        good = grade_case(case, REFUSAL_ANSWER, [])
        self.assertTrue(good["passed"])
        bad_sources = grade_case(case, REFUSAL_ANSWER, [{"source": "AI基础知识.md"}])
        self.assertFalse(bad_sources["passed"])
        bad_answer = grade_case(case, "今天晴天。", [])
        self.assertFalse(bad_answer["passed"])

    def test_smalltalk_must_use_fixed_reply(self):
        case = self.cases["smalltalk_hello"]
        good = grade_case(case, GREETING_REPLY, [])
        self.assertTrue(good["passed"])
        self.assertEqual(smalltalk_reply(case["question"]), GREETING_REPLY)
        self.assertFalse(grade_case(case, "你好", [])["passed"])
        self.assertFalse(grade_case(case, GREETING_REPLY, [{"source": "README.md"}])["passed"])

    def test_summarize_metrics(self):
        items = [
            {
                "category": "answer",
                "passed": True,
                "answer_ok": True,
                "source_ok": True,
                "refused": False,
                "latency_s": 1.0,
            },
            {
                "category": "answer",
                "passed": False,
                "answer_ok": True,
                "source_ok": False,
                "refused": False,
                "latency_s": 2.0,
            },
            {
                "category": "refuse",
                "passed": True,
                "answer_ok": True,
                "source_ok": True,
                "latency_s": 1.0,
            },
            {
                "category": "smalltalk",
                "passed": False,
                "answer_ok": False,
                "source_ok": True,
                "latency_s": 0.0,
            },
        ]
        summary = summarize(items)
        self.assertEqual(summary["total"], 4)
        self.assertEqual(summary["passed"], 2)
        self.assertEqual(summary["pass_rate"], 0.5)
        self.assertEqual(summary["answer_accuracy"], 1.0)
        self.assertEqual(summary["source_accuracy"], 0.5)
        self.assertEqual(summary["refusal_accuracy"], 1.0)
        self.assertEqual(summary["smalltalk_accuracy"], 0.0)
        self.assertEqual(summary["avg_latency_s"], 1.0)


if __name__ == "__main__":
    unittest.main()
