#!/usr/bin/env python3
"""对本地 RAG 知识库跑一遍基线评测。

评测使用临时复制的数据目录，不会改动真实的知识库或会话历史。
运行前需要 Ollama 正常运行，并且当前 embedding / LLM 模型已经安装。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
import unicodedata
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.rag_engine import REFUSAL_ANSWER, RAGEngine, is_refusal_answer
from app.smalltalk import smalltalk_reply

DEFAULT_DATASET = Path(__file__).with_name("eval_set.json")
DEFAULT_DATA_DIR = ROOT / "data"


def load_dataset(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = data.get("cases", [])
    if not isinstance(cases, list) or not cases:
        raise ValueError("评测集没有 cases")
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("评测集存在重复的 case id")
    return data


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    return "".join(text.split())


def keyword_group_hits(answer: str, groups: list[list[str]]) -> list[bool]:
    normalized = _normalize(answer)
    return [any(_normalize(word) in normalized for word in group) for group in groups]


def grade_case(case: dict, answer: str, sources: list[dict]) -> dict:
    """对单条结果做确定性判定，返回是否通过以及失败原因。"""
    answer = answer or ""
    sources = sources or []
    source_relevance = [
        {"source": str(source.get("source", "")), "relevance": source.get("relevance")}
        for source in sources
        if isinstance(source, dict) and source.get("source")
    ]
    source_names = sorted({item["source"] for item in source_relevance})
    category = case["category"]
    reasons: list[str] = []
    result = {
        "id": case["id"],
        "category": category,
        "question": case["question"],
        "answer": answer,
        "source_names": source_names,
        "source_relevance": source_relevance,
        "expected_source": case.get("expected_source"),
        "passed": False,
    }

    if category in ("answer", "followup"):
        hits = keyword_group_hits(answer, case.get("keyword_groups", []))
        required = int(case.get("min_group_hits", 1))
        refused = is_refusal_answer(answer)
        answer_ok = (not refused) and sum(hits) >= required
        expected_source = case.get("expected_source")
        source_ok = bool(expected_source) and expected_source in source_names
        if refused:
            reasons.append("被拒答")
        elif sum(hits) < required:
            reasons.append(f"关键词组命中 {sum(hits)}/{len(hits)}，要求 {required}")
        if not source_ok:
            reasons.append(
                "来源不符：期望 %r，实际 %r" % (expected_source, source_names)
            )
        result.update(
            {
                "answer_ok": answer_ok,
                "source_ok": source_ok,
                "refused": refused,
                "keyword_group_hits": hits,
                "min_group_hits": required,
                "passed": answer_ok and source_ok,
            }
        )
    elif category == "refuse":
        passed = answer.strip() == REFUSAL_ANSWER and not source_names
        if answer.strip() != REFUSAL_ANSWER:
            reasons.append("没有返回标准拒答句")
        if source_names:
            reasons.append("拒答时仍返回了来源")
        result.update({"answer_ok": passed, "source_ok": not source_names, "passed": passed})
    elif category == "smalltalk":
        expected = smalltalk_reply(case["question"])
        passed = bool(expected) and answer.strip() == expected and not source_names
        if answer.strip() != expected:
            reasons.append("没有返回对应的固定寒暄回复")
        if source_names:
            reasons.append("寒暄回复不应带来源")
        result.update({"answer_ok": passed, "source_ok": not source_names, "passed": passed})
    else:
        reasons.append(f"未知 category: {category}")

    result["failure_reasons"] = reasons
    return result


def summarize(items: list[dict]) -> dict:
    answerable = [x for x in items if x["category"] in ("answer", "followup")]
    refused = [x for x in items if x["category"] == "refuse"]
    smalltalk = [x for x in items if x["category"] == "smalltalk"]
    latencies = [x["latency_s"] for x in items if x.get("latency_s") is not None]
    total = len(items)
    passed = sum(1 for x in items if x["passed"])

    def ratio(numerator: int, denominator: int) -> float:
        return round(numerator / denominator, 4) if denominator else 0.0

    by_category = {}
    for category in sorted({x["category"] for x in items}):
        subset = [x for x in items if x["category"] == category]
        by_category[category] = {
            "total": len(subset),
            "passed": sum(1 for x in subset if x["passed"]),
            "pass_rate": ratio(sum(1 for x in subset if x["passed"]), len(subset)),
        }

    return {
        "total": total,
        "passed": passed,
        "pass_rate": ratio(passed, total),
        "answerable_total": len(answerable),
        "answer_accuracy": ratio(sum(1 for x in answerable if x.get("answer_ok")), len(answerable)),
        "source_accuracy": ratio(sum(1 for x in answerable if x.get("source_ok")), len(answerable)),
        "false_refusals": sum(1 for x in answerable if x.get("refused")),
        "refusal_total": len(refused),
        "refusal_accuracy": ratio(sum(1 for x in refused if x["passed"]), len(refused)),
        "smalltalk_total": len(smalltalk),
        "smalltalk_accuracy": ratio(sum(1 for x in smalltalk if x["passed"]), len(smalltalk)),
        "avg_latency_s": round(statistics.mean(latencies), 2) if latencies else None,
        "median_latency_s": round(statistics.median(latencies), 2) if latencies else None,
        "by_category": by_category,
    }


def _short(text: str, limit: int = 260) -> str:
    text = (text or "").replace("\r", " ").replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def write_markdown(report: dict, path: Path) -> None:
    run = report["run"]
    summary = report["summary"]
    lines = [
        "# RAG 系统基线评测",
        "",
        f"- 运行时间：{run['finished_at']}",
        f"- 模型：`{run['llm_model']}` / embedding：`{run['embed_model']}`",
        f"- 知识库：{run['total_documents']} 个文档块，{len(run['sources'])} 个来源文件",
        f"- 评测集：`{report['dataset']['name']}`（{summary['total']} 题，top_k={run['top_k']}）",
        "",
        "## 总览",
        "",
        "| 指标 | 结果 |",
        "|---|---:|",
        f"| 全部通过率 | {summary['passed']}/{summary['total']}（{summary['pass_rate']:.1%}） |",
        f"| 可回答问题的答对率 | {summary['answer_accuracy']:.1%}（{summary['answerable_total']} 题） |",
        f"| 可回答问题的来源正确率 | {summary['source_accuracy']:.1%} |",
        f"| 应当拒答题的拒答率 | {summary['refusal_accuracy']:.1%}（{summary['refusal_total']} 题） |",
        f"| 寒暄固定回复正确率 | {summary['smalltalk_accuracy']:.1%}（{summary['smalltalk_total']} 题） |",
        f"| 平均耗时 | {summary['avg_latency_s']} 秒 |",
        f"| 中位耗时 | {summary['median_latency_s']} 秒 |",
        "",
        "> 判定方式：可答问题要求未拒答、命中所列关键词组达到要求、且来源文件正确；"
        "应当拒答的问题必须返回固定拒答句且不带来源。这里没有额外的 LLM 裁判。",
        "",
        "## 分类结果",
        "",
        "| 类别 | 通过 / 总数 | 通过率 |",
        "|---|---:|---:|",
    ]
    for category, values in summary["by_category"].items():
        lines.append(
            f"| {category} | {values['passed']} / {values['total']} | {values['pass_rate']:.1%} |"
        )

    failures = [item for item in report["cases"] if not item["passed"]]
    lines.extend(["", "## 失败案例", ""])
    if not failures:
        lines.append("本批评测没有失败案例。")
    for item in failures:
        lines.extend(
            [
                f"### {item['id']}（{item['category']}）",
                "",
                f"- 问题：{item['question']}",
                f"- 原因：{'；'.join(item.get('failure_reasons') or [])}",
                f"- 耗时：{item.get('latency_s')} 秒",
                f"- 回答：{_short(item.get('answer', ''), 500)}",
                f"- 来源：{item.get('source_names')}",
                "",
            ]
        )

    lines.extend(["## 全部案例", "", "| id | 类别 | 结果 | 耗时(s) | 来源 |", "|---|---|---|---:|---|"])
    for item in report["cases"]:
        lines.append(
            f"| {item['id']} | {item['category']} | {'✅' if item['passed'] else '❌'} | "
            f"{item.get('latency_s', '')} | {', '.join(item.get('source_names') or [])} |"
        )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def prepare_isolated_data(data_dir: Path) -> tempfile.TemporaryDirectory:
    """把知识库复制到临时目录，并把 RAG 的环境变量指向它。"""
    data_dir = Path(data_dir).expanduser().resolve()
    if not (data_dir / "chroma_db").is_dir():
        raise FileNotFoundError(f"没有找到 Chroma 数据库: {data_dir / 'chroma_db'}")
    holder = tempfile.TemporaryDirectory(prefix="rag-eval-")
    copied = Path(holder.name) / "data"
    shutil.copytree(data_dir, copied)
    os.environ["RAG_DATA_DIR"] = str(copied)
    os.environ["RAG_CHROMA_DIR"] = str(copied / "chroma_db")
    os.environ["RAG_UPLOAD_DIR"] = str(copied / "uploads")
    os.environ["RAG_CHAT_DB"] = str(copied / "chat_history.sqlite3")
    return holder


def run_evaluation(dataset: dict, data_dir: Path, target_top_k: int | None = None, case_ids=None, limit=None) -> dict:
    holder = prepare_isolated_data(data_dir)
    try:
        cases = dataset["cases"]
        if case_ids:
            wanted = set(case_ids)
            cases = [case for case in cases if case["id"] in wanted]
        if limit is not None:
            cases = cases[:limit]
        if not cases:
            raise ValueError("过滤后没有可运行的评测案例")

        engine = RAGEngine()
        status = engine.get_status()
        if not status.get("ready"):
            raise RuntimeError("Ollama / 模型未就绪: " + str(status.get("health", {}).get("error")))
        default_top_k = target_top_k or int(dataset.get("meta", {}).get("default_top_k", 3))
        started_at = datetime.now().astimezone().isoformat(timespec="seconds")
        items = []

        for index, case in enumerate(cases, 1):
            top_k = int(case.get("top_k", default_top_k))
            history = case.get("history") if case["category"] == "followup" else None
            started = time.perf_counter()
            try:
                result = engine.ask(case["question"], top_k=top_k, history=history)
                latency = round(time.perf_counter() - started, 2)
                graded = grade_case(case, result.get("answer", ""), result.get("sources", []))
                graded["latency_s"] = latency
                graded["history_used"] = result.get("history_used", 0)
                graded["top_k"] = top_k
            except Exception as exc:  # noqa: BLE001
                latency = round(time.perf_counter() - started, 2)
                graded = grade_case(case, "", [])
                graded["passed"] = False
                graded["latency_s"] = latency
                graded["history_used"] = 0
                graded["top_k"] = top_k
                graded["failure_reasons"] = [f"运行异常：{type(exc).__name__}: {exc}"]
                graded["error"] = repr(exc)
            items.append(graded)
            print(
                f"[{index}/{len(cases)}] {'PASS' if graded['passed'] else 'FAIL'} "
                f"{case['id']} ({case['category']}) {latency:.1f}s "
                f"sources={graded.get('source_names')} reasons={graded.get('failure_reasons')}",
                flush=True,
            )

        finished_at = datetime.now().astimezone().isoformat(timespec="seconds")
        report = {
            "dataset": {
                "name": dataset.get("meta", {}).get("name", ""),
                "version": dataset.get("meta", {}).get("version"),
                "created_at": dataset.get("meta", {}).get("created_at"),
                "path": str(Path(DEFAULT_DATASET).name),
            },
            "run": {
                "started_at": started_at,
                "finished_at": finished_at,
                "llm_model": status.get("llm_model"),
                "embed_model": status.get("embed_model"),
                "sources": status.get("sources", []),
                "total_documents": status.get("total_documents"),
                "top_k": default_top_k,
                "isolated_data_copy": True,
            },
            "summary": summarize(items),
            "cases": items,
        }
        return report
    finally:
        holder.cleanup()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行本地 RAG 知识库基线评测（使用临时数据副本）。")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="评测集 JSON 路径")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="要复制的知识库 data 目录")
    parser.add_argument("--output", type=Path, help="JSON 结果输出路径")
    parser.add_argument("--markdown", type=Path, help="Markdown 摘要输出路径")
    parser.add_argument("--case-id", action="append", default=None, help="只运行指定 id，可重复")
    parser.add_argument("--limit", type=int, default=None, help="只运行前 N 条")
    parser.add_argument("--top-k", type=int, default=None, help="覆盖评测集默认 top_k")
    args = parser.parse_args(argv)

    dataset = load_dataset(args.dataset)
    try:
        report = run_evaluation(
            dataset,
            args.data_dir,
            target_top_k=args.top_k,
            case_ids=args.case_id,
            limit=args.limit,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"评测未运行成功: {exc}", file=sys.stderr)
        return 2

    summary = report["summary"]
    print("\n" + "=" * 60)
    print(f"总计: {summary['passed']}/{summary['total']} | 通过率 {summary['pass_rate']:.1%}")
    print(f"可回答问题答对率: {summary['answer_accuracy']:.1%}")
    print(f"来源正确率: {summary['source_accuracy']:.1%}")
    print(f"拒答率: {summary['refusal_accuracy']:.1%}")
    print(f"寒暄正确率: {summary['smalltalk_accuracy']:.1%}")
    print(f"平均耗时: {summary['avg_latency_s']}s | 中位: {summary['median_latency_s']}s")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON 报告: {args.output}")
    if args.markdown:
        write_markdown(report, args.markdown)
        print(f"Markdown 摘要: {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
