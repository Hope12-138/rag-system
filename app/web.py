"""Gradio Web 界面"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import gradio as gr
from app import config
from app.rag_engine import RAGEngine

engine = RAGEngine()


def upload_files(files):
    """处理文件上传"""
    if not files:
        return "请选择文件", update_status()

    results = []
    for f in files:
        # Gradio 4+ 默认返回带 .name 的 NamedString / 文件对象；这里兼容纯字符串。
        file_path = getattr(f, "name", f)
        result = engine.upload_document(str(file_path))
        if result["success"]:
            results.append(f"✓ {result['filename']}: {result['total_chunks']} 块")
        else:
            results.append(f"✗ {result.get('filename') or Path(str(file_path)).name}: {result['error']}")
    return "\n".join(results), update_status()


def ask_question(question, top_k, history=None):
    """处理用户提问；history 为 Gradio 页面状态中保存的最近对话消息。"""
    history = list(history or [])
    if not (question or "").strip():
        return "请输入问题", "", history

    try:
        result = engine.ask(question, top_k=int(top_k), history=history)
    except Exception as exc:  # noqa: BLE001 - 在界面上显示可读错误，而不是让回调整个崩溃
        return f"生成失败：{exc}", "", history

    source_text = ""
    if result["sources"]:
        lines = ["**参考来源:**"]
        for i, s in enumerate(result["sources"]):
            lines.append(f"[{i+1}] {s['source']} (相关度: {s['relevance']})\n> {s['snippet']}")
        source_text = "\n\n".join(lines)

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": result["answer"]})
    return result["answer"], source_text, history


def clear_chat():
    """开始新对话：清空页面上的对话历史和显示内容。"""
    return "", "", [], ""


def update_status():
    """更新状态显示"""
    status = engine.get_status()
    health = status.get("health", {})
    lines = [
        f"文档块总数: **{status['total_documents']}**",
        f"LLM 模型: `{status['llm_model']}`",
        f"Embedding: `{status['embed_model']}`",
        f"模型状态: {'✅ 已就绪' if status.get('ready') else '⚠️ ' + (health.get('error') or '不可用')}",
    ]
    if status["sources"]:
        lines.append("\n已入库文件:")
        for s in status["sources"]:
            lines.append(f"- {s}")
    return "\n".join(lines)


def clear_kb():
    """清空知识库"""
    try:
        engine.clear()
    except Exception as exc:  # noqa: BLE001
        return f"清空失败：{exc}", update_status()
    return "知识库已清空", update_status()


def create_ui():
    with gr.Blocks(title="本地知识库问答系统") as app:
        gr.Markdown("# 本地知识库问答系统 (RAG)")
        gr.Markdown("基于 Ollama + Qwen + Chroma，全程离线运行")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 知识库管理")
                file_input = gr.File(
                    label="上传文档 (PDF/TXT/MD)",
                    file_count="multiple",
                    file_types=[".pdf", ".txt", ".md"],
                )
                upload_btn = gr.Button("上传到知识库", variant="primary")
                upload_output = gr.Textbox(label="上传结果", lines=5)
                clear_btn = gr.Button("清空知识库", variant="stop")
                status_display = gr.Markdown(label="知识库状态")

            with gr.Column(scale=2):
                gr.Markdown("### 问答")
                question_input = gr.Textbox(
                    label="你的问题",
                    placeholder="输入问题，基于知识库内容回答...",
                    lines=2,
                )
                top_k_slider = gr.Slider(
                    minimum=1, maximum=10, value=3, step=1,
                    label="检索文档块数量 (Top-K)",
                )
                ask_btn = gr.Button("提问", variant="primary")
                new_chat_btn = gr.Button("新对话（清空上下文）")
                answer_output = gr.Textbox(label="回答", lines=8)
                sources_output = gr.Markdown(label="参考来源")
                chat_state = gr.State([])

        upload_btn.click(fn=upload_files, inputs=[file_input], outputs=[upload_output, status_display])
        ask_btn.click(
            fn=ask_question,
            inputs=[question_input, top_k_slider, chat_state],
            outputs=[answer_output, sources_output, chat_state],
        )
        new_chat_btn.click(
            fn=clear_chat,
            outputs=[question_input, answer_output, chat_state, sources_output],
        )
        clear_btn.click(fn=clear_kb, outputs=[upload_output, status_display])

        app.load(fn=lambda: update_status(), outputs=[status_display])

    return app


if __name__ == "__main__":
    demo = create_ui()
    demo.launch(
        server_name=config.web_host(),
        server_port=config.web_port(),
        share=False,
        theme=gr.themes.Soft(),
    )
