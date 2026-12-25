"""命令行交互界面"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from app import config
from app.document_loader import supported_extensions
from app.rag_engine import RAGEngine


def print_banner():
    print("=" * 50)
    print("  本地知识库问答系统 (RAG)")
    print(f"  模型: Ollama + {config.llm_model()}")
    print("=" * 50)
    print()


def print_help():
    print("可用命令:")
    print("  upload <文件路径>  上传文档到知识库 (PDF/TXT/MD)")
    print("  ask <问题>         向知识库提问")
    print("  status             查看知识库状态")
    print("  new                开始新对话（清空当前对话记忆）")
    print("  delete <来源名>    按来源文件名删除文档的向量块")
    print("  clear              清空知识库")
    print("  help               显示帮助")
    print("  exit               退出")
    print()


def handle_upload(engine: RAGEngine, file_path: str):
    if not Path(file_path).exists():
        print(f"错误: 文件不存在 - {file_path}")
        return
    ext = Path(file_path).suffix.lower()
    if ext not in supported_extensions():
        print(f"错误: 不支持的格式 {ext}，支持 {', '.join(supported_extensions())}")
        return
    print(f"正在处理: {file_path} ...")
    result = engine.upload_document(file_path)
    if result["success"]:
        print(f"✓ 成功: {result['filename']} -> {result['total_chunks']} 个文本块")
        if result.get("replaced_chunks"):
            print(f"  已替换旧文本块: {result['replaced_chunks']}")
        print(f"  知识库总量: {result['total_in_db']} 块")
    else:
        print(f"✗ 失败: {result['error']}")
    print()


def handle_ask(engine: RAGEngine, question: str, history: list[dict]):
    if not question:
        print("请输入问题")
        return
    print(f"问: {question}")
    print("-" * 40)
    try:
        result = engine.ask(question, history=history)
    except Exception as exc:  # noqa: BLE001
        print(f"✗ 失败: {exc}\n")
        return
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": result["answer"]})
    print(f"答: {result['answer']}")
    if result["sources"]:
        print("\n参考来源:")
        for i, s in enumerate(result["sources"]):
            print(f"  [{i+1}] {s['source']} (相关度: {s['relevance']})")
    print()


def handle_status(engine: RAGEngine):
    status = engine.get_status()
    health = status.get("health", {})
    print(f"文档块总数: {status['total_documents']}")
    print(f"LLM 模型:   {status['llm_model']}")
    print(f"Embedding:  {status['embed_model']}")
    print(f"模型状态:   {'已就绪' if status.get('ready') else (health.get('error') or '不可用')}")
    if status["sources"]:
        print("已入库文件:")
        for s in status["sources"]:
            print(f"  - {s}")
    else:
        print("知识库为空")
    print()


def main():
    print_banner()
    engine = RAGEngine()
    history: list[dict] = []
    print("系统就绪。输入 help 查看命令。\n")

    while True:
        try:
            user_input = input("rag> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见!")
            break

        if not user_input:
            continue

        parts = user_input.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        if cmd == "exit":
            print("再见!")
            break
        elif cmd == "help":
            print_help()
        elif cmd == "upload":
            handle_upload(engine, arg)
        elif cmd == "ask":
            handle_ask(engine, arg, history)
        elif cmd == "status":
            handle_status(engine)
        elif cmd == "new":
            history.clear()
            print("已开始新对话（当前对话记忆已清空）\n")
        elif cmd == "delete":
            if not arg:
                print("请输入要删除的来源文件名\n")
            else:
                count = engine.delete_document(arg)
                print(f"已删除 {count} 个文本块\n")
        elif cmd == "clear":
            try:
                engine.clear()
                print("知识库已清空\n")
            except Exception as exc:  # noqa: BLE001
                print(f"清空失败: {exc}\n")
        else:
            print(f"未知命令: {cmd}，输入 help 查看帮助\n")


if __name__ == "__main__":
    main()
