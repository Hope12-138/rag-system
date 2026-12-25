"""Flask Web 应用：基于设计文件的 RAG 知识库问答界面。"""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from werkzeug.exceptions import HTTPException

from app import config
from app.conversation_store import ConversationStore
from app.rag_engine import RAGEngine


def _json_error(message: str, status: int = 400):
    return jsonify({"success": False, "error": message, "answer": "", "sources": []}), status


def _original_filename(raw: str | None) -> str:
    """只保留文件名本身，不信任浏览器传来的路径；不使用 secure_filename，以免吞掉中文。"""
    name = (raw or "").replace("\\", "/").split("/")[-1].replace("\x00", "").strip()
    if name in ("", ".", ".."):
        return ""
    if len(name) > 255:
        suffix = Path(name).suffix
        name = Path(name).stem[: 255 - len(suffix)] + suffix
    return name


def create_app(engine=None, upload_dir=None, conversation_store=None) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(Path(__file__).parent / "templates"),
        static_folder=str(Path(__file__).parent / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024
    app.config["UPLOAD_DIR"] = Path(upload_dir) if upload_dir is not None else config.upload_dir()
    app.config["UPLOAD_DIR"].mkdir(parents=True, exist_ok=True)
    app.json.ensure_ascii = False
    app.extensions["rag_engine"] = engine if engine is not None else RAGEngine()
    app.extensions["conversation_store"] = (
        conversation_store if conversation_store is not None else ConversationStore()
    )
    app.extensions["chat_lock"] = threading.RLock()

    def get_engine():
        return app.extensions["rag_engine"]

    def get_store():
        return app.extensions["conversation_store"]

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/status", methods=["GET"])
    def api_status():
        try:
            return jsonify(get_engine().get_status())
        except Exception as exc:  # noqa: BLE001 - API 层必须始终返回 JSON
            app.logger.exception("获取知识库状态失败")
            return _json_error(f"获取状态失败：{exc}", 500)

    @app.route("/api/upload", methods=["POST"])
    def api_upload():
        files = request.files.getlist("files")
        if not files:
            return jsonify({"results": [], "error": "没有文件"}), 400

        results = []
        for f in files:
            original_name = _original_filename(f.filename)
            if not original_name:
                continue
            ext = Path(original_name).suffix.lower()
            if ext not in config.ALLOWED_EXTENSIONS:
                results.append(
                    {
                        "success": False,
                        "filename": original_name,
                        "error": "不支持的文件格式（支持 PDF/TXT/MD）",
                    }
                )
                continue

            # 磁盘文件名用随机的 ASCII 名，原始文件名（包括中文）只作为展示元数据。
            stored_path = Path(app.config["UPLOAD_DIR"]) / f"{uuid.uuid4().hex}{ext}"
            try:
                f.save(str(stored_path))
            except Exception as exc:  # noqa: BLE001
                app.logger.exception("保存上传文件失败")
                results.append({"success": False, "filename": original_name, "error": f"保存文件失败：{exc}"})
                continue

            try:
                result = get_engine().upload_document(str(stored_path), source=original_name)
            except Exception as exc:  # noqa: BLE001
                app.logger.exception("处理上传文件失败")
                result = {"success": False, "filename": original_name, "error": str(exc)}

            if not result.get("success"):
                # 入库失败的临时文件没有保留价值，避免 uploads 目录堆积孤儿文件。
                try:
                    stored_path.unlink(missing_ok=True)
                except OSError:
                    pass
            results.append(result)

        if not results:
            return jsonify({"results": [], "error": "没有有效的上传文件"}), 400
        return jsonify({"results": results})

    @app.route("/api/ask", methods=["POST"])
    def api_ask():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _json_error("请求体必须是 JSON 对象")

        question = data.get("question", "")
        if not isinstance(question, str):
            return _json_error("question 必须是字符串")
        question = question.strip()
        if not question:
            return jsonify({"answer": "请输入问题", "sources": []})

        raw_top_k = data.get("top_k", 3)
        if isinstance(raw_top_k, bool):
            return _json_error(f"top_k 必须是 1 到 {config.MAX_TOP_K} 的整数")
        if isinstance(raw_top_k, float) and not raw_top_k.is_integer():
            return _json_error(f"top_k 必须是 1 到 {config.MAX_TOP_K} 的整数")
        try:
            top_k = int(raw_top_k)
        except (TypeError, ValueError):
            return _json_error(f"top_k 必须是 1 到 {config.MAX_TOP_K} 的整数")
        if not 1 <= top_k <= config.MAX_TOP_K:
            return _json_error(f"top_k 必须是 1 到 {config.MAX_TOP_K} 的整数")

        raw_conversation_id = data.get("conversation_id")
        if raw_conversation_id in (None, ""):
            conversation_id = None
        elif not isinstance(raw_conversation_id, str) or len(raw_conversation_id) > 128:
            return _json_error("conversation_id 不合法")
        else:
            conversation_id = raw_conversation_id.strip() or None

        store = get_store()
        with app.extensions["chat_lock"]:
            history = []
            if conversation_id is not None:
                if store.get_conversation(conversation_id) is None:
                    return _json_error("会话不存在，请开始新对话", 404)
                history = store.get_messages(conversation_id)

            try:
                result = get_engine().ask(question, top_k=top_k, history=history)
            except ValueError as exc:
                return _json_error(str(exc))
            except Exception as exc:  # noqa: BLE001 - 包括 Ollama 未启动、模型不存在等
                app.logger.exception("生成回答失败")
                return _json_error(f"生成回答失败：{exc}", 502)

            try:
                conversation_id = store.add_exchange(
                    conversation_id,
                    question,
                    result["answer"],
                    result.get("sources", []),
                )
            except KeyError:
                return _json_error("会话不存在，请开始新对话", 404)
            except Exception as exc:  # noqa: BLE001
                app.logger.exception("保存会话失败")
                return _json_error(f"保存会话失败：{exc}", 500)

        result["conversation_id"] = conversation_id
        return jsonify(result)

    @app.route("/api/ask/stream", methods=["POST"])
    def api_ask_stream():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _json_error("请求体必须是 JSON 对象")

        question = data.get("question", "")
        if not isinstance(question, str):
            return _json_error("question 必须是字符串")
        question = question.strip()
        if not question:
            return jsonify({"answer": "请输入问题", "sources": []})

        raw_top_k = data.get("top_k", 3)
        if isinstance(raw_top_k, bool):
            return _json_error(f"top_k 必须是 1 到 {config.MAX_TOP_K} 的整数")
        if isinstance(raw_top_k, float) and not raw_top_k.is_integer():
            return _json_error(f"top_k 必须是 1 到 {config.MAX_TOP_K} 的整数")
        try:
            top_k = int(raw_top_k)
        except (TypeError, ValueError):
            return _json_error(f"top_k 必须是 1 到 {config.MAX_TOP_K} 的整数")
        if not 1 <= top_k <= config.MAX_TOP_K:
            return _json_error(f"top_k 必须是 1 到 {config.MAX_TOP_K} 的整数")

        raw_conversation_id = data.get("conversation_id")
        if raw_conversation_id in (None, ""):
            conversation_id = None
        elif not isinstance(raw_conversation_id, str) or len(raw_conversation_id) > 128:
            return _json_error("conversation_id 不合法")
        else:
            conversation_id = raw_conversation_id.strip() or None

        store = get_store()

        def sse(payload):
            return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"

        def generate():
            final = None
            with app.extensions["chat_lock"]:
                history = []
                if conversation_id is not None:
                    if store.get_conversation(conversation_id) is None:
                        yield sse({"type": "error", "error": "会话不存在，请开始新对话", "status": 404})
                        return
                    history = store.get_messages(conversation_id)

                try:
                    for event in get_engine().ask_stream(question, top_k=top_k, history=history):
                        if event.get("type") == "done":
                            final = event
                        else:
                            yield sse(event)
                except ValueError as exc:
                    yield sse({"type": "error", "error": str(exc)})
                    return
                except Exception as exc:  # noqa: BLE001 - 流式响应中通过事件返回错误
                    app.logger.exception("流式生成回答失败")
                    yield sse({"type": "error", "error": f"生成回答失败：{exc}"})
                    return

                if final is None:
                    yield sse({"type": "error", "error": "没有生成回答"})
                    return

                try:
                    new_conversation_id = store.add_exchange(
                        conversation_id,
                        question,
                        final.get("answer", ""),
                        final.get("sources", []),
                    )
                except KeyError:
                    yield sse({"type": "error", "error": "会话不存在，请开始新对话"})
                    return
                except Exception as exc:  # noqa: BLE001
                    app.logger.exception("保存会话失败")
                    yield sse({"type": "error", "error": f"保存会话失败：{exc}"})
                    return

                yield sse(
                    {
                        "type": "done",
                        "answer": final.get("answer", ""),
                        "sources": final.get("sources", []),
                        "history_used": final.get("history_used", 0),
                        "conversation_id": new_conversation_id,
                    }
                )

        return Response(
            stream_with_context(generate()),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.route("/api/conversations", methods=["GET"])
    def api_conversations():
        try:
            return jsonify({"conversations": get_store().list_conversations()})
        except Exception as exc:  # noqa: BLE001
            app.logger.exception("获取会话列表失败")
            return _json_error(f"获取会话列表失败：{exc}", 500)

    @app.route("/api/conversations/<conversation_id>", methods=["GET"])
    def api_conversation_detail(conversation_id):
        try:
            conversation = get_store().get_conversation(conversation_id)
            if conversation is None:
                return _json_error("会话不存在", 404)
            messages = get_store().get_messages(conversation_id)
            conversation["message_count"] = len(messages)
            return jsonify({"conversation": conversation, "messages": messages})
        except Exception as exc:  # noqa: BLE001
            app.logger.exception("获取会话失败")
            return _json_error(f"获取会话失败：{exc}", 500)

    @app.route("/api/conversations/<conversation_id>", methods=["DELETE"])
    def api_delete_conversation(conversation_id):
        try:
            if not get_store().delete_conversation(conversation_id):
                return _json_error("会话不存在", 404)
            return jsonify({"success": True})
        except Exception as exc:  # noqa: BLE001
            app.logger.exception("删除会话失败")
            return _json_error(f"删除会话失败：{exc}", 500)

    @app.route("/api/clear", methods=["POST"])
    def api_clear():
        try:
            get_engine().clear()
        except Exception as exc:  # noqa: BLE001
            app.logger.exception("清空知识库失败")
            return _json_error(f"清空知识库失败：{exc}", 500)
        return jsonify({"success": True, "message": "知识库已清空"})

    @app.route("/api/documents/delete", methods=["POST"])
    def api_delete_document():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _json_error("请求体必须是 JSON 对象")
        source = data.get("source")
        if not isinstance(source, str) or not source.strip():
            return _json_error("source 必须是非空字符串")
        try:
            removed = get_engine().delete_document(source.strip())
        except Exception as exc:  # noqa: BLE001
            app.logger.exception("删除文档失败")
            return _json_error(f"删除文档失败：{exc}", 500)
        return jsonify({"success": True, "removed": removed})

    @app.errorhandler(413)
    def too_large(_err):
        limit_mb = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
        return _json_error(f"上传内容过大（单次请求最大 {limit_mb} MB）", 413)

    @app.errorhandler(Exception)
    def handle_unexpected(err):
        if isinstance(err, HTTPException):
            if request.path.startswith("/api/"):
                return _json_error(err.description or err.name, err.code or 500)
            return err
        app.logger.exception("未处理的服务器错误")
        if request.path.startswith("/api/"):
            return _json_error(f"服务器内部错误：{err}", 500)
        return "服务器内部错误", 500

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host=config.web_host(), port=config.web_port(), debug=False)
