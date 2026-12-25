#!/bin/bash
# RAG 系统启动脚本

set -u
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

if [ ! -f "$SCRIPT_DIR/venv/bin/activate" ]; then
    echo "未找到虚拟环境: $SCRIPT_DIR/venv"
    echo "请先执行: python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt"
    exit 1
fi

# 激活虚拟环境
source "$SCRIPT_DIR/venv/bin/activate"

# 确保 Ollama 服务运行（默认本机地址）
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    if command -v ollama > /dev/null 2>&1; then
        echo "启动 Ollama 服务..."
        nohup ollama serve > "$SCRIPT_DIR/ollama.log" 2>&1 &
        for i in $(seq 1 20); do
            if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
                break
            fi
            sleep 0.5
        done
    else
        echo "警告: 未找到 ollama 命令，问答前请先启动 Ollama 服务。"
    fi
fi

MODE="${1:-flask}"

case "$MODE" in
    cli)
        echo "启动命令行模式..."
        python -m app.cli
        ;;
    flask)
        echo "启动 Flask Web 模式..."
        echo "访问地址: http://localhost:${RAG_WEB_PORT:-7860}"
        python -m app.flask_app
        ;;
    web|gradio)
        echo "启动 Gradio Web 模式..."
        echo "访问地址: http://localhost:${RAG_WEB_PORT:-7860}"
        python -m app.web
        ;;
    *)
        echo "用法: ./run.sh [flask|gradio|web|cli]"
        echo "  flask   - Flask Web 界面（默认）"
        echo "  gradio  - Gradio Web 界面（web 为别名）"
        echo "  cli     - 命令行交互模式"
        exit 1
        ;;
esac
