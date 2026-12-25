"""应用配置。

模型名、Ollama 地址和数据目录都可以用环境变量覆盖，避免把本机配置写死在代码里。
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_LLM_MODEL = "qwen2.5:3b"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
MAX_TOP_K = 10
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}


def _path_from_env(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


def data_dir() -> Path:
    return _path_from_env("RAG_DATA_DIR", PROJECT_ROOT / "data")


def chroma_dir() -> Path:
    return _path_from_env("RAG_CHROMA_DIR", data_dir() / "chroma_db")


def upload_dir() -> Path:
    return _path_from_env("RAG_UPLOAD_DIR", data_dir() / "uploads")


def llm_model() -> str:
    return os.environ.get("RAG_LLM_MODEL", DEFAULT_LLM_MODEL)


def embed_model() -> str:
    return os.environ.get("RAG_EMBED_MODEL", DEFAULT_EMBED_MODEL)


def ollama_host() -> str:
    # OLLAMA_HOST 是 Ollama 生态里的通用变量，优先使用专用的 RAG_OLLAMA_HOST。
    return os.environ.get("RAG_OLLAMA_HOST") or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST


def web_host() -> str:
    # 默认只监听本机回环地址；需要从局域网访问时显式设置 RAG_WEB_HOST=0.0.0.0。
    return os.environ.get("RAG_WEB_HOST", "127.0.0.1")


def web_port() -> int:
    return int(os.environ.get("RAG_WEB_PORT", "7860"))


def tiktoken_cache_dir() -> Path:
    # 项目自带的 cl100k_base 离线缓存；不要依赖 /tmp（WSL 重启后会清空）。
    return _path_from_env("RAG_TIKTOKEN_CACHE_DIR", PROJECT_ROOT / ".cache" / "tiktoken")


def chat_db_path() -> Path:
    return _path_from_env("RAG_CHAT_DB", data_dir() / "chat_history.sqlite3")


def max_history_messages() -> int:
    # 送给模型的最近消息条数（user + assistant 各算一条）。
    return int(os.environ.get("RAG_MAX_HISTORY_MESSAGES", "6"))


def max_history_chars() -> int:
    return int(os.environ.get("RAG_MAX_HISTORY_CHARS", "2000"))


def chunk_size() -> int:
    return int(os.environ.get("RAG_CHUNK_SIZE", "500"))


def chunk_overlap() -> int:
    return int(os.environ.get("RAG_CHUNK_OVERLAP", "50"))
