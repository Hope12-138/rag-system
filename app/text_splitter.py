"""文本分块器：优先使用 tiktoken cl100k_base，离线缺缓存时降级为字符近似分块。"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import tiktoken

from . import config

# tiktoken 的缓存文件名是编码 URL 的 SHA1；文件本身的 SHA-256 也要匹配。
CL100K_CACHE_KEY = "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"
CL100K_EXPECTED_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"


def _cache_has_valid_cl100k(directory: Path) -> bool:
    path = directory / CL100K_CACHE_KEY
    if not path.is_file():
        return False
    try:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest() == CL100K_EXPECTED_SHA256
    except OSError:
        return False


def _load_encoder():
    """只从本地缓存加载编码，避免 tiktoken 在无网络时无超时地下载。"""
    candidates: list[Path] = []
    env_dir = os.environ.get("TIKTOKEN_CACHE_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(config.tiktoken_cache_dir())

    for directory in candidates:
        if _cache_has_valid_cl100k(directory):
            os.environ["TIKTOKEN_CACHE_DIR"] = str(directory)
            try:
                return tiktoken.get_encoding("cl100k_base")
            except Exception:
                return None
    return None


class TextSplitter:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须大于 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap 必须大于等于 0 且小于 chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoder = _load_encoder()
        # 没有 tiktoken 缓存时不联网、不阻塞，退化为按字符近似 token 分块。
        self.uses_fallback = self.encoder is None

    def _split_by_tokens(self, text: str) -> list[str]:
        tokens = self.encoder.encode(text)
        chunks = []
        if len(tokens) <= self.chunk_size:
            chunks.append(self.encoder.decode(tokens))
            return chunks

        start = 0
        while start < len(tokens):
            end = start + self.chunk_size
            chunk_tokens = tokens[start:end]
            chunk = self.encoder.decode(chunk_tokens)
            chunks.append(chunk)
            if end >= len(tokens):
                break
            start = end - self.chunk_overlap
        return chunks

    def _split_by_chars(self, text: str) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunks.append(text[start:end])
            if end >= len(text):
                break
            start = end - self.chunk_overlap
        return chunks

    def split(self, text: str) -> list[str]:
        """将文本切分为重叠的块。"""
        if self.encoder is not None:
            return self._split_by_tokens(text)
        return self._split_by_chars(text)

    def split_with_metadata(self, text: str, source: str = "") -> list[dict]:
        """切分文本并附带元数据"""
        chunks = self.split(text)
        return [
            {"content": chunk, "source": source, "chunk_index": i}
            for i, chunk in enumerate(chunks)
        ]
