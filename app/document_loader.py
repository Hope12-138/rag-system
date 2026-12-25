"""文档加载器：支持 PDF / TXT / Markdown 文件解析"""

from __future__ import annotations

from pathlib import Path
import re

import markdown
import pymupdf

from . import config


def load_pdf(file_path: str) -> str:
    """从 PDF 文件提取文本（扫描版 PDF 没有文字层，需要先做 OCR）。"""
    text_parts = []
    with pymupdf.open(file_path) as doc:
        for page in doc:
            text_parts.append(page.get_text())
    return "\n".join(text_parts)


def _read_text(file_path: str) -> str:
    """读取文本，UTF-8（含 BOM）优先，失败时回退 GB18030。"""
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            with open(file_path, "r", encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    raise ValueError("无法识别文本文件编码（请使用 UTF-8 或 GB18030）")


def load_txt(file_path: str) -> str:
    """读取纯文本文件"""
    return _read_text(file_path)


def load_markdown(file_path: str) -> str:
    """读取 Markdown 文件并去除格式标记"""
    md_text = _read_text(file_path)
    html = markdown.markdown(md_text)
    text = re.sub(r"<[^>]+>", "", html)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_document(file_path: str) -> str:
    """根据文件扩展名自动选择解析器"""
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return load_pdf(file_path)
    elif ext == ".txt":
        return load_txt(file_path)
    elif ext in (".md", ".markdown"):
        return load_markdown(file_path)
    else:
        raise ValueError(f"不支持的文件格式: {ext}（支持 PDF/TXT/MD）")


def supported_extensions() -> list:
    return sorted(config.ALLOWED_EXTENSIONS)
