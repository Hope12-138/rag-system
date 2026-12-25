"""寒暄、致谢、告别和能力询问的本地固定回复。

这些输入不需要检索知识库。直接回答可以避免把不相关的资料片段塞给模型。
"""

from __future__ import annotations

import re
import unicodedata

GREETING_REPLY = "你好！我是本地知识库问答助手。你可以直接提问，我会根据已上传的资料回答，并标注参考来源。"
THANKS_REPLY = "不客气！如果还有问题，欢迎继续问我。"
FAREWELL_REPLY = "再见！有需要随时回来。"
HELP_REPLY = "我是本地知识库问答助手，可以基于你上传的 PDF、TXT 和 Markdown 资料回答问题。直接输入问题即可；点击回答可以查看对应的参考来源。"
_SMALLTALK_REPLIES = {GREETING_REPLY, THANKS_REPLY, FAREWELL_REPLY, HELP_REPLY}

_GREETING_RE = re.compile(
    r"^(?:你好吗|你好|您好|嗨|哈喽|早上好|上午好|中午好|下午好|晚上好|早安|早|在吗|在不在"
    r"|hithere|hellothere|goodmorning|goodafternoon|goodevening|howareyou|hello|hi|hey)"
    r"[呀啊哦哈嘛呢吗]*$"
)
_THANKS_RE = re.compile(
    r"^(?:非常感谢|十分感谢|谢谢|感谢|多谢|thanksalot|manythanks|thankyou|thanks|thx)"
    r"[啦呀啊哦了哈你您]*$"
)
_FAREWELL_RE = re.compile(
    r"^(?:再见|拜拜|回头见|seeyoulater|byebye|goodbye|seeyou|bye)[啦呀啊哦了哈]*$"
)
_HELP_PHRASES = {
    "你是谁",
    "你叫什么",
    "你叫什么名字",
    "你能做什么",
    "你会做什么",
    "你能干什么",
    "你可以做什么",
    "你会什么",
    "你能帮我什么",
    "介绍一下你自己",
    "介绍你自己",
    "怎么用",
    "使用说明",
    "帮助",
    "help",
    "功能",
}


def normalize(text: str) -> str:
    """去掉空白、标点和表情，只保留字母、数字和汉字，用于整句匹配。"""
    text = unicodedata.normalize("NFKC", text or "").lower()
    return "".join(ch for ch in text if ch.isalnum())


def smalltalk_reply(text: str) -> str | None:
    """整句是寒暄/致谢/告别/能力询问时返回固定回复，否则返回 None。"""
    normalized = normalize(text)
    if not normalized:
        return None
    if normalized in _HELP_PHRASES:
        return HELP_REPLY
    if _GREETING_RE.fullmatch(normalized):
        return GREETING_REPLY
    if _THANKS_RE.fullmatch(normalized):
        return THANKS_REPLY
    if _FAREWELL_RE.fullmatch(normalized):
        return FAREWELL_REPLY
    return None


def is_smalltalk_reply(text: str) -> bool:
    """判断一条助手消息是否是我们返回的固定寒暄回复。"""
    return (text or "").strip() in _SMALLTALK_REPLIES
