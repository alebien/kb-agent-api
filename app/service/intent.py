"""意图判定规则：把「这句话是不是在问订单 / 要建单」算成 0–1 分，并判断值不值得转人工

阈值与词表仍在 app.intent（那个文件只放常量），这里只放实现。
分开的理由：调阈值的人只该改一处数字，写规则的人只该动这里。
"""

from app.intent import (
    ACTION_WORDS,
    INTENT_ACTION_HIT,
    INTENT_ORDER_HIT,
    INTENT_TOPIC_HIT,
    INTENT_TOPIC_MAX,
    MIN_HELP_LENGTH,
    QUESTION_WORDS,
    TOPIC_WORDS,
)
from app.tools.order import find_order_no


def looks_like_help(prompt: str) -> bool:
    """判断这句话值不值得转人工：有疑问特征或售后动作词才算求助，纯寒暄不算"""
    text = prompt.strip()
    # 太短的先挡：问候语几乎都落在 2-3 字
    if len(text) < MIN_HELP_LENGTH:
        return False
    # 带问号的最直接，中英文都算
    if "?" in text or "？" in text:
        return True
    # 「能退吗」「要投诉」这类动作词本身就是求助信号
    if any(word in text for word in ACTION_WORDS):
        return True
    # 词表兜底：中文常见疑问词，覆盖不带问号的问句
    return any(word in text for word in QUESTION_WORDS)


def intent_confidence(prompt: str) -> float:
    """返回 0–1 的意图置信度：问订单/要建单偏高，闲聊偏低"""
    score = 0.0
    # 订单号是唯一强信号，命中即基本过线，不必再靠词表凑
    if find_order_no(prompt) is not None:
        score += INTENT_ORDER_HIT
    # any() 只看是否命中任意一个动作词，命中一次就够，不按次数累加
    if any(word in prompt for word in ACTION_WORDS):
        score += INTENT_ACTION_HIT
    # 话题词按个数累加但封顶，光堆「订单物流快递」也到不了 0.6
    topic_hits = sum(1 for word in TOPIC_WORDS if word in prompt)
    score += min(INTENT_TOPIC_MAX, topic_hits * INTENT_TOPIC_HIT)
    # 收口：不让浮点尾巴上屏，也保证不超过 1.0
    return min(1.0, round(score, 2))