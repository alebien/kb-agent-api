"""回答置信度的定档逻辑：92 / 78 / 62 三档，阈值只从 app.intent 取

放在 service 层而不是 api 层：它是业务判断，将来换传输方式（WebSocket、长轮询）
也要用同一套定档，不能跟着 SSE 走。
"""

from app.intent import ANSWER_CONFIDENCE, STRONG_CITATION_CONFIDENCE
from app.retrieval.bm25 import CitationDict


def answer_confidence(citations: list[CitationDict]) -> int:
    """按检索结果定档：零引用 62、顶部引用够强 92、其余 78

    比的是单条引用的 confidence（贴题程度），不是 score（相对排序，第一名恒为 1.000）。
    零引用恒为 62，低于自动建单线 75，所以「你们竞品是谁」这类必然转人工。
    """
    if not citations:
        return ANSWER_CONFIDENCE["none"]
    if citations[0].get("confidence", 0.0) >= STRONG_CITATION_CONFIDENCE:
        return ANSWER_CONFIDENCE["strong"]
    return ANSWER_CONFIDENCE["weak"]