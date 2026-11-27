"""置信度与意图锁：三档只由引用置信度决定、零引用必低于建单线、意图阈值 0.6

这三条对应 PRD 验收第 7、8、9 项里最容易漂的部分：
一旦有人把「按 score 判 strong」写回来，或者把 62 改成 70，这里会先红。
"""

from typing import cast

from app.intent import ANSWER_CONFIDENCE, AUTO_TICKET_CONFIDENCE, INTENT_THRESHOLD
from app.retrieval.bm25 import CitationDict
from app.service.confidence import answer_confidence
from app.service.intent import intent_confidence, looks_like_help


def citation(confidence: float, score: float = 1.0) -> CitationDict:
    """造一条最小可用的引用：只填定档会读的两个字段，其余给占位值"""
    return cast(
        CitationDict,
        {
            "id": "c1",
            "documentId": "d1",
            "knowledgeBaseId": "kb1",
            "name": "n",
            "description": "d",
            "snippet": "s",
            "content": "c",
            "chunkCount": 1,
            "uploadedAt": None,
            "page": 1,
            "score": score,
            "confidence": confidence,
        },
    )


def test_three_tiers():
    assert answer_confidence([]) == ANSWER_CONFIDENCE["none"] == 62
    assert answer_confidence([citation(0.5)]) == ANSWER_CONFIDENCE["strong"] == 92
    assert answer_confidence([citation(0.49)]) == ANSWER_CONFIDENCE["weak"] == 78


def test_strong_line_reads_confidence_not_score():
    """score 满分但 confidence 只有 0.2，必须落 78 档——判 strong 只看贴题程度"""
    assert answer_confidence([citation(0.2, score=1.0)]) == 78


def test_none_tier_falls_below_auto_ticket_line():
    """零引用恒为 62，低于 75，所以「竞品是谁」这类必然自动建单"""
    assert answer_confidence([]) < AUTO_TICKET_CONFIDENCE


def test_intent_threshold():
    assert intent_confidence("我要退货") >= INTENT_THRESHOLD
    assert intent_confidence("你好") < INTENT_THRESHOLD


def test_looks_like_help_blocks_greeting():
    assert looks_like_help("我要投诉") is True
    assert looks_like_help("你好") is False
    assert looks_like_help("？") is False