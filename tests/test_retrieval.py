"""检索层锁：顺序稳定性、条数受 top_k 约束、零命中不凑数

这几个断言锁的是「现在的行为」，包括已知的口径冲突（事件里写 top_k=5、实际按 3 跑）。
将来要改口径，必须先改这里，改的人就绕不过去。
"""

from app.retrieval.bm25 import DEFAULT_TOP_K, search

# 命中稳定、有 3 条引用的一条查询
QUERY = "发票怎么换开"


def test_search_order_is_stable():
    """同一 query 连跑两次，块 id 顺序必须完全一致（全序键：分数 → 页码 → 块 id）"""
    first = [item["id"] for item in search(QUERY)]
    second = [item["id"] for item in search(QUERY)]
    assert first == second


def test_search_respects_top_k_and_sort():
    hits = search(QUERY)
    assert 0 < len(hits) <= DEFAULT_TOP_K
    scores = [hit["score"] for hit in hits]
    # 分数降序；同分时按 page 升序，这级少了会让同分块在两次查询里抖
    assert scores == sorted(scores, reverse=True)
    for prev, cur in zip(hits, hits[1:], strict=False):
        if prev["score"] == cur["score"]:
            assert prev["page"] <= cur["page"]


def test_zero_hit_returns_empty():
    """语料里完全没有的主题，宁可零命中，也不许拿最高分凑一条"""
    assert search("你们竞品是谁") == []