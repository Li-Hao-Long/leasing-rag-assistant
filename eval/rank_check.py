# -*- coding: utf-8 -*-
"""
检索排名诊断：看"该命中的块"在 top-k 里排第几。

用法（在 eval 目录下）：
    python rank_check.py

结论读法：
    排名 1~3   → 不是召回问题，去查尺子 / prompt
    排名 4~15  → 粗召回能捞到，只是排太后 → rerank 有用
    排名 20 外 → rerank 白搭，是切分 / embedding 的问题
"""

import sys, os

sys.stdout.reconfigure(encoding="utf-8")

# ← 本脚本和 mini_rag_skeleton.py 在同一个目录（eval/），所以直接能 import
import mini_rag_skeleton as m

# 一个块在库里怎么被唯一定位：文件名·条号（或章节名）
def label(doc):
    meta = doc.metadata
    return f'{meta["source"]}·{meta.get("clause") or meta.get("section")}'


def check(question, targets, k=20):
    """打印 top-k 全部候选，并标出目标块排第几"""
    hits = vs.similarity_search_with_score(question, k=k)   # ← 多返回一个距离

    print("=" * 78)
    print("问：", question)
    print(f"目标块：{targets}")
    print("-" * 78)

    for rank, (doc, dist) in enumerate(hits, 1):
        # dist 是【距离】，cosine 距离 = 1 - 相似度 → 越小越像
        mark = "  ★目标" if label(doc) in targets else ""
        print(f"  {rank:>2}. dist={dist:.4f}  {label(doc)}{mark}")

    print("-" * 78)
    for t in targets:
        # next(生成器, 默认值)：取第一个满足条件的排名；找不到就返回 None
        pos = next((i for i, (doc, _) in enumerate(hits, 1) if label(doc) == t), None)
        if pos is None:
            print(f"  ✗ {t} → 20 名以外（没召回到）")
        else:
            zone = "1~3 内，不是召回问题" if pos <= 3 else ("4~15，rerank 有靶子" if pos <= 15 else "16~20，勉强")
            print(f"  ✓ {t} → 排名 {pos}（{zone}）")
    print()


# 建库：目录已存在时只加载，不会重新 embedding
vs = m.build_vectorstore(m.split_docs(m.load_docs()))
print(f"库里有 {vs._collection.count()} 条\n")

# ==== 要诊断的题写在这里，可以加多条 ====
CASES = [
    ("客户已经逾期 20 天了，现在该走哪一步、说什么？",
     ["03_催收话术规范.md·三、逾期 8 至 30 日：协商阶段",
      "01_融资租赁业务管理制度.md·第四条"]),
]

for q, ts in CASES:
    check(q, ts, k=20)
