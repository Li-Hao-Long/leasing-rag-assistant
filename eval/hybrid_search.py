from rank_bm25 import BM25Okapi


def build_bm25(chunks):                                # ← 建索引：输入 60/42 块，返回 (块列表, 索引)
    tokenized = [list(c.page_content) for c in chunks] # ← 把每块正文拆成"字"列表（中文最省事的切法）
    bm25 = BM25Okapi(tokenized)                        # ← 用全部块建索引，统计每个字的出现频率等（离线一次）
    return chunks, bm25                                # ← 打包返回：索引只认下标，得同时记住下标对应的块

def bm25_search(index, question, k=20):                # ← 检索：输入索引 + 问题，返回最多 k 块
    chunks, bm25 = index                               # ← 拆回 块列表 / 索引
    scores = bm25.get_scores(list(question))           # ← 问题也按字切，返回每块的分数（下标 = chunks 顺序）
    top = scores.argsort()[::-1][:k]                   # ← argsort 给升序下标，[::-1] 倒成降序，[:k] 取前 k
    return [chunks[i] for i in top if scores[i] > 0]   # ← 用下标捞回块；0 分 = 一个字都没中，扔掉

def rrf(rank_lists, k=60):                             # ← 融合：输入 [向量结果, BM25结果]，按名次合并
    score, doc_of = {}, {}                             # ← score: 标签→总分；doc_of: 标签→块
    for lst in rank_lists:                             # ← 两条路各走一遍
        for rank, doc in enumerate(lst, 1):            # ← enumerate(列表, 1)：同时拿到名次 rank（从 1 起）和块
            label = f'{doc.metadata.get("source")}·{doc.metadata.get("clause") or doc.metadata.get("section") or "未知"}'
                                                       # ← 拼唯一标签（和引用标签同一套写法，42 块实测无重复）
            doc_of[label] = doc                        # ← 记下标签→块
            score[label] = score.get(label, 0) + 1 / (k + rank)   # ← 没出现过默认 0，再加 1/(60+名次)；两条路都中加两次
    order = sorted(score, key=score.get, reverse=True) # ← 按总分降序排标签（key=score.get：用分数当排序依据）
    return [doc_of[label] for label in order]          # ← 标签换回块，返回融合后的有序列表