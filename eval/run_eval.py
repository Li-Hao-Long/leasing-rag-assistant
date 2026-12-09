# -*- coding: utf-8 -*-
"""批量评测：读 questions.jsonl → 逐条问 → 判分 → 出表

⚠️ 结构约定（很重要）：
   模块顶层只放【定义】（常量 + 函数），不放【执行】。
   所有会跑模型、读文件、建库的代码都放进 main()，
   由 `if __name__ == "__main__":` 兜住。
   这样别的文件 `import run_eval` 时，只会拿到函数，不会触发 28 条跑批。
"""
import json, os, sys, time, re
sys.stdout.reconfigure(encoding="utf-8")

# ← 把上一级目录加进模块搜索路径，否则 import 不到 mini_rag_skeleton
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mini_rag_skeleton as m

HERE = os.path.dirname(os.path.abspath(__file__))   # ← 本文件所在目录（eval/）


# ============================== 纯函数区（可安全 import） ==============================

def norm(s):
    """归一化：去掉半角空格、全角空格、换行 —— 把「5 年」和「5年」当成同一个东西"""
    return s.replace(" ", "").replace("\u3000", "").replace("\n", "")


def judge(q, text, tags):
    """三类题三种判法"""
    if q["type"] == "该拒答":
        return "未提及" in text          # ← 答案里出现「未提及」就算拒答成功

    # 该答 / 跨文档：先算关键词命中率
    kws = q["expected"].split("|")       # expected 用 | 分隔多个关键词 → 切成 list
    hit_cnt = sum(1 for k in kws if norm(k) in norm(text))   # ← 两边都归一化再比
    if hit_cnt / len(kws) < 0.5:         # ← hit_cnt 是"个数"，除完才是"率"
        return False

    if q["type"] == "跨文档":
        joined = " ".join(tags)          # tags 是 list，先拼成一个串
        if not all(c in joined for c in q["cite"].split("|")):
            return False                 # 只要缺一个源 → 判错
    return True                          # ← 该答走到这就是对


def check_citation(text, tags):
    """L2：答案里引用的标签，必须真的在 context 里"""
    m_cite = re.search(r"依据[：:](.+)", text, re.S)      # ← 从「依据：」截到结尾，re.S 让 . 能跨行
    if not m_cite:
        return {"has_cite": False, "cited": set(), "hallucinated": set()}
    cited = set(re.findall(r"【([^】]+)】", m_cite.group(1)))   # 抠所有【X·Y】
    return {
        "has_cite": True,
        "cited": cited,
        "hallucinated": cited - set(tags),               # 引用了没给它的条款 = 编造
    }

FACT = re.compile(r"\d+(?:\.\d+)?\s*%|\d+\s*(?:万|亿|元|年|个月|日|个工作日)")

def check_content(answer, docs, question=""):
    facts = FACT.findall(answer)
    q_facts = {norm(f) for f in FACT.findall(question)}      # ← 问题自带的数字
    corpus = norm("".join(d.page_content for d in docs))
    unsupported = [f for f in facts
                   if norm(f) not in corpus and norm(f) not in q_facts]   # ← 双重排除
    return {"facts": facts, "unsupported": unsupported}


def load_rows():
    """读题库：jsonl 一行一个 JSON"""
    rows = []
    with open(os.path.join(HERE, "questions.jsonl"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()          # ← 去掉行尾 \n
            if line:                     # ← 跳过空行
                rows.append(json.loads(line))
    return rows


# ============================== 执行区（只有直接运行才跑） ==============================

def main():
    rows = load_rows()
    vs = m.build_vectorstore(m.split_docs(m.load_docs()))     # 建库/加载

    ok_cnt, t_start = 0, time.perf_counter()
    stat = {"该答": [0, 0], "跨文档": [0, 0], "该拒答": [0, 0]}   # [通过数, 总数]
    hallucinated_total = 0
    no_cite_total = 0
    content_hallu = 0

    for q in rows:
        t0 = time.perf_counter()
        text, tags,docs = m.answer(vs, q["question"])
        cost = time.perf_counter() - t0
        res2 = check_content(text, docs,q["question"])
        if res2["unsupported"]:
            content_hallu += 1
            print(f"      ⚠️ 内容幻觉嫌疑: {res2['unsupported']}")

        # L2 引用校验
        res = check_citation(text, tags)
        if res["hallucinated"]:
            hallucinated_total += 1
            print(f"      ⚠️ 引用幻觉: {res['hallucinated']}")
        if not res["has_cite"] and q["type"] != "该拒答":
            no_cite_total += 1
            print("      ⚠️ 没有写出依据")

        ok = judge(q, text, tags)
        stat[q["type"]][0] += ok
        stat[q["type"]][1] += 1
        ok_cnt += ok

        print(f'{"✅" if ok else "❌"} #{q["id"]:>2} [{q["type"]}] {q["question"]}  ({cost:.2f}s)')
        if not ok:
            print(f'     期望: {q["expected"]}')
            print(f'     实际: {text[:90]}')
            print(f'     命中: {tags}')

    # ↓↓ 汇总必须在循环【外面】，否则每条都打一遍累计值
    print(f'\n总通过 {ok_cnt}/{len(rows)}   总耗时 {time.perf_counter()-t_start:.1f}s')
    for k, (p, n) in stat.items():
        print(f'  {k}: {p}/{n} = {p/n:.0%}')
    print(f"引用幻觉率: {hallucinated_total}/{len(rows)}")
    print(f"缺依据率:   {no_cite_total}/{len(rows)}")
    print(f"内容幻觉率: {content_hallu}/{len(rows)}")


if __name__ == "__main__":
    main()
