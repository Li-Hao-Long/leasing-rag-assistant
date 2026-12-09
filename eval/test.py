# -*- coding: utf-8 -*-
"""校验器单元测试 —— 不跑模型、不建库，纯函数验证

运行：  python test.py
任一断言失败会抛 AssertionError 并停下；全通过会打印 8 行 ✅ + 一句总账。
"""
from langchain_core.documents import Document

# ← import 集中放顶部，且只 import 函数（run_eval 的执行代码收在 main() 里，不会被触发）
from run_eval import check_citation, check_content

TAGS = ["01_融资租赁业务管理制度.md·第一条"]        # 假装这次检索只给了这一个块
FAKE_DOCS = [Document(page_content="保证金比例为合同金额的 15%，手续费按合同金额的 2% 一次性收取。")]

# ============================== L2 引用校验 ==============================

r = check_citation("答：保证金 10%。依据：【09_不存在.md·第八条】", TAGS)
assert r["hallucinated"] == {"09_不存在.md·第八条"}, r
print("场景1 编造引用     → 抓到了 ✅", r["hallucinated"])

r = check_citation("答：保证金 10%。依据：【01_融资租赁业务管理制度.md·第一条】", TAGS)
assert r["hallucinated"] == set(), r
print("场景2 正常引用     → 没误报 ✅")

r = check_citation("答：保证金 10%。", TAGS)
assert r["has_cite"] is False, r
print("场景3 缺依据       → 识别出来了 ✅")

r = check_citation(
    "答：按合同 10%。依据：【01_融资租赁业务管理制度.md·第一条】【09_假的.md·第二条】", TAGS)
assert r["hallucinated"] == {"09_假的.md·第二条"}, r
print("场景4 真假混引     → 只抓假的 ✅", r["hallucinated"])

# ============================== L3 内容校验 ==============================

r = check_content("保证金 15%，手续费 2%。", FAKE_DOCS)
assert r["unsupported"] == [], r
print("场景5 数字都在原文 → 没误报 ✅")

r = check_content("保证金 20%，手续费 3%。", FAKE_DOCS)
assert set(r["unsupported"]) == {"20%", "3%"}, r
print("场景6 数字原文没有 → 报警了 ✅", r["unsupported"])

r = check_content("请咨询客户经理。", FAKE_DOCS)
assert r["unsupported"] == [] and r["facts"] == [], r
print("场景7 答案没数字   → 空结果，不误报 ✅")

# 边界：答案写「15 %」带空格，原文写「15%」—— norm 归一化后必须能匹配
r = check_content("保证金 15 %。", FAKE_DOCS)
assert r["unsupported"] == [], r
print("场景8 空格归一化   → 没误报 ✅")

print("\n全部 8 个场景通过 —— L2 / L3 两个报警器都是好的")
