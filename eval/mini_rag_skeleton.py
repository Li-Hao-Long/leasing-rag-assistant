# -*- coding: utf-8 -*-
"""
第5周周六动手：mini RAG（骨架）—— 你只需要补 4 个 TODO

目标：把"文档 → 切分 → 入库 → 检索 → 带引用回答"串成一个能反复问的小程序。
和 demo11 的区别：demo11 里所有东西都是写死的；这里要**读你自己的文件**。

⚠️ 只允许改 TODO 标记的地方。别的地方先别动，跑通了再说。
⚠️ 每补完一个 TODO，就单独跑一次（不是四个都写完再跑），不然报错你不知道是哪儿的。

运行：python mini_rag_skeleton.py
前置：$env:DASHSCOPE_API_KEY = "sk-你的key"（同一个窗口里设）
"""
import sys, os, glob, re,requests
import time

sys.stdout.reconfigure(encoding='utf-8')      # ← 控制台强制 UTF-8

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from hybrid_search import build_bm25, bm25_search, rrf   # ← 同目录 hybrid_search.py 里的三个函数

_bm25_cache = None                                       # ← 全局缓存：索引只建一次，别每个问题都重建

def _get_bm25():                                         # ← 拿（必要时建）BM25 索引
    global _bm25_cache                                   # ← 要改模块级变量必须声明 global
    if _bm25_cache is None:                              # ← 第一次调用时为 None
        chunks = split_docs(load_docs())                 # ← 和建库同一套切法，块才对得上
        chunks = [c for c in chunks
                  if c.metadata.get("biz_line") == "融资租赁"
                  and c.metadata.get("status") == "现行"]  # ← 和向量路同样的 WHERE：不筛会捞出旧版/汽车金融
        _bm25_cache = build_bm25(chunks)                 # ← 建索引（42 块，毫秒级）
    return _bm25_cache                                   # ← 返回 (42 块, 索引)

API_KEY = os.environ.get("ALIYUN_KEY")            # ← 环境变量读 key
RERANK_URL = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
if not API_KEY:                                          # ← 早失败
    sys.exit("❌ 没设 ALIYUN_KEY")

BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ← 本文件所在目录的上一级 = 4周\
DATA_DIR = os.path.join(BASE_DIR, "data")               # ← 相对"文件位置"，与从哪运行无关
PERSIST_DIR = os.path.join(DATA_DIR, "chroma_db_mini")  # ← 向量库落盘位置
COLLECTION = "leasing_docs_mini"                         # ← collection 名


WHERE = {"$and": [{"biz_line": "融资租赁"}, {"status": "现行"}]}


embeddings = OpenAIEmbeddings(
    model="text-embedding-v3", api_key=API_KEY, base_url=BASE_URL,
    check_embedding_ctx_length=False,chunk_size=10                    # ← 关掉 openai tokenizer 预校验
)
llm = ChatOpenAI(model="deepseek-v4.1-flash", api_key=API_KEY, base_url=BASE_URL, temperature=0)


# ============================================================
# TODO 1：读文件
# 要求：把 data 目录下所有 .md 读成 Document 列表
#   - page_content = 文件全文
#   - metadata 至少包含：source（文件名）、doc_type（"制度"/"产品"/"话术"，自己定）
#   提示：glob.glob(os.path.join(DATA_DIR, "*.md")) 拿文件列表
#         open(path, encoding="utf-8").read() 读全文
#         文件名含"制度"就判成制度文件，可以拿来定 doc_type
# ============================================================
def load_docs():
    """返回 List[Document]"""
    # TODO 1 开始 ----------------------------------------
    docs = []
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"data 目录不存在：{os.path.abspath(DATA_DIR)}")
    for path in glob.glob(os.path.join(DATA_DIR, "*.md")):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        DOC_TYPES = ("制度", "产品", "话术")
        name = os.path.basename(path)          # ← 先取文件名，下面三处都要用
        doc = Document(
            page_content=text,
            metadata={
                "source": name,
                "doc_type": next((t for t in DOC_TYPES if t in name), "其他"),
                "biz_line": "汽车金融" if "汽车" in name else "融资租赁",  # ← 新增
                "status": "废止" if "旧版" in name else "现行",  # ← 新增
            },
        )
        docs.append(doc)
    return docs
    # TODO 1 结束 ----------------------------------------


# ============================================================
# TODO 2：切分 + 补 metadata
# 要求：
#   - 制度文件（含"第X条"）按条切：re.split(r"(?=第[一二三四五六七八九十百]+条)", text)
#     每块 metadata 加 clause（"第五条"；没有条号的给"前言"）
#   - 产品/话术文件（不含"第X条"）按标题切：re.split(r"(?=^## )", text, flags=re.M)
#     每块 metadata 加 section（标题那一行去掉 ## 和空格）
#   - 切完必须 strip()，空块跳过
#   提示：上一层的 metadata 要**继承**下来（source 不能丢），做法：dict(old_meta, clause=...)
# ============================================================
def split_docs(docs):
    """返回 List[Document]（每块带 clause 或 section）"""
    # TODO 2 开始 ----------------------------------------
    data = []
    for doc in docs:
        if doc.metadata["doc_type"] == "制度":
            chunks = re.split(r"(?=第[一二三四五六七八九十百]+条)", doc.page_content)
            for chunk in chunks:
                chunk = chunk.strip()
                if not chunk:
                    continue
                match = re.match(r"(第[一二三四五六七八九十百]+条)", chunk)
                if match:
                    doc.metadata["clause"] = match.group(1)
                else:
                    doc.metadata["clause"] = "前言"
                if len(chunk) < 30:
                    continue
                data.append(Document(page_content=chunk, metadata=doc.metadata))
        elif doc.metadata["doc_type"] == "产品":
            chunks = re.split(r"(?=^## )", doc.page_content, flags=re.M)
            for chunk in chunks:
                chunk = chunk.strip()
                if not chunk:
                    continue
                match = re.match(r"^## (.*)", chunk, flags=re.M)
                if match:
                    doc.metadata["section"] = match.group(1)
                else:
                    doc.metadata["section"] = "大标题"
                if len(chunk) < 30:
                    continue
                data.append(Document(page_content=chunk, metadata=doc.metadata))
        elif doc.metadata["doc_type"] == "话术":
            chunks = re.split(r"(?=^## )", doc.page_content, flags=re.M)
            for chunk in chunks:
                chunk = chunk.strip()
                if not chunk:
                    continue
                match = re.match(r"^## (.*)", chunk, flags=re.M)
                if match:
                    doc.metadata["section"] = match.group(1)
                else:
                    doc.metadata["section"] = "大标题"
                if len(chunk) < 30:
                    continue
                data.append(Document(page_content=chunk, metadata=doc.metadata))
    return data
    # TODO 2 结束 ----------------------------------------


# ============================================================
# TODO 3：建库（已存在就直接加载）
# 要求：目录存在 → 只加载；不存在 → 建库 + add_documents + 设 cosine
#   提示：昨天 demo11 第 2 节就是这段，照抄结构，别抄错 collection 名
# ============================================================
def build_vectorstore(chunks):
    """返回 Chroma 实例"""
    # TODO 3 开始 ----------------------------------------
    if not os.path.exists(PERSIST_DIR):
        chroma = Chroma(collection_name=COLLECTION, embedding_function=embeddings, persist_directory=PERSIST_DIR,
                        collection_metadata={"hnsw:space": "cosine"})
        chroma.add_documents(chunks)
    else:
        chroma = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings, collection_name=COLLECTION)
        if chroma._collection.count() == 0:
            chroma.add_documents(chunks)
    return chroma
    # TODO 3 结束 ----------------------------------------



# ============================================================
# TODO 4：检索 + 生成（带引用 + 会拒答）
# 要求：
#   - 检索 k=3
#   - 材料拼成 "【来源·条号】正文"，来源用 metadata 里的 source / clause
#   - system 里写死三条：只依据材料、没写就说"材料中未提及"、末尾给"依据：..."
#   - 返回 (答案文本, 命中的条款/章节标签列表)
# ============================================================
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "你是融资租赁业务助手。只能依据【材料】回答，禁止使用材料之外的知识。\n"
     "1) 答案必须能追溯到材料里的某一条，末尾用「依据：」标注原文中的条号或章节名；\n"
     "2) 材料里没有的信息，直接回答「材料中未提及」，不要猜测、不要补充常识；\n"
     "3) 材料互相矛盾时，指出矛盾并说明各自出处。"),
    ("human", "【材料】\n{context}\n\n【问题】\n{question}"),
])

prompt2 = ChatPromptTemplate.from_messages([
    ("system",
     "你是检索查询改写器。把用户的口语问题改写成适合在业务制度文档里检索的「书面查询词」。\n"
     "1) 保留原问题里所有数字、期限、比例、业务名词；不要改、不要算\n"
     "2) 去掉寒暄、人称、情绪词\n"
     "3) 把口语换成文档里可能出现的书面词\n"
     "4) 不许添加问题里没有的信息；不许回答这个问题\n"
     "5) 只输出改写后的一行查询词，不要解释"),
    ("human", "{question}"),
])

def rewrite_query(question):                             # ← 调一次模型，口语 → 检索用词
    resp = llm.invoke(prompt2.invoke({"question": question}))   # ← 和 answer() 里 llm.invoke 一种写法
    print(f"[改写] {question}  →  {resp.content.strip()}")
    return resp.content.strip()                          # ← 去掉换行空格，拿到一行查询词

def rerank(question, docs, top_n=3):
    resp = requests.post(
        RERANK_URL,
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        json={
            "model": "qwen3-rerank",   # qwen3.7-text-rerank 免费额度已耗尽(403)，换同接口同结构的 qwen3-rerank
            "input": {"query": question, "documents": [d.page_content for d in docs]},
            "parameters": {"top_n": top_n, "return_documents": False},
        },
        timeout=10,
    )
    resp.raise_for_status()
    return [docs[r["index"]] for r in resp.json()["output"]["results"]]

def answer(vs, question,stream=False):
    t0 = time.perf_counter()
    q = rewrite_query(question)
    vec = vs.similarity_search(q, k=20, filter=WHERE)   # ← 向量路（MMR 已验证无增益，见 README v6，换回普通检索）
    bm  = bm25_search(_get_bm25(), q, k=20)                    # ← 关键词路也用改写后的 q（v10/v11 的配置）
    candidates = rrf([vec, bm])[:20]                           # ← 两路按名次融合，取前 20 交给 rerank
    print("候选:", [f"{d.metadata.get('source')}·{d.metadata.get('clause') or d.metadata.get('section')}" for d in candidates])
    results = rerank(q, candidates, top_n=4)  # 3 太紧、5 太松，取 4
    print(f"[4] 粗召回 {len(candidates)} → rerank 后 {len(results)} 条")
    t1 = time.perf_counter()

    parts, tags = [], []
    for r in results:
        label = r.metadata.get("clause") or r.metadata.get("section") or "未知"
        src = r.metadata.get("source", "未知来源")
        parts.append(f"【{src}·{label}】{r.page_content}")
        tags.append(f"{src}·{label}")

    msgs = prompt.invoke({                       # ← 先把 messages 拼好
        "context": "\n\n".join(parts),
        "question": question,
    })
    if stream:                                   # ← 交互走这条
        chunks, t_first = [], None               # ← chunks 装碎片；t_first 记第一块到的时刻
        for chunk in llm.stream(msgs):           # ← stream() 返回生成器：边生成边给一块
            if t_first is None:                  # ← 第一块到达时打一次点
                t_first = time.perf_counter()
            print(chunk.content, end="", flush=True)   # ← 不换行 + 立刻刷出，才能看到逐字
            chunks.append(chunk.content)         # ← 碎片存起来
        text = "".join(chunks)                   # ← 拼回整段（校验要用整段）
        print()                                  # ← 整段打完补个换行
        print(f"首字 {t_first - t1:.2f}s | 总 {time.perf_counter() - t1:.2f}s")
    else:                                        # ← 评测走这条，和以前一模一样
        text = llm.invoke(msgs).content          # ← 等整段回来
    t2 = time.perf_counter()
    print(f"检索 {t1 - t0:.2f}s | 生成 {t2 - t1:.2f}s")
    return text, tags, results                   # ← 返回值没变，run_eval 不用改
    # TODO 4 结束 ----------------------------------------


def main():
    docs = load_docs()                                   # ← TODO 1
    print(f"[1] 读取 {len(docs)} 份文档")
    chunks = split_docs(docs)                            # ← TODO 2
    print(f"[2] 切出 {len(chunks)} 块")
    for c in chunks[:3]:
        print("    样例:", {k: v for k, v in c.metadata.items()}, "|", c.page_content[:30], "…")
    vs = build_vectorstore(chunks)                       # ← TODO 3
    print(f"[3] 库里有 {vs._collection.count()} 条")

    print("\n输入问题（直接回车退出）：")
    while True:                                          # ← 交互循环
        q = input("\n问：").strip()
        if not q:                                        # ← 空输入就退出
            break
        text, tags,results = answer(vs, q,stream=True)                       # ← TODO 4
        print(repr(text[:200]))  # ← repr 能把空格显示出来
        print(f"答：{text}")
        print(f"命中：{tags}")


if __name__ == "__main__":
    main()
