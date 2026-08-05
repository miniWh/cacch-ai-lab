"""
Chroma 向量数据库实战案例
==========================
【学习目标】
    本文件演示如何用 Chroma 向量数据库完成 RAG 中的「存储与检索」环节。
    串联前面学过的 Embedding，形成完整链路：
        文档分块 → Embedding 向量化 → 【存入 Chroma】 → 检索 Top-K

    读完本文件，你将掌握 Chroma 的核心操作：
        1. 创建持久化客户端（指定数据存储目录）
        2. 创建 collection（类似数据库的「表」）
        3. 添加文档：把「文本 + 向量 + 元数据 + id」一起存入
        4. 查询检索：用查询向量找最相似的文档
        5. 元数据过滤：按业务字段筛选后再做相似度检索
        6. 持久化：数据落盘后，重新打开客户端数据依然在

【关键设计说明】
    • 本案例采用「手动生成向量 + 传入 Chroma」的方式，而不是让 Chroma 自动调
      embedding 模型。这样最清晰地展示「向量数据库存的到底是什么」，也最稳健
      （不依赖 Chroma 的 EmbeddingFunction 接口细节）。
    • 向量用「在线 API（阿里云百炼 text-embedding-v3）」生成，配置从 .env 读取。
      （注：安装 chromadb 时可能连带卸载了 transformers，导致本地 sentence-transformers
      暂时不可用；在线 API 更稳健且效果更好，并与上一节在线案例串联。
      若想恢复本地模型，可手动执行：pip install transformers）
    • chromadb 装在项目根目录的 .libs 下，本脚本会自动把它加入搜索路径，
      因此直接 `python chroma_demo.py` 即可运行，无需手动配 PYTHONPATH。

【运行方式】
    python chroma_demo.py
"""

import os
import sys

# ---------------------------------------------------------------------------
# 路径自动处理：把项目根目录的 .libs 加入 Python 搜索路径
# 因为 chromadb 用 `pip install --target=.libs` 安装在非标准目录，
# 不加这一步会报 ModuleNotFoundError: No module named 'chromadb'
# ---------------------------------------------------------------------------
# __file__ 是本脚本的路径，向上三级到达项目根目录
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_LIBS_DIR = os.path.join(_PROJECT_ROOT, ".libs")
if os.path.isdir(_LIBS_DIR):
    sys.path.insert(0, _LIBS_DIR)

# 强制离线模式：sentence-transformers 模型已缓存，避免联网检查，加载更快更稳
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
# 关闭 Windows 符号链接警告
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np


# ===========================================================================
# 第 1 步：准备在线 Embedding 服务（阿里云百炼 API）
# ===========================================================================
# 用在线 API 生成向量：不依赖本地 transformers，更稳健且效果更好。
# 配置从项目根目录 .env 读取（ALIYUN_BAILIAN_KEY / ALIYUN_BAILIAN_BASE_URL）。
EMBEDDING_MODEL_NAME = "text-embedding-v3"


def load_embedder():
    """
    创建在线 Embedding 客户端（OpenAI 兼容接口连阿里云百炼）。

    为什么不用 Chroma 自带的 embedding？
        Chroma 默认会用 all-MiniLM-L6-v2（英文模型），对中文效果差且需额外下载。
        这里用阿里云百炼在线 API，中英文效果好、无需本地下载模型。

    返回:
        配置好的 OpenAI 兼容客户端
    """
    from openai import OpenAI
    from dotenv import load_dotenv

    # 定位项目根目录的 .env（本文件在 rag/vector_db/ 下，向上两级到项目根）
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))
    env_path = os.path.join(project_root, ".env")
    load_dotenv(env_path, override=True)

    api_key = os.environ.get("ALIYUN_BAILIAN_KEY")
    base_url = os.environ.get("ALIYUN_BAILIAN_BASE_URL")
    if not api_key or not base_url:
        print("✗ 未找到 API 配置，请在 .env 中设置：")
        print("    ALIYUN_BAILIAN_KEY=你的密钥")
        print("    ALIYUN_BAILIAN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1")
        sys.exit(1)
    base_url = base_url.strip().strip('"').strip("'")

    print(f"加载在线 Embedding 服务 [{EMBEDDING_MODEL_NAME}] ...")
    client = OpenAI(api_key=api_key, base_url=base_url)
    print(f"✓ 客户端就绪 (Base URL: {base_url})\n")
    return client


def encode(texts, client, batch_size=10):
    """
    调用在线 API 把文本列表转向量（L2 归一化）。

    为什么要分批？
        阿里云百炼单次请求最多 10 条文本，超出会报错。
    为什么要归一化？
        在线 API 返回的向量默认未归一化；归一化后点积=余弦相似度，
        与前面案例保持一致，也便于 Chroma 的 cosine 空间检索。

    返回:
        list[list[float]]，Chroma 要求 embeddings 是普通 Python 列表而非 numpy 数组。
    """
    all_vecs = []
    # 分批调用 API
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.embeddings.create(model=EMBEDDING_MODEL_NAME, input=batch)
        for item in resp.data:
            all_vecs.append(item.embedding)

    # 归一化：在线 API 向量默认未归一化
    arr = np.array(all_vecs, dtype=float)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    arr = arr / norms
    # .tolist() 转成嵌套列表，Chroma 只接受 list 不接受 numpy 数组
    return arr.tolist()


# ===========================================================================
# 第 2 步：创建 Chroma 持久化客户端与 collection
# ===========================================================================
# 数据存储目录：放在本案例同级目录下，方便观察和清理
CHROMA_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_data")
COLLECTION_NAME = "ai_knowledge"  # collection 名，相当于一张「表」


def create_persistent_client():
    """
    创建持久化客户端。

    PersistentClient vs EphemeralClient：
        - PersistentClient(path=...)：数据落盘到指定目录，程序结束后仍在 ✓ 本案例用这个
        - EphemeralClient()：纯内存，程序结束即丢失，仅适合临时测试
    """
    import chromadb

    print(f"创建持久化客户端，数据目录: {CHROMA_DATA_DIR}")
    # path 指定数据存储位置，会自动创建该目录
    client = chromadb.PersistentClient(path=CHROMA_DATA_DIR)
    print("✓ 客户端创建完成\n")
    return client


def get_or_create_collection(client):
    """
    获取或创建 collection。

    collection 类似关系数据库的「表」，存放一类文档及其向量。
    get_or_create：存在则获取，不存在则创建，幂等操作可重复运行。
    """
    print(f"获取/创建 collection: {COLLECTION_NAME}")
    # metadata 是 collection 级别的配置，这里设 hnsw 空间为余弦
    # hnsw:space=cosine 表示用余弦相似度构建 HNSW 索引
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    print("✓ collection 就绪\n")
    return collection


# ===========================================================================
# 第 3 步：添加文档（文本 + 向量 + 元数据 + id）
# ===========================================================================
def add_documents(collection, embedder):
    """
    把迷你知识库的文档存入 Chroma。

    Chroma 的 add 需要四要素：
        - ids:        每条文档的唯一标识（字符串）
        - documents:  原始文本（可选，但强烈建议存，检索时可返回）
        - embeddings: 文本对应的向量（本案例手动生成后传入）
        - metadatas:  业务元数据（可选，用于 where 过滤）

    如果 collection 已有相同 id 的数据，add 会跳过；upsert 则会覆盖。
    """
    from sample_documents import get_documents

    documents = get_documents()

    # 为每条文档构造元数据（演示 where 过滤用）
    # topic 字段用于后续按主题筛选
    topics = ["基础", "架构", "应用", "工具", "基础", "预处理", "架构", "训练", "基础", "基础"]
    metadatas = [{"topic": t, "source": "mini_kb"} for t in topics]

    # 生成 id（用 doc_0, doc_1, ...）
    ids = [f"doc_{i}" for i in range(len(documents))]

    # 用 embedder 把文本转向量
    print(f"为 {len(documents)} 条文档生成向量...")
    embeddings = encode(documents, embedder)

    # 存入 Chroma
    print("将文档+向量+元数据存入 collection...")
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(f"✓ 已存入 {collection.count()} 条文档\n")


# ===========================================================================
# 演示 1：向量相似度检索
# ===========================================================================
def demo_query(collection, embedder):
    """
    用查询文本检索最相关的文档。

    流程：查询文本 → embedder 转向量 → collection.query 找最相似。
    """
    print("=" * 64)
    print("演示 1：向量相似度检索")
    print("=" * 64)

    queries = [
        "什么是 RAG？",
        "怎么衡量向量相似度？",
        "为什么要对文档分块？",
    ]

    for query in queries:
        # 查询文本转向量
        query_vec = encode([query], embedder)
        # query：用 query_embeddings 检索
        # n_results=2：返回最相似的 2 条
        results = collection.query(
            query_embeddings=query_vec,
            n_results=2,
        )

        print(f"\n  查询: '{query}'")
        # results 是 dict，含 ids/documents/distances/metadatas，每个都是嵌套列表
        for i, (doc, dist) in enumerate(zip(results["documents"][0], results["distances"][0])):
            # distance 越小越相似（cosine 空间下，distance = 1 - 相似度）
            print(f"    -> [距离 {dist:.3f}] {doc}")
    print()


# ===========================================================================
# 演示 2：元数据过滤（where）
# ===========================================================================
def demo_filter(collection, embedder):
    """
    演示元数据过滤：先用 where 筛选，再做相似度检索。

    场景：只想在「架构」类文档里检索，避免其他主题干扰。
    where 语法类似 MongoDB，支持 $eq/$ne/$in 等操作符。
    """
    print("=" * 64)
    print("演示 2：元数据过滤（只在 topic='架构' 的文档中检索）")
    print("=" * 64)

    query = "Transformer 的核心是什么？"
    query_vec = encode([query], embedder)

    results = collection.query(
        query_embeddings=query_vec,
        n_results=3,
        where={"topic": "架构"},  # 只在 topic 为「架构」的文档中检索
    )

    print(f"\n  查询: '{query}'  (过滤: topic='架构')\n")
    for doc, dist, meta in zip(
        results["documents"][0], results["distances"][0], results["metadatas"][0]
    ):
        print(f"    -> [距离 {dist:.3f}] [topic={meta['topic']}] {doc}")
    print("""
    👉 过滤后只返回 topic=架构 的文档，即使其他主题文档相似度更高也不会出现。
       这在生产 RAG 中非常实用：可按来源、权限、时间等过滤。
    """)


# ===========================================================================
# 演示 3：持久化验证（重新打开客户端，数据还在）
# ===========================================================================
def demo_persistence():
    """
    验证数据已持久化：重新创建客户端，数据应依然存在。

    这体现了向量数据库 vs numpy（内存）的核心优势：数据落盘、重启不丢。
    """
    print("=" * 64)
    print("演示 3：持久化验证（重新加载客户端）")
    print("=" * 64)

    import chromadb

    # 重新创建客户端，指向同一数据目录
    client = chromadb.PersistentClient(path=CHROMA_DATA_DIR)
    collection = client.get_collection(name=COLLECTION_NAME)

    print(f"\n  重新打开后，collection '{COLLECTION_NAME}' 中有 {collection.count()} 条文档")
    # 取出前 2 条看看
    peek = collection.peek(limit=2)
    print(f"  抽样 2 条文档:")
    for doc, meta in zip(peek["documents"], peek["metadatas"]):
        print(f"    - [topic={meta['topic']}] {doc}")
    print("""
    👉 数据已持久化到磁盘。下次运行无需重新 embedding，直接检索即可。
       生产中这意味着：建一次索引，长期复用。
    """)


# ===========================================================================
# 主程序
# ===========================================================================
def main():
    print("\n" + "▇" * 64)
    print("▇  Chroma 向量数据库实战案例")
    print("▇" * 64 + "\n")

    # 1. 加载在线 Embedding 客户端
    embedder = load_embedder()

    # 2. 创建客户端与 collection
    client = create_persistent_client()
    collection = get_or_create_collection(client)

    # 3. 如果 collection 为空则添加文档（避免重复添加）
    if collection.count() == 0:
        add_documents(collection, embedder)
    else:
        print(f"collection 已有 {collection.count()} 条数据，跳过添加\n")

    # 4. 三个演示
    demo_query(collection, embedder)
    demo_filter(collection, embedder)
    demo_persistence()

    print("▇" * 64)
    print("▇  案例结束")
    print("▇" * 64)
    print(f"  数据已持久化到: {CHROMA_DATA_DIR}")
    print("  RAG 链路已完成: 分块→Embedding→存入Chroma→检索")
    print("  下一步可把检索结果喂给 LLM 生成回答，完成端到端 RAG！")
    print("▇" * 64 + "\n")


if __name__ == "__main__":
    main()
