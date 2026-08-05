"""
案例 2：接入 Chroma 持久化向量库
================================
【学习目标】
    用 LlamaIndex 的 ChromaVectorStore 把索引持久化到磁盘，
    实现「建一次索引，多次复用」——这是生产 RAG 的关键能力。

    对比前面手写的 chroma_demo.py（手动调 add/query），
    LlamaIndex 用 ChromaVectorStore 包装 Chroma collection，
    让 VectorStoreIndex 自动管理向量的存取。

【核心概念】
    - ChromaVectorStore：LlamaIndex 对 Chroma collection 的封装适配器
    - StorageContext：LlamaIndex 的存储上下文，统一管理向量库/文档库/索引
    - 持久化流程：
        首次：from_documents(documents, storage_context=...)  → 写入 Chroma
        之后：from_vector_store(vector_store, ...)            → 从 Chroma 加载

【运行方式】
    装好依赖后：
        python 02_chroma_persistence.py
    首次运行会建索引并写入 Chroma；再次运行会直接从 Chroma 加载（跳过向量化）。
"""

import os
import shutil

from common import setup, SAMPLE_DOCS_DIR

# Chroma 数据持久化目录（与 chroma_demo.py 区分，独立存放）
CHROMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_data")
COLLECTION_NAME = "llamaindex_kb"


def build_or_load_index():
    """
    构建或加载索引：
        - 若 Chroma 中已有数据，直接加载（复用，省去重新向量化）
        - 否则从文档构建并写入 Chroma

    返回:
        VectorStoreIndex 实例
    """
    import chromadb
    from llama_index.core import VectorStoreIndex, StorageContext
    from llama_index.core import SimpleDirectoryReader
    from llama_index.vector_stores.chroma import ChromaVectorStore

    # 1. 创建 Chroma 持久化客户端（与前面 chroma_demo.py 相同的 API）
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

    # 2. 获取或创建 collection
    chroma_collection = chroma_client.get_or_create_collection(COLLECTION_NAME)

    # 3. 用 ChromaVectorStore 包装 collection，使其符合 LlamaIndex 的向量库接口
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

    # 4. 判断是否已有数据
    if chroma_collection.count() > 0:
        print(f"Chroma 已有 {chroma_collection.count()} 条数据，直接加载索引（复用）\n")
        # 从已有向量库加载索引，无需重新向量化
        index = VectorStoreIndex.from_vector_store(vector_store)
    else:
        print("Chroma 为空，从文档构建索引并写入...\n")
        # 加载文档
        documents = SimpleDirectoryReader(SAMPLE_DOCS_DIR).load_data()
        print(f"  加载了 {len(documents)} 个 Document")

        # 创建存储上下文，指定向量库为 Chroma
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        # from_documents 会自动：分块 → 向量化 → 存入 Chroma
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
        )
        print(f"  ✓ 已写入 Chroma，共 {chroma_collection.count()} 条向量\n")

    return index


def main():
    print("\n" + "▇" * 60)
    print("▇  案例 2：接入 Chroma 持久化向量库")
    print("▇" * 60 + "\n")

    setup()

    # 构建或加载索引
    index = build_or_load_index()

    # 查询
    query_engine = index.as_query_engine()

    questions = [
        "什么是 Transformer 的核心机制？",
        "Embedding 是什么？有什么作用？",
        "微调和 RAG 有什么区别？",
    ]

    for q in questions:
        print(f"问: {q}")
        response = query_engine.query(q)
        print(f"答: {response}\n")

    print("▇" * 60)
    print("▇  案例 2 结束")
    print("▇" * 60)
    print(f"  索引已持久化到: {CHROMA_PATH}")
    print("  再次运行本脚本会直接从 Chroma 加载，无需重新向量化。")
    print("  对比 chroma_demo.py：LlamaIndex 封装了手动 add/query 的细节。")
    print("  下一步：运行 03_chat_engine.py 体验多轮对话。")
    print("▇" * 60 + "\n")


if __name__ == "__main__":
    main()
