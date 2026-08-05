"""
案例 1：最小 RAG 快速体验
==========================
【学习目标】
    用 LlamaIndex 几行代码完成一个完整的 RAG 问答，体会框架的简洁性。

    对比前面手写的 RAG（分块+Embedding+Chroma+检索，上百行代码），
    本案例用 LlamaIndex 仅需核心几行：
        documents = SimpleDirectoryReader(...).load_data()
        index = VectorStoreIndex.from_documents(documents)
        response = index.as_query_engine().query("问题")

【原理说明】
    VectorStoreIndex.from_documents 内部自动完成：
        1. 把 Document 切成 Node（默认用 SentenceSplitter 分块）
        2. 用 Settings.embed_model 把每个 Node 向量化
        3. 把向量存入内存向量库（SimpleVectorStore）
    as_query_engine().query 内部自动完成：
        1. 把问题向量化
        2. 检索最相似的 Node（Top-K）
        3. 把检索到的 Node 作为上下文，喂给 Settings.llm 生成回答

【运行方式】
    先装好依赖（见 README 第六节），然后：
        python 01_quickstart_rag.py
"""

from common import setup, SAMPLE_DOCS_DIR


def main():
    print("\n" + "▇" * 60)
    print("▇  案例 1：最小 RAG 快速体验")
    print("▇" * 60 + "\n")

    # 1. 配置全局 LLM 和 Embedding（阿里云百炼）
    setup()

    # 2. 加载文档
    # SimpleDirectoryReader 会读取目录下所有支持的文件（txt/md/pdf 等）
    # 每个文件变成一个 Document 对象
    from llama_index.core import SimpleDirectoryReader

    print(f"加载文档: {SAMPLE_DOCS_DIR}")
    documents = SimpleDirectoryReader(SAMPLE_DOCS_DIR).load_data()
    print(f"✓ 加载了 {len(documents)} 个 Document\n")

    # 3. 构建向量索引
    # from_documents 一步完成「分块 + 向量化 + 存储」
    # 默认用内存向量库（SimpleVectorStore），程序结束即丢失（案例2会用 Chroma 持久化）
    from llama_index.core import VectorStoreIndex

    print("构建向量索引（自动分块+向量化）...")
    index = VectorStoreIndex.from_documents(documents)
    print("✓ 索引构建完成\n")

    # 4. 创建查询引擎并提问
    # as_query_engine() 把索引包装成「检索器 + 响应合成器」
    query_engine = index.as_query_engine()

    questions = [
        "什么是 RAG？它能解决什么问题？",
        "余弦相似度的取值范围是多少？",
        "文档分块有哪些常见策略？",
    ]

    for q in questions:
        print(f"问: {q}")
        # query() 内部：问题向量化 → 检索 Top-K → LLM 生成回答
        response = query_engine.query(q)
        print(f"答: {response}\n")

    print("▇" * 60)
    print("▇  案例 1 结束")
    print("▇" * 60)
    print("  对比：这些功能前面手写需要上百行，LlamaIndex 几行搞定。")
    print("  代价：封装后内部细节不可见——这正是先学原理再学框架的意义。")
    print("  下一步：运行 02_chroma_persistence.py 体验持久化。")
    print("▇" * 60 + "\n")


if __name__ == "__main__":
    main()
