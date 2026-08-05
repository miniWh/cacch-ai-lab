"""
案例 3：对话引擎 + 流式输出
============================
【学习目标】
    体验 LlamaIndex 的 Chat Engine（对话引擎）和流式输出，
    理解 Query Engine 与 Chat Engine 的区别。

【Query Engine vs Chat Engine】
    - Query Engine：一问一答，每次查询独立，不记住历史（适合单次问答）
    - Chat Engine：多轮对话，维护对话历史，能理解「它」「上面那个」等指代
      （适合连续追问，如客服、辅导）

【流式输出】
    stream_chat / stream_query 逐 token 返回，前端可实时显示，
    显著改善用户体验（不必等整段生成完才显示）。

【运行方式】
    装好依赖后：
        python 03_chat_engine.py
"""

from common import setup, SAMPLE_DOCS_DIR


def main():
    print("\n" + "▇" * 60)
    print("▇  案例 3：对话引擎 + 流式输出")
    print("▇" * 60 + "\n")

    setup()

    # 1. 加载文档并构建索引（本案例用内存索引，聚焦对话能力）
    from llama_index.core import SimpleDirectoryReader, VectorStoreIndex

    documents = SimpleDirectoryReader(SAMPLE_DOCS_DIR).load_data()
    print(f"加载 {len(documents)} 个 Document，构建索引...")
    index = VectorStoreIndex.from_documents(documents)
    print("✓ 索引就绪\n")

    # 2. 创建对话引擎
    # as_chat_engine 返回 CondenseQuestionChatEngine（默认）：
    #   它会把「对话历史 + 新问题」浓缩成一个检索问题去查索引，
    #   再把检索结果 + 对话历史喂给 LLM 生成回答。
    chat_engine = index.as_chat_engine(chat_mode="condense_question")

    # 3. 多轮对话演示（体现「记住上下文」的能力）
    conversation = [
        "什么是 RAG？",                  # 第一轮：直接问
        "它能解决什么问题？",            # 第二轮：「它」指代 RAG，引擎需理解上下文
        "和微调相比有什么优势？",        # 第三轮：继续追问，隐含主语是 RAG
    ]

    print("=" * 60)
    print("多轮对话演示（注意第二轮的「它」如何被理解）")
    print("=" * 60)

    for turn, user_msg in enumerate(conversation, 1):
        print(f"\n[第 {turn} 轮] 用户: {user_msg}")
        print(f"[第 {turn} 轮] 助手: ", end="")

        # stream_chat：流式输出，逐 token 打印（实时显示效果）
        response = chat_engine.stream_chat(user_msg)
        for token in response.response_gen:
            # response_gen 是一个生成器，逐个 yield token
            print(token, end="", flush=True)
        print()  # 换行

    # 4. 流式查询演示（Query Engine 的流式版本）
    print("\n" + "=" * 60)
    print("流式查询演示（stream_query，一问一答但逐字输出）")
    print("=" * 60)

    query_engine = index.as_query_engine(streaming=True)
    print("\n问: 用一句话解释余弦相似度")
    print("答: ", end="")
    streaming_response = query_engine.query("用一句话解释余弦相似度")
    for token in streaming_response.response_gen:
        print(token, end="", flush=True)
    print("\n")

    print("▇" * 60)
    print("▇  案例 3 结束")
    print("▇" * 60)
    print("  Query Engine：一问一答，无记忆（案例1、2）")
    print("  Chat Engine：多轮对话，有记忆（本案例）")
    print("  流式输出：stream_chat / stream_query，逐 token 返回")
    print("  至此 LlamaIndex 核心 RAG 能力已体验完毕。")
    print("▇" * 60 + "\n")


if __name__ == "__main__":
    main()
