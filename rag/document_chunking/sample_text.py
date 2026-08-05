"""
示例文档数据模块
=================
本模块提供用于演示「文档分块（Document Chunking）」的样例文本。

为什么需要专门的示例文档？
    在 RAG（检索增强生成）场景中，原始文档可能是一篇长文章、一份产品手册、
    一段代码注释等。文档通常具有「段落结构」「句子边界」「标点符号」等特征。
    一个好的示例文档应当涵盖这些特征，以便我们直观对比不同分块策略的差异。

本文件中的示例文本是一段关于「AI 大模型」的科普介绍，包含：
    - 多个段落（由空行分隔）
    - 中英文混合内容
    - 长短不一的句子
    - 列表与代码片段
"""

# ---------------------------------------------------------------------------
# 示例文档 1：一篇关于 AI 大模型的科普短文（中文为主，含英文术语）
# ---------------------------------------------------------------------------
SAMPLE_ARTICLE_ZH = """人工智能（Artificial Intelligence，简称 AI）是计算机科学的一个重要分支，致力于研究和开发能够模拟、延伸和扩展人类智能的理论、方法、技术及应用系统。近年来，随着深度学习技术的突破，AI 大模型成为了行业焦点。

大语言模型（Large Language Model，简称 LLM）是大模型的典型代表。它通过在海量文本数据上进行自监督学习，掌握了语言的统计规律和世界知识。GPT、BERT、LLaMA 等模型都属于这一类。它们的核心架构是 Transformer，由 Google 在 2017 年提出。

Transformer 的关键创新是「注意力机制（Attention Mechanism）」。它允许模型在处理一个词时，同时关注句子中的所有其他词，从而捕获长距离依赖关系。这与传统的 RNN（循环神经网络）逐词处理的方式截然不同。

RAG（Retrieval-Augmented Generation，检索增强生成）是当前大模型落地应用的主流方案之一。它的基本思路是：先从一个外部知识库中检索出与用户问题相关的文档片段，再把这些片段作为上下文喂给大模型，让模型基于这些内容生成回答。这样做的好处是：可以缓解大模型的「幻觉」问题，并且能让模型回答其训练数据中没有覆盖到的私有知识。

在 RAG 系统中，「文档分块（Document Chunking）」是一个至关重要的预处理步骤。因为大模型的上下文窗口长度有限（例如 4K、8K、32K tokens），我们不能把整篇长文档直接塞给模型。同时，检索阶段（通常用向量相似度检索）也需要粒度合适的文本块——块太大会引入噪声，块太小会丢失上下文。因此，如何切分文档，直接影响了 RAG 系统的最终效果。
"""

# ---------------------------------------------------------------------------
# 示例文档 2：一段英文技术说明（用于演示中英文分块差异）
# ---------------------------------------------------------------------------
SAMPLE_ARTICLE_EN = """Chunking is the process of breaking down large pieces of text into smaller, manageable segments. In the context of Large Language Models, chunking is essential because models have a limited context window.

There are several common chunking strategies. The simplest one is fixed-size chunking, which splits text by a predefined character count. A more advanced approach is recursive character splitting, which tries to split on natural boundaries like paragraphs, then sentences, then words.

Sliding window chunking adds an overlap between adjacent chunks. This overlap helps preserve context that might otherwise be lost at the chunk boundaries, improving retrieval quality in RAG pipelines.
"""

# ---------------------------------------------------------------------------
# 示例文档 3：结构化内容（含列表与代码，用于演示边界处理）
# ---------------------------------------------------------------------------
SAMPLE_STRUCTURED = """Python 中的列表推导式（List Comprehension）是一种简洁创建列表的方式。

基本语法如下：
[表达式 for 变量 in 可迭代对象 if 条件]

示例代码：
numbers = [1, 2, 3, 4, 5]
squares = [n * n for n in numbers if n % 2 == 1]
# 结果: [1, 9, 25]

使用场景：
1. 对可迭代对象中的每个元素做变换。
2. 根据条件过滤元素。
3. 替代简单的 for 循环来构建列表。
"""


def get_sample_text(name: str = "zh") -> str:
    """
    根据名称获取示例文本，方便其他模块统一调用。

    参数:
        name: 示例文本的简称。
              "zh"  -> 中文科普短文
              "en"  -> 英文技术说明
              "structured" -> 含列表与代码的结构化文本

    返回:
        对应的示例文本字符串。
    """
    samples = {
        "zh": SAMPLE_ARTICLE_ZH,
        "en": SAMPLE_ARTICLE_EN,
        "structured": SAMPLE_STRUCTURED,
    }
    if name not in samples:
        raise ValueError(f"未知的示例名称: {name}，可选值: {list(samples.keys())}")
    return samples[name]


# 当直接运行本文件时，打印各示例文本的基本信息，方便检查
if __name__ == "__main__":
    for key in ["zh", "en", "structured"]:
        text = get_sample_text(key)
        # strip() 去除首尾空白后再统计，更准确
        print(f"=== 示例 [{key}] ===")
        print(f"字符数: {len(text.strip())}")
        print(f"段落数: {len([p for p in text.strip().split('\\n\\n') if p.strip()])}")
        print(f"前 60 个字符: {text.strip()[:60]}...")
        print()
