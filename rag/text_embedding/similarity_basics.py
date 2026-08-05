"""
向量与相似度原理教程 —— 纯 Python + numpy 实现
================================================

【学习目标】
    本文件用最朴素的方式，带你理解「向量」和「Embedding」到底在做什么。
    不依赖任何深度学习框架，只用 numpy（一个科学计算库）即可运行。

    读完本文件，你将理解：
        1. 什么是向量？为什么要把文本变成向量？
        2. 一个最简单的「文本转向量」方法：词袋模型（Bag of Words）
        3. 如何用「余弦相似度」衡量两个向量的相似程度
        4. 如何基于向量相似度做最朴素的「语义检索」

【与真实 Embedding 的关系】
    本文件用「词袋模型」把文本变成向量——它只看词是否出现，不理解语义。
    真实的 Embedding 模型（如 sentence-transformers）用神经网络学习语义，
    能让「开心」和「快乐」的向量很接近，而词袋模型做不到这点。
    但两者的「数学外壳」是一样的：都是把文本变成向量，再用相似度比较。
    所以先理解这里的原理，再看 embedding_with_st.py 就会非常轻松。

【运行方式】
    python similarity_basics.py
    （需要 numpy：pip install numpy。通常 Anaconda 环境已自带）
"""

import numpy as np


# ===========================================================================
# 第 1 步：理解「向量」—— 用数字表示事物
# ===========================================================================
def step1_what_is_vector():
    """
    向量（Vector）就是「一串数字」。
    例如 [0.2, 0.8, -0.1] 是一个 3 维向量。

    为什么要用向量表示文本？
        计算机无法直接「理解」文字的含义，但它非常擅长处理数字。
        如果我们能找到一种方法，把每段文本映射成一串数字（向量），
        并且让「含义相近的文本」对应「数值相近的向量」，
        那么计算文本相似度就变成了计算向量相似度——这是数学上很成熟的问题。

    本函数用一个生活化的例子演示：用 2 维向量表示「水果的甜度和硬度」。
    """
    print("\n" + "=" * 70)
    print("第 1 步：什么是向量？")
    print("=" * 70)
    print("""
    向量 = 一串数字，用来表示事物的某些特征。

    举个例子，用 2 维向量 [甜度, 硬度] 表示水果（数值 0~1）：
        苹果 = [0.7, 0.6]
        香蕉 = [0.9, 0.1]
        西瓜 = [0.8, 0.2]
        榴莲 = [0.5, 0.9]

    这样每个水果就成了二维空间里的一个「点」。
    含义相近的水果（香蕉和西瓜都很甜、很软），它们的点会靠得很近。
    这就是「用向量表示语义」的核心直觉。
    """)

    # 用 numpy 创建向量（一维数组）
    apple = np.array([0.7, 0.6])
    banana = np.array([0.9, 0.1])
    watermelon = np.array([0.8, 0.2])
    durian = np.array([0.5, 0.9])

    # 欧氏距离：两点之间的直线距离，越小表示越相似
    # np.linalg.norm 计算向量的长度（范数）
    dist_banana_watermelon = np.linalg.norm(banana - watermelon)
    dist_apple_durian = np.linalg.norm(apple - durian)

    print(f"    香蕉   与 西瓜 的欧氏距离: {dist_banana_watermelon:.3f}  (相近)")
    print(f"    苹果   与 榴莲 的欧氏距离: {dist_apple_durian:.3f}  (较远)")
    print("""
    👉 距离越小 = 越相似。这就是向量检索的雏形。
    """)


# ===========================================================================
# 第 2 步：文本转向量 —— 词袋模型（Bag of Words）
# ===========================================================================
def build_vocabulary(texts: list) -> list:
    """
    构建「词表」：把所有文本中出现的词收集起来，去重、排序。

    词袋模型的核心思想:
        假设我们有一个词表，包含 N 个词。
        那么任意一段文本都可以表示为一个长度为 N 的向量，
        向量的第 i 个元素 = 词表中第 i 个词在这段文本中出现的次数。

    例如词表 = ["我", "爱", "你", "他"]
        文本 "我爱"     -> [1, 1, 0, 0]
        文本 "我爱你爱你" -> [1, 2, 2, 0]

    参数:
        texts: 文本列表

    返回:
        排序后的词表列表
    """
    vocab = set()
    for text in texts:
        # 这里用最简单的「逐字切分」处理中文（不使用分词工具，保持零依赖）
        # 对中文逐字处理虽然粗糙，但足以演示原理
        for char in text:
            # 只保留中文字符和英文字母，过滤标点和空格
            if char.isalnum():
                vocab.add(char)
    # 排序是为了让词表顺序固定，这样同一组文本总是得到相同的向量
    return sorted(vocab)


def text_to_vector(text: str, vocab: list) -> np.ndarray:
    """
    把一段文本转换成「词频向量」。

    原理:
        统计文本中每个词表词的出现次数，按词表顺序组成向量。

    参数:
        text:  待转换的文本
        vocab: 词表

    返回:
        一个 numpy 一维数组（向量），长度等于词表大小
    """
    # 初始化一个全 0 向量，长度 = 词表大小
    # np.zeros(n) 创建一个 n 个元素的全 0 数组
    vector = np.zeros(len(vocab))

    # 建立「词 -> 在词表中的索引」的映射，便于快速查找
    # enumerate 同时给出索引和元素
    word_to_idx = {word: idx for idx, word in enumerate(vocab)}

    # 逐字统计
    for char in text:
        if char in word_to_idx:
            vector[word_to_idx[char]] += 1
    return vector


def step2_text_to_vector():
    """
    演示如何用词袋模型把文本变成向量。
    """
    print("\n" + "=" * 70)
    print("第 2 步：文本转向量（词袋模型 Bag of Words）")
    print("=" * 70)

    # 准备两段示例文本
    text1 = "我爱自然语言处理"
    text2 = "我爱机器学习"
    text3 = "今天天气真好"

    # 构建词表
    vocab = build_vocabulary([text1, text2, text3])
    print(f"\n  文本1: {text1}")
    print(f"  文本2: {text2}")
    print(f"  文本3: {text3}")
    print(f"\n  词表（共 {len(vocab)} 个字）: {vocab}")

    # 转换为向量
    v1 = text_to_vector(text1, vocab)
    v2 = text_to_vector(text2, vocab)
    v3 = text_to_vector(text3, vocab)

    print(f"\n  文本1 的向量: {v1}")
    print(f"  文本2 的向量: {v2}")
    print(f"  文本3 的向量: {v3}")
    print("""
    👉 每段文本现在都变成了等长的数字向量，计算机可以计算了。
       但注意：词袋模型只看「字是否出现」，不理解含义。
       后面的 Embedding 模型才能真正理解语义。
    """)


# ===========================================================================
# 第 3 步：余弦相似度 —— 衡量两个向量的相似程度
# ===========================================================================
def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    计算两个向量的「余弦相似度」。

    公式:
        cos(θ) = (A · B) / (||A|| × ||B||)
        即：两个向量的点积，除以它们各自长度的乘积。

    直觉:
        余弦相似度衡量的是两个向量的「方向」是否一致，而不是大小。
        - 值为 1   => 方向完全相同（最相似）
        - 值为 0   => 正交（毫不相关）
        - 值为 -1  => 方向完全相反

    为什么用余弦而不是欧氏距离？
        - 文本有长有短，长文本的词频天然更大，欧氏距离会偏向长文本。
        - 余弦相似度只看「方向」，对文本长度不敏感，更适合文本相似度场景。

    参数:
        vec_a, vec_b: 两个等长的 numpy 向量

    返回:
        余弦相似度（float，范围 -1 到 1）
    """
    # 点积：对应元素相乘后求和。np.dot 是点积运算
    dot_product = np.dot(vec_a, vec_b)

    # 向量长度（L2 范数）：各元素平方和再开方
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)

    # 防止除以 0（零向量没有方向）
    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def step3_cosine_similarity():
    """
    演示余弦相似度的计算。
    """
    print("\n" + "=" * 70)
    print("第 3 步：余弦相似度（Cosine Similarity）")
    print("=" * 70)

    text1 = "我爱自然语言处理"
    text2 = "我爱机器学习"
    text3 = "今天天气真好"

    vocab = build_vocabulary([text1, text2, text3])
    v1 = text_to_vector(text1, vocab)
    v2 = text_to_vector(text2, vocab)
    v3 = text_to_vector(text3, vocab)

    # 计算两两相似度
    sim_12 = cosine_similarity(v1, v2)
    sim_13 = cosine_similarity(v1, v3)

    print(f"\n  文本1: '{text1}'")
    print(f"  文本2: '{text2}'")
    print(f"  文本3: '{text3}'")
    print(f"\n  相似度(文本1, 文本2) = {sim_12:.3f}  <- 都含'我爱'，较相似")
    print(f"  相似度(文本1, 文本3) = {sim_13:.3f}  <- 几乎无共同字，不相似")
    print("""
    👉 余弦相似度越高，两段文本越「像」。
       但词袋模型只认「字面重合」，所以 '爱' 在两处都出现就会贡献相似度。
       真正的语义 Embedding 能超越字面，识别同义/近义。
    """)


# ===========================================================================
# 第 4 步：基于向量相似度的「语义检索」雏形
# ===========================================================================
def step4_retrieval_demo():
    """
    把前面的原理串起来：用词袋向量 + 余弦相似度，做一个迷你检索系统。

    流程:
        1. 把知识库中每条文档转成向量
        2. 把用户查询也转成向量
        3. 计算查询向量与每条文档向量的余弦相似度
        4. 按相似度从高到低排序，取最相关的若干条
    """
    print("\n" + "=" * 70)
    print("第 4 步：基于向量相似度的检索（词袋版）")
    print("=" * 70)

    # 导入示例知识库
    from sample_documents import get_documents, get_queries

    documents = get_documents()
    queries = get_queries()

    # 构建词表（基于知识库 + 查询，确保查询中的字也在词表中）
    vocab = build_vocabulary(documents + queries)
    print(f"\n  知识库共 {len(documents)} 条文档，词表大小 {len(vocab)}")

    # 把所有文档向量化，得到一个「文档向量矩阵」
    # 这是一个 (文档数 × 词表大小) 的二维数组
    doc_vectors = np.array([text_to_vector(doc, vocab) for doc in documents])

    # 对每个查询，检索最相关的 2 条文档
    for query in queries:
        query_vec = text_to_vector(query, vocab)

        # 计算查询向量与所有文档向量的相似度
        # 列表推导式：对每个文档向量算一次余弦相似度
        similarities = [cosine_similarity(query_vec, dv) for dv in doc_vectors]

        # 找出相似度最高的前 2 个文档索引
        # np.argsort 返回排序后的索引（升序），[::-1] 翻转成降序，[:2] 取前 2
        top2_indices = np.argsort(similarities)[::-1][:2]

        print(f"\n  查询: '{query}'")
        for idx in top2_indices:
            print(f"    -> [相似度 {similarities[idx]:.3f}] {documents[idx]}")

    print("""
    👉 可以看到：词袋模型只能靠「字面重合」检索。
       比如查询「什么是 Embedding」能命中含「嵌入」的文档（因为没重合字，可能命中不准），
       这正是我们需要「真正的 Embedding 模型」的原因——它能理解「嵌入」和「Embedding」是同义的。
       请接着运行 embedding_with_st.py 体验真正的语义检索！
    """)


# ===========================================================================
# 主程序
# ===========================================================================
def main():
    print("\n" + "▇" * 70)
    print("▇  向量与 Embedding 原理教程 —— 纯 Python + numpy")
    print("▇" * 70)
    print("""
    本教程分 4 步，循序渐进带你理解「向量」和「Embedding」：
        第 1 步：什么是向量
        第 2 步：文本如何转向量（词袋模型）
        第 3 步：余弦相似度
        第 4 步：基于向量的检索
    """)

    step1_what_is_vector()
    step2_text_to_vector()
    step3_cosine_similarity()
    step4_retrieval_demo()

    print("▇" * 70)
    print("▇  原理部分结束。下一步请运行：python embedding_with_st.py")
    print("▇  体验真正的「语义 Embedding」模型带来的检索效果飞跃！")
    print("▇" * 70 + "\n")


if __name__ == "__main__":
    main()
