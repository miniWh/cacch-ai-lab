"""
语义 Embedding 实战教程 —— 使用 sentence-transformers
=======================================================

【学习目标】
    本文件演示如何用「真正的 Embedding 模型」把文本变成语义向量，
    并实现一个真正能理解语义的检索系统。

    上一节 similarity_basics.py 用的是「词袋模型」，它只认字面重合：
        查询「什么是 Embedding」  ──┐
                                   ├─ 字面不重合 → 相似度低（错误！）
        文档「嵌入把文本映射为向量」─┘
    本节用 Embedding 模型，它理解「Embedding」和「嵌入」是同义的：
        查询「什么是 Embedding」  ──┐
                                   ├─ 语义相同 → 相似度高（正确！）
        文档「嵌入把文本映射为向量」─┘

    读完本文件，你将掌握：
        1. 用 sentence-transformers 把文本编码成语义向量
        2. 用真实 Embedding 向量做语义检索
        3. 对比词袋模型 vs 语义模型的效果差异

【为什么选 sentence-transformers？】
    - 开源免费，模型可本地运行，无需调用付费 API
    - 提供大量预训练模型，支持中文/多语言
    - 接口极简，几行代码就能把文本转向量
    - 是入门语义检索最常用的库

【运行方式】
    先安装依赖（仅需一次）:
        pip install sentence-transformers

    首次运行会自动下载模型（约 100MB）。若国内网络下载慢/失败，
    本文件已内置 HuggingFace 镜像设置，通常可正常下载。

    然后运行:
        python embedding_with_st.py
"""

# 导入 os，用于设置环境变量
import os

# ---------------------------------------------------------------------------
# HuggingFace 下载配置说明
# ---------------------------------------------------------------------------
# 模型首次运行需从 HuggingFace 下载。根据你的网络环境选择合适方式：
#
#   方式 A（推荐）：能直连 huggingface.co（如已配置科学上网代理）
#       → 无需任何设置，保持下面两行注释即可，huggingface_hub 会自动走系统代理。
#
#   方式 B：无代理、无法直连 huggingface.co
#       → 取消下面一行的注释，改用国内镜像 hf-mirror.com：
#         os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
#       注意：若同时开了代理，镜像方式可能因重定向冲突而失败，请二选一。
#
#   方式 C：内网/离线环境
#       → 需提前在有网机器上下载好模型，设置 HF_HOME 指向缓存目录，并配合
#         os.environ["TRANSFORMERS_OFFLINE"] = "1" 离线加载。
# ---------------------------------------------------------------------------
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"   # 方式 B 时取消注释

# 关闭 Windows 下「不支持符号链接」的警告（不影响功能，只是减少干扰输出）
# 原因：huggingface_hub 默认用符号链接节省缓存空间，Windows 普通用户无此权限时会告警
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np

# ---------------------------------------------------------------------------
# 依赖检测
# ---------------------------------------------------------------------------
try:
    # SentenceTransformer 是 sentence-transformers 库的核心类
    # 它封装了模型的加载、文本编码、向量计算等功能
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False


def _check_dependency():
    """检查 sentence-transformers 是否安装，未安装则给出友好提示。"""
    if not ST_AVAILABLE:
        print("=" * 70)
        print("⚠ 检测到未安装 sentence-transformers")
        print("=" * 70)
        print("本实战教程需要用到 sentence-transformers 库，请先安装：\n")
        print("    pip install sentence-transformers\n")
        print("安装说明：")
        print("  - 该库会自动安装 torch、transformers 等依赖，体积较大（约 2GB+）")
        print("  - 首次运行会自动下载模型文件（约 100MB）")
        print("  - 国内网络若下载慢，本脚本已配置 hf-mirror 镜像，通常可正常下载")
        print("\n安装完成后重新运行：")
        print("    python embedding_with_st.py")
        print("=" * 70)
        import sys
        sys.exit(1)


# ===========================================================================
# 模型加载
# ===========================================================================
# 模型名称说明：
#   "paraphrase-multilingual-MiniLM-L12-v2" 是一个轻量级多语言模型：
#   - 支持中文、英文等 50+ 语言
#   - 向量维度 384（比很多模型小，运算快）
#   - 模型体积约 100MB，适合学习演示
#   - 若需更强中文效果，可换用 "shibing624/text2vec-base-chinese" 等模型
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


def load_model() -> "SentenceTransformer":
    """
    加载 Embedding 模型。

    首次调用会从网络下载模型并缓存到本地（~/.cache/huggingface/），
    之后再运行会直接从本地加载，速度很快。

    返回:
        加载好的 SentenceTransformer 模型实例
    """
    print(f"正在加载 Embedding 模型 [{MODEL_NAME}] ...")
    print("（首次运行需下载模型，请耐心等待；之后会从本地缓存加载）\n")
    try:
        # SentenceTransformer(name) 会自动处理下载和缓存
        model = SentenceTransformer(MODEL_NAME)
    except Exception as e:
        # 模型下载失败通常是网络问题，给出针对性诊断
        print("=" * 70)
        print("✗ 模型加载/下载失败！这通常是网络问题。")
        print("=" * 70)
        print(f"错误类型: {type(e).__name__}")
        print(f"错误信息: {str(e)[:200]}\n")
        print("排查建议：")
        print("  1. 若你有科学上网代理：保持本文件顶部镜像行注释（方式 A），")
        print("     huggingface_hub 会自动走系统代理直连 huggingface.co。")
        print("  2. 若无代理：取消本文件顶部 HF_ENDPOINT 行的注释（方式 B），")
        print("     改用国内镜像 hf-mirror.com。")
        print("  3. 方式 A、B 不能同时使用，否则可能因重定向冲突失败。")
        print("  4. 若已下载过模型仍报错，检查缓存目录是否完整。")
        print("=" * 70)
        import sys
        sys.exit(1)
    print("✓ 模型加载完成\n")
    return model


# ===========================================================================
# 演示 1：文本转向量，观察语义向量长什么样
# ===========================================================================
def demo_encode_texts(model: "SentenceTransformer"):
    """
    演示如何用模型把文本编码成向量，并对比语义相近文本的向量也更接近。
    """
    print("=" * 70)
    print("演示 1：把文本编码成语义向量")
    print("=" * 70)

    # 准备几段语义相关的文本
    texts = [
        "什么是 Embedding？",        # 查询
        "嵌入把文本映射为高维向量。",   # 语义相近（同义表达）
        "今天午饭吃什么？",           # 语义无关
    ]

    # model.encode() 是核心方法：把文本（或文本列表）转成向量
    # 返回一个 numpy 二维数组，形状为 (文本数, 向量维度)
    #
    # normalize_embeddings=True 会对每个向量做 L2 归一化（长度缩为 1）。
    # 归一化后，「点积」就等价于「余弦相似度」，取值范围严格为 [-1, 1]，
    # 便于直接比较和解释。若不归一化，点积会受向量长度影响，数值可能 >1。
    # 这是初学者常踩的坑：务必明确你用的是「归一化向量 + 点积」还是「未归一化 + 显式余弦公式」。
    embeddings = model.encode(texts, normalize_embeddings=True)

    print(f"\n  文本列表:")
    for i, t in enumerate(texts):
        print(f"    [{i}] {t}")

    print(f"\n  向量形状: {embeddings.shape}  (3 段文本，每段 {embeddings.shape[1]} 维)")
    print(f"  文本[0] 向量的前 8 个分量: {embeddings[0][:8]}")
    print(f"  文本[1] 向量的前 8 个分量: {embeddings[1][:8]}")
    print(f"  文本[2] 向量的前 8 个分量: {embeddings[2][:8]}")

    # 直接看数字很难直观感受，我们来算相似度
    print(f"\n  余弦相似度对比:")
    # 因为编码时用了 normalize_embeddings=True，向量已归一化（长度=1），
    # 此时「点积」=「余弦相似度」，可直接用 np.dot 计算，结果落在 [-1, 1]
    sim_01 = np.dot(embeddings[0], embeddings[1])  # 查询 vs 同义表达
    sim_02 = np.dot(embeddings[0], embeddings[2])  # 查询 vs 无关文本
    print(f"    相似度(「{texts[0]}」, 「{texts[1]}」) = {sim_01:.3f}  <- 语义相近，分数高")
    print(f"    相似度(「{texts[0]}」, 「{texts[2]}」) = {sim_02:.3f}  <- 语义无关，分数低")
    print("""
    👉 真正的 Embedding 模型能识别「Embedding」和「嵌入」是同义的，
       尽管字面完全不重合，它们的向量依然很接近。这就是语义理解的力量！
    """)


# ===========================================================================
# 演示 2：用语义向量做检索（对比词袋模型）
# ===========================================================================
def demo_semantic_retrieval(model: "SentenceTransformer"):
    """
    用 Embedding 向量实现语义检索，并与词袋模型的效果对比。

    流程:
        1. 把知识库所有文档编码成向量，组成「文档向量矩阵」
        2. 对每个查询，编码成向量
        3. 计算查询向量与所有文档向量的点积（= 余弦相似度）
        4. 取相似度最高的若干条作为检索结果
    """
    print("=" * 70)
    print("演示 2：语义检索（Embedding 版）vs 词袋模型")
    print("=" * 70)

    from sample_documents import get_documents, get_queries

    documents = get_documents()
    queries = get_queries()

    # 1) 把知识库所有文档向量化
    # encode 返回形状 (文档数, 维度) 的矩阵
    # 同样使用 normalize_embeddings=True 归一化，使点积 = 余弦相似度
    doc_embeddings = model.encode(documents, normalize_embeddings=True)

    print(f"\n  知识库共 {len(documents)} 条文档")
    print(f"  文档向量矩阵形状: {doc_embeddings.shape}\n")

    # 2) 对每个查询做检索
    for query in queries:
        # 查询向量化，得到一个 1 维向量（同样归一化）
        query_embedding = model.encode(query, normalize_embeddings=True)

        # 计算查询与所有文档的相似度
        # 因为向量已归一化，点积即余弦相似度
        # doc_embeddings @ query_embedding：矩阵乘法，一次算出所有相似度
        similarities = doc_embeddings @ query_embedding

        # 取相似度最高的前 2 条
        top2_indices = np.argsort(similarities)[::-1][:2]

        print(f"  查询: '{query}'")
        for idx in top2_indices:
            print(f"    -> [相似度 {similarities[idx]:.3f}] {documents[idx]}")
        print()

    print("""
    👉 对比说明：
       词袋模型（similarity_basics.py）只能靠字面重合检索；
       Embedding 模型能理解语义，即使查询和文档用词完全不同，只要含义相近就能命中。
       例如「什么是 Embedding」能准确命中「嵌入把文本映射为向量」，
       这正是 RAG 系统选择 Embedding 模型做检索的根本原因。
    """)


# ===========================================================================
# 主程序
# ===========================================================================
def main():
    _check_dependency()

    print("\n" + "▇" * 70)
    print("▇  语义 Embedding 实战教程 —— sentence-transformers")
    print("▇" * 70 + "\n")

    # 加载模型
    model = load_model()

    # 两个演示
    demo_encode_texts(model)
    demo_semantic_retrieval(model)

    print("▇" * 70)
    print("▇  实战部分结束")
    print("▇" * 70)
    print("  至此你已掌握 RAG 的核心环节：")
    print("  文档分块 -> Embedding 向量化 -> 向量相似度检索")
    print("  下一步可尝试把检索结果喂给大模型，完成完整的 RAG 问答流程！")
    print("▇" * 70 + "\n")


if __name__ == "__main__":
    main()
