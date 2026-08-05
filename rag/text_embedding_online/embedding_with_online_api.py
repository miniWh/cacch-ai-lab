"""
在线 Embedding 实战教程 —— 使用阿里云百炼 API
================================================

【学习目标】
    本文件演示如何使用「在线 Embedding 服务」把文本转换成语义向量，
    并实现语义检索。与 embedding_with_st.py（本地模型）形成对比。

    读完本文件，你将掌握：
        1. 如何通过 OpenAI 兼容接口调用在线 Embedding API
        2. 如何从 .env 文件安全读取 API Key（不硬编码、不泄露）
        3. 如何处理 API 的批量调用限制（分批请求）
        4. 在线模型 vs 本地模型的取舍

【为什么用在线模型？】
    本地模型（sentence-transformers）：
        ✓ 免费、数据不出本地、可离线
        ✗ 需下载几百 MB~几 GB 模型，占内存，效果受限于本地算力
    在线模型（如阿里云百炼、OpenAI、智谱等）：
        ✓ 无需下载模型、效果更强、不占本地资源
        ✗ 收费（通常很便宜）、数据要上传、依赖网络

    实际项目可根据「数据敏感度 / 成本 / 效果要求」选择，或混合使用。

【本案例使用的服务】
    阿里云百炼（DashScope）的 text-embedding-v3 模型：
        - 1024 维稠密向量，中英文效果优秀
        - 通过 OpenAI 兼容接口调用（代码可平滑迁移到其他兼容服务商）
        - 配置已写在项目根目录的 .env 文件中

【运行方式】
    确保 .env 中配置了：
        ALIYUN_BAILIAN_KEY=你的API密钥
        ALIYUN_BAILIAN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

    然后运行：
        python embedding_with_online_api.py
"""

import os
import sys

# numpy 用于向量计算（与本地案例保持一致的数学处理）
import numpy as np

# dotenv：从 .env 文件加载环境变量，避免把 API Key 写死在代码里
from dotenv import load_dotenv

# openai 库：不仅可用于 OpenAI 官方服务，任何「OpenAI 兼容」的服务都能用
# 阿里云百炼、智谱、DeepSeek、硅基流动等都提供兼容接口
from openai import OpenAI


# ===========================================================================
# 第 1 步：安全加载配置（从 .env 读取 API Key）
# ===========================================================================
def load_config():
    """
    从项目根目录的 .env 文件加载 API Key 和 Base URL。

    为什么要用 .env 而不是写死在代码里？
        1. 安全：API Key 是敏感信息，硬编码进代码容易随 git 泄露
        2. 灵活：换 Key 或换环境时只改 .env，不动代码
        3. 规范：12-Factor App 规范推荐把配置放环境变量

    .env 文件格式示例（放在项目根目录）：
        ALIYUN_BAILIAN_KEY=sk-xxxxxxxxxxxx
        ALIYUN_BAILIAN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

    返回:
        (api_key, base_url) 元组；若配置缺失则返回 (None, None)
    """
    # 定位项目根目录的 .env：本文件在 rag/text_embedding_online/ 下，
    # 向上两级就是项目根目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))
    env_path = os.path.join(project_root, ".env")

    # load_dotenv 会把 .env 中的键值对加载到 os.environ
    # override=True 表示即使环境变量已存在也用 .env 的值覆盖
    load_dotenv(env_path, override=True)

    api_key = os.environ.get("ALIYUN_BAILIAN_KEY")
    base_url = os.environ.get("ALIYUN_BAILIAN_BASE_URL")
    return api_key, base_url


# ===========================================================================
# 第 2 步：初始化在线 Embedding 客户端
# ===========================================================================
# 模型名称说明：
#   "text-embedding-v3" 是阿里云百炼最新一代 Embedding 模型：
#   - 默认输出 1024 维向量
#   - 中英文效果优秀
#   - 若需其他模型，可换 "text-embedding-v2" / "text-embedding-v1"
#   - OpenAI 用户可换 "text-embedding-3-small"（需相应改 base_url 和 key）
EMBEDDING_MODEL = "text-embedding-v3"


def create_client():
    """
    创建 OpenAI 兼容客户端，连接阿里云百炼服务。

    原理:
        OpenAI SDK 的 client 通过 base_url 参数指定「连哪个服务」：
        - 不传 base_url → 连 OpenAI 官方
        - 传 base_url=阿里云地址 → 连阿里云百炼（只要它兼容 OpenAI 接口）

    返回:
        配置好的 OpenAI 客户端实例
    """
    api_key, base_url = load_config()

    # 配置缺失检测：给出明确的错误提示，而不是让 SDK 报晦涩的认证错误
    if not api_key or not base_url:
        print("=" * 70)
        print("✗ 未找到 API 配置！")
        print("=" * 70)
        print("请在项目根目录的 .env 文件中配置：\n")
        print("    ALIYUN_BAILIAN_KEY=你的API密钥")
        print("    ALIYUN_BAILIAN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1\n")
        print("获取 API Key：登录阿里云百炼控制台 → API-KEY 管理 → 创建")
        print("=" * 70)
        sys.exit(1)

    # 注意：base_url 可能带引号（.env 里写成 "https://..."），这里去掉首尾引号
    base_url = base_url.strip().strip('"').strip("'")

    print(f"已加载配置：")
    print(f"  Base URL : {base_url}")
    print(f"  API Key  : {api_key[:8]}{'*' * (len(api_key) - 8)}  (已脱敏)\n")

    # 创建客户端。api_key 和 base_url 都来自 .env
    client = OpenAI(api_key=api_key, base_url=base_url)
    return client


# ===========================================================================
# 第 3 步：批量文本转向量（处理 API 调用限制）
# ===========================================================================
def encode_texts(client, texts, batch_size=10):
    """
    调用在线 API 把文本列表转换成向量矩阵。

    为什么要分批？
        在线 API 通常对单次请求的文本数量有限制。
        阿里云百炼 text-embedding-v3 单次最多 10 条文本。
        超过限制会报错，所以需要把长列表切成小批，分多次请求。

    参数:
        client:      OpenAI 兼容客户端
        texts:       待编码的文本列表
        batch_size:  每批最大文本数（阿里云限制 10）

    返回:
        numpy 二维数组，形状 (文本数, 向量维度)
    """
    all_embeddings = []

    # 分批处理：每次取 batch_size 条文本
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        print(f"  正在编码第 {i+1}~{i+len(batch)} 条（共 {len(texts)} 条）...")

        # 调用 Embedding API：
        #   model: 使用的模型名
        #   input: 文本或文本列表
        #   返回的 response.data 是一个列表，每个元素含 .embedding 向量
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
        )

        # API 返回的向量按 input 顺序排列，逐个收集
        for item in response.data:
            all_embeddings.append(item.embedding)

    # 转成 numpy 数组便于后续向量运算
    embeddings = np.array(all_embeddings)
    return embeddings


def normalize_vectors(embeddings):
    """
    对向量做 L2 归一化（让每个向量长度变为 1）。

    为什么要归一化？
        在线 API 返回的向量默认未归一化。
        归一化后，「点积」=「余弦相似度」，取值 [-1, 1]，便于直接比较。
        这与本地案例 embedding_with_st.py 的处理方式保持一致。

    参数:
        embeddings: numpy 二维数组 (n, dim)

    返回:
        归一化后的二维数组 (n, dim)
    """
    # 按行计算每个向量的 L2 范数：axis=1 表示对每一行求 sqrt(sum(x^2))
    # keepdims=True 保持维度，便于广播除法
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    # 防止除以 0
    norms = np.where(norms == 0, 1, norms)
    return embeddings / norms


# ===========================================================================
# 演示 1：在线文本转向量 + 语义相似度对比
# ===========================================================================
def demo_encode_and_similarity(client):
    """
    演示用在线 API 把文本编码成向量，并对比语义相似度。
    """
    print("=" * 70)
    print("演示 1：在线文本转向量 + 语义相似度对比")
    print("=" * 70)

    # 与本地案例相同的测试文本，便于对比效果
    texts = [
        "什么是 Embedding？",        # 查询
        "嵌入把文本映射为高维向量。",   # 语义相近（同义表达）
        "今天午饭吃什么？",           # 语义无关
    ]

    print(f"\n  使用模型: {EMBEDDING_MODEL} (在线 API)\n")
    embeddings = encode_texts(client, texts)
    print(f"\n  向量形状: {embeddings.shape}  (3 段文本，每段 {embeddings.shape[1]} 维)")

    # 归一化后用点积计算余弦相似度
    embeddings = normalize_vectors(embeddings)

    print(f"\n  余弦相似度对比:")
    sim_01 = np.dot(embeddings[0], embeddings[1])  # 查询 vs 同义表达
    sim_02 = np.dot(embeddings[0], embeddings[2])  # 查询 vs 无关文本
    print(f"    相似度(「{texts[0]}」, 「{texts[1]}」) = {sim_01:.3f}  <- 语义相近，分数高")
    print(f"    相似度(「{texts[0]}」, 「{texts[2]}」) = {sim_02:.3f}  <- 语义无关，分数低")
    print("""
    👉 在线模型同样能识别「Embedding」和「嵌入」是同义的。
       通常在线大模型的语义区分度比本地小模型更好（相似/无关的分数差距更大）。
    """)


# ===========================================================================
# 演示 2：基于在线向量的语义检索
# ===========================================================================
def demo_semantic_retrieval(client):
    """
    用在线 Embedding 实现语义检索，复用之前的迷你知识库。
    """
    print("=" * 70)
    print("演示 2：在线语义检索")
    print("=" * 70)

    from sample_documents import get_documents, get_queries

    documents = get_documents()
    queries = get_queries()

    # 1) 把知识库所有文档向量化（会分批调用 API）
    print(f"\n  知识库共 {len(documents)} 条文档，调用 API 向量化...")
    doc_embeddings = encode_texts(client, documents)
    doc_embeddings = normalize_vectors(doc_embeddings)
    print(f"  文档向量矩阵形状: {doc_embeddings.shape}\n")

    # 2) 把所有查询也向量化（一次性调用）
    print(f"  查询向量化...")
    query_embeddings = encode_texts(client, queries)
    query_embeddings = normalize_vectors(query_embeddings)
    print()

    # 3) 对每个查询，检索最相关的 2 条文档
    for q_idx, query in enumerate(queries):
        # 矩阵乘法一次算出该查询与所有文档的相似度
        similarities = doc_embeddings @ query_embeddings[q_idx]

        # 取相似度最高的前 2 条
        top2_indices = np.argsort(similarities)[::-1][:2]

        print(f"  查询: '{query}'")
        for idx in top2_indices:
            print(f"    -> [相似度 {similarities[idx]:.3f}] {documents[idx]}")
        print()

    print("""
    👉 在线 Embedding 检索效果通常优于本地小模型，且无需下载模型文件。
       代价是每次调用都消耗网络和少量费用（text-embedding-v3 约 0.0007元/千token）。
    """)


# ===========================================================================
# 主程序
# ===========================================================================
def main():
    print("\n" + "▇" * 70)
    print("▇  在线 Embedding 实战教程 —— 阿里云百炼 API")
    print("▇" * 70 + "\n")

    # 创建客户端（含配置检查）
    client = create_client()

    # 两个演示
    demo_encode_and_similarity(client)
    demo_semantic_retrieval(client)

    print("▇" * 70)
    print("▇  在线版教程结束")
    print("▇" * 70)
    print("  对比总结（本地 vs 在线）：")
    print("  • 本地模型 (embedding_with_st.py)：免费/离线，需下载模型，效果中等")
    print("  • 在线模型 (本文件)：付费/需网络，无需下载，效果更强")
    print("  • 两者代码骨架一致：文本→向量→归一化→点积检索")
    print("  • 通过 .env + OpenAI 兼容接口，可一行切换其他服务商")
    print("▇" * 70 + "\n")


if __name__ == "__main__":
    main()
