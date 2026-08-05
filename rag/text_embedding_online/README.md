# 在线 Embedding 案例 —— 阿里云百炼 API

> 与本地模型案例（`rag/text_embedding/`）互补，演示如何用**在线 API** 完成文本向量化与语义检索。

---

## 一、为什么需要在线模型？

| 维度 | 本地模型（sentence-transformers）| 在线模型（本案例）|
|------|------|------|
| 模型下载 | 需下载 100MB~几 GB | 无需下载，调 API 即用 |
| 费用 | 免费 | 按量付费（极低，约 0.0007 元/千 token）|
| 网络 | 首次下载需联网，之后可离线 | 每次调用都需联网 |
| 数据隐私 | 数据不出本地 | 数据需上传到服务端 |
| 效果 | 受限于本地模型大小 | 通常更强（大厂大模型）|
| 资源占用 | 占内存/CPU/GPU | 不占本地算力 |

**选型建议**：数据敏感/离线场景用本地；追求效果/省资源用在线；生产中可混合（如在线建索引、本地做重排）。

---

## 二、本案例用的服务

**阿里云百炼（DashScope）`text-embedding-v3`**
- 1024 维稠密向量，中英文效果优秀
- 通过 **OpenAI 兼容接口**调用 → 代码可一行切换到其他兼容服务商
- 配置已写在项目根目录 `.env` 文件中

---

## 三、文件结构

```
rag/text_embedding_online/
├── embedding_with_online_api.py   # 在线API Embedding + 语义检索
├── sample_documents.py            # 迷你知识库（与本地案例一致，便于对比）
└── README.md                      # 本文档
```

---

## 四、配置 API Key（前置条件）

在项目根目录 `d:\Software\PycharmProjects\Demo\.env` 中配置（已配好则跳过）：

```
ALIYUN_BAILIAN_KEY=你的API密钥
ALIYUN_BAILIAN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

**获取 API Key**：登录 [阿里云百炼控制台](https://bailian.console.aliyun.com/) → API-KEY 管理 → 创建。

> ⚠️ 切勿把 API Key 写进代码或提交到 git。本案例通过 `python-dotenv` 从 `.env` 读取，确保密钥安全。

---

## 五、运行

```bash
pip install openai python-dotenv   # 已安装可跳过
python embedding_with_online_api.py
```

你将看到：
1. 从 `.env` 加载配置（Key 脱敏显示）
2. 调用在线 API 把文本转向量，对比语义相似度
3. 用在线向量做语义检索，5 个查询全部命中

---

## 六、核心代码骨架（与本地版几乎一致）

```python
# 1. 创建兼容客户端
client = OpenAI(api_key=..., base_url=...)

# 2. 调 API 把文本转向量
resp = client.embeddings.create(model="text-embedding-v3", input=texts)
vectors = np.array([d.embedding for d in resp.data])

# 3. 归一化（使点积 = 余弦相似度）
vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

# 4. 矩阵乘法做检索
similarities = doc_vectors @ query_vector
```

对比本地版 `model.encode(texts, normalize_embeddings=True)`：**数学骨架完全相同**，只是向量来源从「本地模型推理」变成了「在线 API 调用」。

---

## 七、关键概念速记

- **OpenAI 兼容接口**：用同一套 `openai` SDK，通过改 `base_url` 即可对接阿里云、智谱、DeepSeek、硅基流动等服务。
- **`.env` + `python-dotenv`**：安全管理 API Key 的标准做法，避免硬编码泄露。
- **分批调用**：在线 API 对单次请求文本数有上限（阿里云 10 条），需分批请求并合并结果。
- **归一化**：在线 API 返回的向量默认未归一化，需手动归一化后点积才等于余弦相似度。

---

## 八、切换到其他服务商

只需改 `.env` 配置，代码几乎不动：

| 服务商 | base_url | 模型名 |
|--------|----------|--------|
| 阿里云百炼 | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `text-embedding-v3` |
| OpenAI | `https://api.openai.com/v1` | `text-embedding-3-small` |
| 智谱 GLM | `https://open.bigmodel.cn/api/paas/v4` | `embedding-3` |
| 硅基流动 | `https://api.siliconflow.cn/v1` | `BAAI/bge-large-zh-v1.5` |

---

## 九、学习路径

至此你已有三套可运行的 Embedding 案例，效果递进：
1. `rag/text_embedding/similarity_basics.py` —— 词袋原理（零依赖）
2. `rag/text_embedding/embedding_with_st.py` —— 本地语义模型
3. `rag/text_embedding_online/embedding_with_online_api.py` —— 在线 API（本案例）

下一步可把检索结果接入 LLM，完成端到端 RAG 问答。
