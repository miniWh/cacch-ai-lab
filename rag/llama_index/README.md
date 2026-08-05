# LlamaIndex 框架知识手册

> 面向 AI 大模型开发初学者。系统介绍 LlamaIndex 框架的概念、架构、与前面所学内容的关系，并列出递进式案例与依赖安装命令（**不代为执行安装**）。

---

## 一、什么是 LlamaIndex？

**LlamaIndex** 是一个用于构建「上下文增强型 LLM 应用」的数据框架，核心使命是**把你的私有数据接入大模型**。

前面我们手动实现了 RAG 的每一步：
- 文档分块（手写 4 种策略）
- Embedding（本地模型 + 在线 API）
- 向量检索（numpy 手算 + Chroma）

这些步骤**LlamaIndex 全部封装好了**——用几行代码就能完成「加载文档 → 分块 → 向量化 → 索引 → 检索 → LLM 生成」的全流程。

```
你手写的 RAG：       分块 → Embedding → 存Chroma → 检索 → (待接入LLM)
LlamaIndex 的 RAG：  load_data → from_documents → as_query_engine → query
                      （内部自动完成分块/向量化/存储/检索/生成）
```

**定位**：LlamaIndex 不是替代你学过的原理，而是把原理**工程化封装**。理解了原理，再用框架，你既能用得明白，也能在出问题时排查。

---

## 二、核心概念

| 概念 | 说明 | 类比 |
|------|------|------|
| **Document** | 一份原始文档（文本/PDF/网页等） | 一本书 |
| **Node** | 文档分块后的最小单元，含文本+元数据 | 书的一页 |
| **Data Connector / Reader** | 从各数据源加载文档（LlamaHub 上百种） | 搬书入库的搬运工 |
| **Node Parser** | 把 Document 切成 Node（分块器） | 切书成页 |
| **Index** | 索引，组织 Node 便于检索的数据结构 | 书的目录 |
| **VectorStoreIndex** | 最常用索引，用向量相似度检索 | 按语义查目录 |
| **Retriever** | 检索器，从 Index 中找相关 Node | 翻目录找页 |
| **Response Synthesizer** | 把检索到的 Node 喂给 LLM 生成回答 | 读相关页后总结 |
| **Query Engine** | 查询引擎 = Retriever + Synthesizer | 一次问答 |
| **Chat Engine** | 对话引擎，支持多轮上下文 | 连续对话 |
| **Settings** | 全局配置（LLM、Embedding、分块参数等） | 全局开关 |
| **StorageContext** | 存储上下文（向量库、文档存储等） | 仓库管理员 |

### 索引类型（了解）
- **VectorStoreIndex**：向量索引，最常用，按语义相似度检索 ← 本案例重点
- **SummaryIndex**（原 ListIndex）：遍历所有 Node，适合小数据全量总结
- **TreeIndex**：树形索引，自底向上汇总，适合长文档层次化问答
- **KnowledgeGraphIndex**：知识图谱索引，按实体关系检索

---

## 三、架构与数据流

```
数据源 ──Data Connector──> Document ──Node Parser──> Node
                                                      │
                                          VectorStoreIndex（向量化+存储）
                                                      │
                                    Retriever ──检索 Top-K──> Node
                                                      │
                              Response Synthesizer ──LLM 生成──> 回答
```

**LlamaIndex 的核心抽象**把 RAG 拆成可组合的积木：每个环节都可替换组件（换 LLM、换 Embedding、换向量库、换分块器），而不改业务代码。

---

## 四、LlamaIndex vs LangChain

| 维度 | LlamaIndex | LangChain |
|------|-----------|-----------|
| 定位 | 专注「数据接入 + RAG」 | 通用 LLM 应用框架 |
| RAG 流程 | 简洁，几行代码 | 需手动拼接 Chain |
| 数据连接器 | LlamaHub 丰富（200+） | 较多 |
| Agent/链 | 有，但非强项 | 强项，Chain/Agent 灵活 |
| 上手 | RAG 场景更简单 | 概念多，曲线略陡 |
| 选型 | 做 RAG / 知识问答首选 | 做复杂 Agent / 工作流首选 |

**建议**：学完 RAG 原理后，做知识问答用 LlamaIndex；做复杂多步 Agent 可再学 LangChain。两者也可混用。

---

## 五、与前面学习的关系

| 前面手写的 | LlamaIndex 对应 |
|-----------|----------------|
| 文档分块（4种策略）| `SentenceSplitter` / `SemanticSplitterNodeParser` |
| 本地/在线 Embedding | `Settings.embed_model`（如 DashScopeEmbedding）|
| Chroma 存取检索 | `ChromaVectorStore` + `VectorStoreIndex` |
| numpy 相似度计算 | 框架内部自动完成 |
| （未做）LLM 生成 | `Settings.llm` + `as_query_engine()` |

LlamaIndex 把这些封装成高层 API，但底层做的事和你手写的一模一样——这就是学原理的价值。

---

## 六、安装（请手动执行，本文档不代为安装）

### 6.1 模块化安装说明（重要）

LlamaIndex 从 v0.10 起采用**模块化**设计：核心包 `llama-index-core` + 按需安装的集成包。这样避免装一堆用不上的依赖。

```bash
# 核心包（必装）
pip install llama-index-core

# 按需安装集成包（用哪个装哪个）
```

### 6.2 本案例所需依赖

```bash
# LLM：OpenAI 兼容接口（接阿里云百炼的 qwen-plus 等）
pip install llama-index-llms-openai-like

# Embedding：阿里云百炼 DashScope 向量化
pip install llama-index-embeddings-dashscope

# 向量库：Chroma 集成
pip install llama-index-vector-stores-chroma

# 文件读取：SimpleDirectoryReader 读 txt/md/pdf 等
pip install llama-index-readers-file

# Chroma 本体（若已装在 .libs 则跳过；本环境已装）
pip install chromadb
```

### 6.3 一键安装（可选）

```bash
pip install llama-index-core llama-index-llms-openai-like llama-index-embeddings-dashscope llama-index-vector-stores-chroma llama-index-readers-file
```

### 6.4 安装到指定目录（与本环境 .libs 一致）

```bash
pip install --target=D:\Software\PycharmProjects\Demo\.libs llama-index-core llama-index-llms-openai-like llama-index-embeddings-dashscope llama-index-vector-stores-chroma llama-index-readers-file
```

> 💡 本环境的 chromadb 已装在 `.libs`，案例脚本会自动把 `.libs` 加入搜索路径，所以装到 `.libs` 可直接运行。

### 6.5 验证安装

```bash
python -c "from llama_index.core import VectorStoreIndex, Settings; print('llama-index-core OK')"
python -c "from llama_index.llms.openai_like import OpenAILike; print('openai-like OK')"
python -c "from llama_index.embeddings.dashscope import DashScopeEmbedding; print('dashscope-emb OK')"
python -c "from llama_index.vector_stores.chroma import ChromaVectorStore; print('chroma OK')"
```

---

## 七、阿里云百炼配置说明

本案例复用项目根目录 `.env` 中已有的配置：

```
ALIYUN_BAILIAN_KEY=你的API密钥
ALIYUN_BAILIAN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

案例代码会：
- **LLM**：用 `OpenAILike`，`api_base` 指向百炼兼容端点，`model="qwen-plus"`
- **Embedding**：用 `DashScopeEmbedding`（它读 `DASHSCOPE_API_KEY` 环境变量，案例会把 `ALIYUN_BAILIAN_KEY` 映射过去）

> 这是阿里云官方推荐用法（参见[百炼 LlamaIndex 文档](https://help.aliyun.com/en/model-studio/llamaindex/)）。

---

## 八、案例索引

| 案例 | 文件 | 说明 |
|------|------|------|
| 1. 快速体验 | `01_quickstart_rag.py` | 最小 RAG：配置阿里云→内存索引→一问一答 |
| 2. Chroma 持久化 | `02_chroma_persistence.py` | 接入 Chroma，索引落盘复用，串联前面学习 |
| 3. 对话+流式 | `03_chat_engine.py` | 多轮对话引擎 + 流式输出 |

每个案例文件顶部都有详尽注释，说明原理与运行方式。**装好第六节依赖后**，依次运行：

```bash
python rag/llama_index/01_quickstart_rag.py
python rag/llama_index/02_chroma_persistence.py
python rag/llama_index/03_chat_engine.py
```

---

## 九、文件结构

```
rag/llama_index/
├── README.md                  # 本知识手册
├── common.py                  # 公共配置（.env加载、LLM/Embedding全局设置、路径处理）
├── 01_quickstart_rag.py       # 案例1：最小RAG
├── 02_chroma_persistence.py   # 案例2：Chroma持久化
├── 03_chat_engine.py          # 案例3：对话引擎+流式
└── sample_docs/               # 示例文档（案例运行时读取）
    └── ai_knowledge.txt       # 迷你知识库（纯文本）
```

---

## 十、学习路径

1. **读本手册**：理解 LlamaIndex 的概念、架构、与手写 RAG 的对应关系
2. **装依赖**：手动执行第六节命令
3. **运行案例1**：体验「几行代码完成 RAG」的简洁
4. **运行案例2**：看 LlamaIndex 如何封装 Chroma（对比前面手写的 chroma_demo.py）
5. **运行案例3**：体验对话引擎与流式输出
6. **进阶**：尝试不同的 Node Parser（语义分块）、Response Mode（compact/tree_summarize）、Retriever（混合检索）

至此 RAG 全链路（含 LLM 生成）通过框架完整跑通。后续可探索 LlamaIndex 的 Agent、Workflow 等高阶能力。

---

## 参考资料

- [LlamaIndex 官方文档](https://docs.llamaindex.ai/)
- [阿里云百炼 × LlamaIndex（LLM）](https://help.aliyun.com/en/model-studio/dashscopellm-in-llamaindex)
- [阿里云百炼 × LlamaIndex（Embedding）](https://help.aliyun.com/en/model-studio/dashscopeembedding-in-llamaindex)
- [LlamaIndex 向量存储集成](https://docs.llamaindex.org.cn/en/stable/community/integrations/vector_stores/)
