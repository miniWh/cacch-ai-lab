# 向量数据库（Vector Database）知识手册

> 面向 AI 大模型开发初学者。系统介绍向量数据库的概念、主流方案对比、安装方式（含默认目录与指定目录），帮助你在 RAG 中选型与上手。
>
> ⚠️ 本文档**只列出安装命令，不代为执行**。请根据需要手动复制命令到终端运行。

---

## 一、什么是向量数据库？

在前面两节我们学过：把文本用 Embedding 模型转成向量后，可以用「余弦相似度 / 点积」检索最相关的内容。当时我们用的是 **numpy 矩阵乘法** 直接算——这在小数据量（几十、几百条）下没问题，但生产场景会遇到瓶颈：

| 痛点 | numpy 直接算 | 向量数据库 |
|------|-------------|-----------|
| 数据量 | 全部装进内存，几万条就吃力 | 支持百万~十亿级，磁盘+索引 |
| 持久化 | 程序结束即丢失，需手动存文件 | 自动持久化，重启不丢 |
| 增删改 | 要重建整个矩阵 | 支持单条增删改 |
| 检索速度 | 暴力遍历 O(N) | 近似最近邻（ANN）索引，亚秒级 |
| 元数据过滤 | 要自己写逻辑 | 内置 metadata 过滤 |

**向量数据库**就是专门存储、索引、检索高维向量的数据库。它让你能像查 MySQL 一样查「语义最相近的向量」，同时还支持按业务字段过滤。

在 RAG 中的位置：

```
文档分块 → Embedding 向量化 → 【存入向量数据库】 → 检索 Top-K → 喂给 LLM
```

---

## 二、主流向量数据库分类

按「部署形态」分三大类：

### 1. 嵌入式（Embedded / 进程内库）
- 像 SQLite 一样，**没有独立服务进程**，直接以 Python 库形式嵌入你的程序
- 数据存本地文件，开箱即用，**适合学习和原型**
- 代表：**Chroma**、**LanceDB**、FAISS（FAISS 严格说是检索库，不是完整数据库）

### 2. 服务型（Standalone / Client-Server）
- **独立部署的服务进程**，你的程序通过客户端连过去
- 支持分布式、高并发、大规模，**适合生产**
- 代表：**Milvus**、**Qdrant**、**Weaviate**
- 通常用 **Docker** 部署

### 3. 扩展型（基于现有数据库的向量插件）
- 在传统数据库上加「向量检索能力」
- 适合「已有 PG/Redis，不想引入新组件」的团队
- 代表：**pgvector**（PostgreSQL 扩展）、Redis Stack、Elasticsearch 向量检索

---

## 三、主流方案对比表

| 方案 | 类型 | 部署难度 | 适合规模 | 持久化 | 元数据过滤 | 推荐场景 |
|------|------|---------|---------|--------|-----------|---------|
| **Chroma** | 嵌入式 | ⭐ 极简 | 万~百万 | ✅ 本地文件 | ✅ | **入门首选**、本地原型 |
| **FAISS** | 嵌入式(库) | ⭐⭐ | 千万~十亿 | ❌ 需手动存 | ❌ 无 | 纯向量极速检索、研究 |
| **LanceDB** | 嵌入式 | ⭐ | 百万~千万 | ✅ 列式文件 | ✅ | 多模态、分析型场景 |
| **Milvus** | 服务型 | ⭐⭐⭐ Docker | 十亿级 | ✅ | ✅ | 大规模生产、分布式 |
| **Qdrant** | 服务型 | ⭐⭐ Docker | 千万级 | ✅ | ✅ 强 | 生产、过滤检索强 |
| **Weaviate** | 服务型 | ⭐⭐ Docker | 千万级 | ✅ | ✅ | 内置向量化模块 |
| **pgvector** | 扩展型 | ⭐⭐ 需 PG | 百万级 | ✅ | ✅ SQL | 已有 PostgreSQL 的团队 |

**给初学者的建议**：从 **Chroma** 起步（纯 pip，无需 Docker），理解「存向量、建索引、检索、过滤」的完整流程后，再按需迁移到 Milvus/Qdrant 等生产方案。

---

## 四、安装方式总览

向量数据库的安装分两部分，别混淆：

```
① 安装 Python 客户端库  →  pip install xxx      （让你的代码能调用）
② 部署数据库服务本身     →  嵌入式无需此步；服务型需 Docker
```

- **嵌入式**（Chroma/FAISS/LanceDB）：只要 ①，库本身就包含存储引擎
- **服务型**（Milvus/Qdrant/Weaviate）：① 装客户端 + ② 用 Docker 起服务

---

## 五、Python 包安装目录机制（重要）

先理解 `pip install` 到底装到哪了，这影响后续所有库的安装位置。

### 5.1 三种安装位置

| 方式 | 命令 | 安装目录 | 说明 |
|------|------|---------|------|
| 默认（全局） | `pip install xxx` | `site.getsitepackages()` | 装到 Python 解释器的 site-packages |
| 用户级 | `pip install --user xxx` | `site.getusersitepackages()` | 不需要管理员权限 |
| 指定目录 | `pip install --target=DIR xxx` | 你指定的 DIR | 完全自定义，需配 PYTHONPATH |

### 5.2 你当前环境的目录（由 `check_env.py` 检测得出）

```
Python 解释器: D:\Software\anaconda3\python.exe
全局 site-packages: D:\Software\anaconda3\Lib\site-packages
用户级目录:        C:\Users\hongf\AppData\Roaming\Python\Python313\site-packages
```

> 💡 **注意**：你之前装的 `sentence-transformers`、`openai` 等都在「用户级目录」里——
> 因为 Anaconda 全局目录可能需要管理员权限，pip 自动 fallback 到用户目录。这不影响使用。

### 5.3 指定安装目录的三种写法

```bash
# 方式 A：--target 指定目录（推荐用于隔离环境）
pip install --target=D:\Software\PycharmProjects\Demo\.libs chromadb

# 方式 B：--user 装到用户目录（无需管理员权限）
pip install --user chromadb

# 方式 C：用虚拟环境隔离（最规范）
python -m venv .venv
.venv\Scripts\activate
pip install chromadb
```

> 用 `--target` 时，Python 不会自动发现该目录，需要设置环境变量：
> ```bash
> set PYTHONPATH=D:\Software\PycharmProjects\Demo\.libs;%PYTHONPATH%
> ```

### 5.4 查看已装包的位置

```bash
pip show chromadb          # 查看某个包的 Location
pip list --path=DIR        # 查看 --target 目录里装了哪些包
python -c "import chromadb; print(chromadb.__file__)"  # 看实际加载位置
```

---

## 六、各向量数据库安装命令（手动执行）

> 以下命令**请按需手动复制执行**，本文档不代为运行。

### 6.1 Chroma（推荐入门首选）

纯 pip，无需 Docker，装完即用。

```bash
# 默认安装
pip install chromadb

# 或装到用户目录（无需管理员权限）
pip install --user chromadb

# 或装到指定目录
pip install --target=D:\Software\PycharmProjects\Demo\.libs chromadb
```

**数据存储目录**（嵌入式，数据存本地文件）：
- 默认：内存模式（不持久化）或当前目录下的 `./chroma`
- **指定目录**：代码中用 `PersistentClient(path=...)` 指定
```python
import chromadb
# 指定数据持久化目录（不传则内存模式，程序退出即丢）
client = chromadb.PersistentClient(path="./my_chroma_data")
```

### 6.2 FAISS

严格说是检索库，不是数据库（无持久化、无元数据过滤），但极快。

```bash
# CPU 版（绝大多数人用这个）
pip install faiss-cpu

# GPU 版（需 CUDA 环境）
pip install faiss-gpu
```

**数据存储目录**：FAISS 索引在内存，需**手动**保存/加载到指定路径：
```python
import faiss
faiss.write_index(index, "./my_index.faiss")   # 保存到指定路径
index = faiss.read_index("./my_index.faiss")   # 从指定路径加载
```

### 6.3 LanceDB

嵌入式列式向量库，适合多模态。

```bash
pip install lancedb
```

**数据存储目录**：连接时指定目录：
```python
import lancedb
db = lancedb.connect("./my_lancedb")   # 数据存到该目录的 .lance 文件
```

### 6.4 Milvus（服务型，需 Docker）

分两步：① 装客户端 ② 用 Docker 部署服务。

```bash
# ① 安装 Python 客户端
pip install pymilvus
```

```bash
# ② 用 Docker 部署 Milvus 服务（需先装 Docker Desktop）
# 下载官方 docker-compose 配置
curl -sL https://github.com/milvus-io/milvus/releases/download/v2.4.0/milvus-standalone-docker-compose.yml -o docker-compose.yml
# 启动服务
docker compose up -d
```

**数据存储目录**：在 `docker-compose.yml` 的 `volumes` 段指定宿主机目录映射：
```yaml
volumes:
  - ./milvus_data:/var/lib/milvus    # 左边宿主机目录，右边容器内目录
```

### 6.5 Qdrant（服务型，需 Docker）

```bash
# ① 安装客户端
pip install qdrant-client
```

```bash
# ② Docker 部署（数据映射到宿主机 ./qdrant_data）
docker run -p 6333:6333 -v ./qdrant_data:/qdrant/storage qdrant/qdrant
```

**数据存储目录**：上面 `-v ./qdrant_data:/qdrant/storage` 即指定宿主机目录。

### 6.6 pgvector（需 PostgreSQL）

```bash
# 安装 Python 驱动
pip install psycopg2-binary pgvector
```
还需一个 PostgreSQL 16+ 实例并在其中启用扩展：
```sql
CREATE EXTENSION vector;
```

**数据存储目录**：即 PostgreSQL 的 data 目录（初始化集群时指定）。

### 6.7 批量安装（可选）

如果你想一次装齐学习用的几个嵌入式库：
```bash
pip install chromadb faiss-cpu lancedb
```

---

## 七、安装后验证

装完后，运行环境检测脚本确认：

```bash
python rag/vector_db/check_env.py
```

预期看到对应库状态变为「已安装」。

或单独验证某个库：
```bash
python -c "import chromadb; print(chromadb.__version__)"
```

---

## 八、各方案「目录」速查表

| 方案 | Python 库位置 | 数据存储位置 | 如何指定数据目录 |
|------|--------------|------------|----------------|
| Chroma | site-packages | 本地文件夹 | `PersistentClient(path="...")` |
| FAISS | site-packages | 内存（手动存文件） | `write_index(idx, "路径")` |
| LanceDB | site-packages | 本地文件夹 | `connect("路径")` |
| Milvus | site-packages | Docker volume | docker-compose `volumes:` |
| Qdrant | site-packages | Docker volume | `docker -v 宿主:容器` |
| pgvector | site-packages | PG data 目录 | PG `initdb -D 路径` |

---

## 九、当前环境状态与建议

基于 `check_env.py` 检测结果（你的环境）：

```
已安装向量库: 0/8 个
Docker:       未安装
Python:       3.13.5 (Anaconda)
```

**推荐上手顺序**（从易到难）：

1. **Chroma**（强烈推荐第一步）
   - `pip install chromadb`，一行装好，无需 Docker
   - 完整覆盖「建库→存向量→检索→过滤」全流程
   - 与前面 Embedding 案例无缝衔接

2. **FAISS**（可选，学完 Chroma 后了解索引原理）
   - `pip install faiss-cpu`，理解 ANN 索引（IVF/HNSW）

3. **Milvus / Qdrant**（进阶生产级，需先装 Docker Desktop）
   - 下载 [Docker Desktop](https://www.docker.com/products/docker-desktop/) 安装后再部署

> 💡 由于 Docker 未安装，**建议先从 Chroma 开始**，它是唯一不需要 Docker 就能体验完整向量数据库流程的方案。

---

## 十、文件结构

```
rag/vector_db/
├── README.md            # 本知识手册
├── check_env.py         # 环境检测脚本（手动运行，看已装哪些库）
├── chroma_demo.py       # Chroma 实战案例（建库/存向量/检索/过滤/持久化）
├── sample_documents.py  # 迷你知识库（与前面案例一致）
└── chroma_data/         # Chroma 持久化数据目录（运行后自动生成）
```

---

## 十一、Chroma 实战案例

装好 chromadb 后，运行实战案例体验完整流程：

```bash
python rag/vector_db/chroma_demo.py
```

案例覆盖 Chroma 的 6 大核心操作：

| 步骤 | 操作 | 关键 API |
|------|------|---------|
| 1 | 加载 Embedding 服务 | 在线 API（阿里云百炼 text-embedding-v3）|
| 2 | 创建持久化客户端 | `chromadb.PersistentClient(path=...)` |
| 3 | 创建 collection | `client.get_or_create_collection(name, metadata={"hnsw:space":"cosine"})` |
| 4 | 添加文档 | `collection.add(ids, documents, embeddings, metadatas)` |
| 5 | 向量检索 | `collection.query(query_embeddings, n_results)` |
| 6 | 元数据过滤 | `collection.query(..., where={"topic":"架构"})` |
| 7 | 持久化验证 | 重新打开客户端，数据仍在 |

**设计要点**：案例采用「手动生成向量 + 传入 Chroma」的方式，最清晰地展示向量库存的是什么，且不依赖 Chroma 的 EmbeddingFunction 接口。

> ⚠️ **环境提醒**：若安装 chromadb 时连带卸载了 `transformers`（导致 sentence_transformers 不可用），本案例已自动改用在线 API 规避此问题。若需恢复本地模型，手动执行：
> ```bash
> pip install transformers
> ```

**Chroma 距离的含义**：在 cosine 空间下，`distance = 1 - 余弦相似度`，所以**距离越小越相似**。例如距离 0.279 ≈ 相似度 0.721。

---

## 十二、学习路径

1. **读本手册**：理解向量数据库是什么、有哪些方案、各自区别
2. **运行 `check_env.py`**：了解当前环境状态
3. **手动安装 Chroma**：`pip install chromadb`
4. **下一步案例**：用 Chroma 实现一个完整的「存向量→检索」流程，与前面的 Embedding 案例串联，完成 RAG 的存储检索环节

至此 RAG 链路已学完：文档分块 → Embedding（本地/在线）→ **向量数据库存储检索** → （待学）接入 LLM 生成回答。
