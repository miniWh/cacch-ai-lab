"""
公共配置模块
============
为三个案例提供统一的 LLM / Embedding 配置，避免重复代码。

本模块负责：
    1. 把项目根目录的 .libs 加入搜索路径（chromadb/llama-index 装在那）
    2. 从 .env 读取阿里云百炼的 API Key 和 Base URL
    3. 配置 LlamaIndex 的全局 Settings（LLM + Embedding）

各案例只需 `from common import setup` 并调用 setup() 即可。
"""

import os
import sys

# ---------------------------------------------------------------------------
# 1. 路径处理：把项目根目录的 .libs 加入 Python 搜索路径
#    （chromadb、llama-index 等用 --target=.libs 安装在非标准目录）
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_LIBS_DIR = os.path.join(_PROJECT_ROOT, ".libs")
if os.path.isdir(_LIBS_DIR):
    sys.path.insert(0, _LIBS_DIR)

# ---------------------------------------------------------------------------
# 2. 加载 .env 配置
# ---------------------------------------------------------------------------
from dotenv import load_dotenv  # noqa: E402

_ENV_PATH = os.path.join(_PROJECT_ROOT, ".env")
load_dotenv(_ENV_PATH, override=True)

_API_KEY = os.environ.get("ALIYUN_BAILIAN_KEY")
_BASE_URL = os.environ.get("ALIYUN_BAILIAN_BASE_URL")

if _API_KEY and _BASE_URL:
    _BASE_URL = _BASE_URL.strip().strip('"').strip("'")
    # DashScopeEmbedding 内部读取 DASHSCOPE_API_KEY 环境变量，
    # 这里把百炼的 key 映射过去，让 embedding 能正常工作
    os.environ["DASHSCOPE_API_KEY"] = _API_KEY


# ---------------------------------------------------------------------------
# 3. 配置 LlamaIndex 全局 Settings
# ---------------------------------------------------------------------------
def setup():
    """
    配置 LlamaIndex 的全局 LLM 和 Embedding。

    - LLM：用 OpenAILike 接阿里云百炼的 qwen-plus（通义千问）
    - Embedding：用 DashScopeEmbedding 的 text-embedding-v2（阿里云向量化）

    配置一次后，VectorStoreIndex / QueryEngine 等会自动使用这些全局配置。
    """
    if not _API_KEY or not _BASE_URL:
        print("✗ 未找到 API 配置，请在项目根目录 .env 中设置：")
        print("    ALIYUN_BAILIAN_KEY=你的密钥")
        print("    ALIYUN_BAILIAN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1")
        sys.exit(1)

    from llama_index.core import Settings
    from llama_index.llms.openai_like import OpenAILike
    from llama_index.embeddings.dashscope import DashScopeEmbedding

    # LLM：OpenAI 兼容接口接阿里云百炼
    # is_chat_model=True 表示用 chat/completions 接口（而非旧的 completions）
    Settings.llm = OpenAILike(
        model="qwen-plus",
        api_base=_BASE_URL,
        api_key=_API_KEY,
        is_chat_model=True,
    )

    # Embedding：阿里云 DashScope 向量化模型
    # text-embedding-v2 输出 1536 维；如需 v3 可改 model_name（需包版本支持）
    Settings.embed_model = DashScopeEmbedding(model_name="text-embedding-v2")

    print(f"✓ 全局配置完成：LLM=qwen-plus, Embedding=text-embedding-v2")
    print(f"  Base URL: {_BASE_URL}")
    print(f"  API Key : {_API_KEY[:8]}{'*' * 8} (已脱敏)\n")


# 示例文档目录（供 SimpleDirectoryReader 读取）
SAMPLE_DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_docs")
