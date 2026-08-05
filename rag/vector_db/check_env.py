"""
向量数据库环境检测脚本
======================
检测当前 Python 环境中已安装哪些向量数据库相关的库，
以及 Docker、pip 安装目录等基础设施信息。

运行方式：
    python check_env.py

本脚本只做「检测」，不会安装任何东西。
"""

import importlib
import shutil
import sys


def check_lib(name: str):
    """检测单个库是否已安装，返回 (库名, 状态, 版本)。"""
    try:
        mod = importlib.import_module(name)
        version = getattr(mod, "__version__", "已安装(无版本号)")
        return name, "已安装", version
    except ImportError:
        return name, "未安装", "-"


def main():
    print("=" * 64)
    print("向量数据库环境检测")
    print("=" * 64)

    # 待检测的向量数据库 / 检索相关库
    # 格式：(import 名, pip 包名, 简介)
    libs = [
        ("chromadb",      "chromadb",        "Chroma：轻量嵌入式向量库，适合学习/原型"),
        ("faiss",         "faiss-cpu",       "FAISS：Facebook 高效相似度检索库（非数据库）"),
        ("lancedb",       "lancedb",         "LanceDB：嵌入式列式向量库"),
        ("pymilvus",      "pymilvus",        "Milvus 客户端：连独立部署的 Milvus 服务"),
        ("qdrant_client", "qdrant-client",   "Qdrant 客户端：连独立部署的 Qdrant 服务"),
        ("weaviate",      "weaviate-client", "Weaviate 客户端"),
        ("pgvector",      "pgvector",        "pgvector：PostgreSQL 向量扩展适配"),
        ("duckdb",        "duckdb",          "DuckDB：支持向量检索的分析型数据库"),
    ]

    print("\n【Python 库检测】\n")
    print(f"  {'库名':<16} {'状态':<8} {'版本':<16} 说明")
    print(f"  {'-'*16} {'-'*8} {'-'*16} {'-'*30}")
    installed_count = 0
    for import_name, pip_name, desc in libs:
        name, status, version = check_lib(import_name)
        if status == "已安装":
            installed_count += 1
        print(f"  {import_name:<16} {status:<8} {version:<16} {desc}")

    print(f"\n  已安装 {installed_count}/{len(libs)} 个")

    # pip 安装目录
    print("\n【pip 安装目录】\n")
    try:
        import site
        paths = site.getsitepackages()
        for p in paths:
            print(f"  site-packages: {p}")
        print(f"  用户级目录:    {site.getusersitepackages()}")
    except Exception as e:
        print(f"  获取失败: {e}")

    # Docker 检测（用于 Milvus/Qdrant/Weaviate 等服务型数据库）
    print("\n【Docker 检测】（部署服务型向量数据库需要）\n")
    docker_path = shutil.which("docker")
    if docker_path:
        print(f"  Docker 已安装: {docker_path}")
    else:
        print("  Docker 未安装或不在 PATH 中")
        print("  → 若要用 Milvus/Qdrant/Weaviate，需先安装 Docker Desktop")

    # Python 版本
    print("\n【Python 环境】\n")
    print(f"  Python: {sys.version.split()[0]}")
    print(f"  解释器: {sys.executable}")

    print("\n" + "=" * 64)
    print("检测完成。根据上面结果，选择需要 pip install 的库手动安装。")
    print("安装命令见 README.md。")
    print("=" * 64)


if __name__ == "__main__":
    main()
