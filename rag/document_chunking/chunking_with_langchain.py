"""
文档分块进阶教程 —— 使用 LangChain 框架
==========================================

【学习目标】
    本文件演示如何使用业界标准框架 LangChain 提供的 TextSplitter 进行文档分块。
    这些 Splitter 在生产级 RAG 系统中被广泛使用，比我们在 chunking_basics.py 中
    手写的版本更健壮（例如能更好地处理 Markdown 结构、缩进、token 计数等）。

    读完本文件后，你将掌握 3 个最常用的 LangChain Splitter：
        1. RecursiveCharacterTextSplitter —— 递归字符分块（最常用，推荐首选）
        2. CharacterTextSplitter         —— 单一分隔符分块
        3. (可选) Tiktoken / Token 分块 —— 按 LLM 的 token 数分块

【与 chunking_basics.py 的关系】
    chunking_basics.py            -> 帮你理解「分块原理」（手写，零依赖）
    chunking_with_langchain.py    -> 教你「工程实践」（直接用成熟框架）

【运行方式】
    先安装依赖（仅需一次）:
        pip install langchain-text-splitters tiktoken

    然后运行:
        python chunking_with_langchain.py

    如果你还没安装依赖，直接运行本文件也会给出友好的安装提示。
"""

# 导入本目录下的示例文本模块
from sample_text import get_sample_text


# ---------------------------------------------------------------------------
# 依赖检测：如果 LangChain 未安装，给出清晰提示并优雅退出，而不是直接报错崩溃
# ---------------------------------------------------------------------------
try:
    # langchain_text_splitters 是 LangChain 中专门负责「文本切分」的子包，
    # 可以独立安装，无需安装整个庞大的 langchain 全家桶
    from langchain_text_splitters import (
        RecursiveCharacterTextSplitter,
        CharacterTextSplitter,
    )
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False


def _check_dependency():
    """
    检查 LangChain 是否已安装；未安装则打印安装指引并退出程序。

    设计思路:
        把依赖检测单独封装成函数，让 main() 的逻辑保持干净。
        对初学者友好的做法是：宁可给出明确的「请先安装 XXX」提示，
        也不要抛出一堆晦涩的 ImportError 堆栈。
    """
    if not LANGCHAIN_AVAILABLE:
        print("=" * 70)
        print("⚠ 检测到未安装 LangChain 文本切分依赖")
        print("=" * 70)
        print("本进阶教程需要用到 langchain_text_splitters 库，请先安装：\n")
        print("    pip install langchain-text-splitters\n")
        print("（如需体验按 token 分块，再额外安装：pip install tiktoken）\n")
        print("安装完成后重新运行本文件即可：")
        print("    python chunking_with_langchain.py")
        print("=" * 70)
        # sys.exit(1) 表示以「非成功」状态码退出，便于在脚本/CI 中识别
        import sys
        sys.exit(1)


# ===========================================================================
# 策略 1：递归字符分块（RecursiveCharacterTextSplitter）—— 最推荐
# ===========================================================================
def demo_recursive_splitter(text: str):
    """
    演示 RecursiveCharacterTextSplitter。

    原理:
        这是 LangChain 中最常用、最通用的分块器。它的核心思想是：
        按一组「优先级递减」的分隔符列表，依次尝试切分。
            默认分隔符顺序: ["\n\n", "\n", " ", ""]
        即：先尝试按段落（双换行）切；如果某段仍超长，再按行（单换行）切；
        还超长就按空格切；最后才按字符硬切。
        这样能最大程度地保留语义结构，同时控制每块大小。

    关键参数:
        chunk_size:    每个块的最大字符数
        chunk_overlap: 相邻块的重叠字符数（保护上下文，类似滑动窗口）
        separators:    分隔符优先级列表（不传则用默认值）

    适用场景:
        通用文本、文章、网页内容、绝大多数 RAG 场景的首选方案。
    """
    print("\n" + "=" * 70)
    print("策略 1: RecursiveCharacterTextSplitter（递归字符分块，推荐首选）")
    print("=" * 70)

    # 创建分块器实例
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=150,        # 每块最多 150 个字符
        chunk_overlap=30,      # 相邻块重叠 30 个字符
        # separators 采用默认值即可，这里显式写出是为了让你看清它的优先级
        separators=["\n\n", "\n", " ", ""],
    )

    # split_text 接收原始字符串，返回切分后的字符串列表
    chunks = splitter.split_text(text)

    # 打印结果
    print(f"共得到 {len(chunks)} 个块：\n")
    for idx, chunk in enumerate(chunks, start=1):
        preview = chunk.replace("\n", " ↩ ")
        print(f"[块 {idx}] (长度 {len(chunk)} 字符)")
        print(f"  {preview}")
        print("-" * 70)


# ===========================================================================
# 策略 2：单一分隔符分块（CharacterTextSplitter）
# ===========================================================================
def demo_character_splitter(text: str):
    """
    演示 CharacterTextSplitter。

    原理:
        与递归分块器不同，它只使用「一个」指定的分隔符来切分文本，
        然后把切出来的片段拼装成不超过 chunk_size 的块。

    关键参数:
        separator:   用于切分的分隔符，默认是 "\n\n"（即按段落）
        chunk_size:  每个块的最大字符数
        chunk_overlap: 相邻块重叠字符数

    与递归分块器的区别:
        - CharacterTextSplitter 只认一个分隔符；如果某个片段本身超长，它不会进一步拆分，
          可能产生超过 chunk_size 的块（行为较「死板」）。
        - RecursiveCharacterTextSplitter 会层层降级，更智能。
        所以生产中一般优先用递归版。

    适用场景:
        文档段落边界非常清晰、且段落长度可控的简单场景。
    """
    print("\n" + "=" * 70)
    print("策略 2: CharacterTextSplitter（单一分隔符分块）")
    print("=" * 70)

    splitter = CharacterTextSplitter(
        separator="\n\n",      # 只按段落（双换行）切分
        chunk_size=200,        # 每块最多 200 字符
        chunk_overlap=20,      # 重叠 20 字符
    )

    chunks = splitter.split_text(text)

    print(f"共得到 {len(chunks)} 个块：\n")
    for idx, chunk in enumerate(chunks, start=1):
        preview = chunk.replace("\n", " ↩ ")
        print(f"[块 {idx}] (长度 {len(chunk)} 字符)")
        print(f"  {preview}")
        print("-" * 70)


# ===========================================================================
# 策略 3（可选）：按 token 分块 —— 对接 LLM 的「真实计量单位」
# ===========================================================================
def demo_token_splitter(text: str):
    """
    演示按 token 分块（可选，需要额外安装 tiktoken）。

    为什么要按 token 而不是按字符？
        大模型的「上下文窗口」是以 token 为单位计算的，而不是字符。
        一个中文字大约是 1~2 个 token，一个英文单词大约是 1 个 token。
        如果按字符分块，中文块和英文块实际消耗的 token 数差异很大，
        可能导致喂给模型时超出窗口限制。按 token 分块更精准。

    本函数使用 RecursiveCharacterTextSplitter.from_tiktoken_encoder，
    它复用递归分块的逻辑，但用 tiktoken 来计量长度。

    注意:
        这一步需要额外安装 tiktoken（OpenAI 的 token 计数库）。
        若未安装，本函数会捕获异常并给出提示，不影响前面两个策略的演示。
    """
    print("\n" + "=" * 70)
    print("策略 3: 按 token 分块（基于 tiktoken，可选）")
    print("=" * 70)

    try:
        # from_tiktoken_encoder 是一个工厂方法：
        #   它让 splitter 在判断「块是否超长」时，使用 tiktoken 的 token 计数，
        #   而非简单的 len() 字符计数。
        #   model_name 指定使用哪种分词器（不同模型 token 表可能不同）
        splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            model_name="gpt-3.5-turbo",  # 使用 GPT 系列的分词器
            chunk_size=100,               # 每块最多 100 个 token
            chunk_overlap=20,             # 重叠 20 个 token
        )
        chunks = splitter.split_text(text)

        print(f"共得到 {len(chunks)} 个块（按 token 计量）：\n")
        for idx, chunk in enumerate(chunks, start=1):
            preview = chunk.replace("\n", " ↩ ")
            print(f"[块 {idx}] (长度 {len(chunk)} 字符)")
            print(f"  {preview}")
            print("-" * 70)
    except Exception as e:
        # 友好提示：未安装 tiktoken 或网络获取分词表失败时，不中断程序
        print(f"⚠ 按 token 分块未能执行，原因: {e}")
        print("  如需体验，请安装: pip install tiktoken")
        print("  （首次使用 tiktoken 会联网下载分词表，请保持网络畅通）")


# ===========================================================================
# 主程序
# ===========================================================================
def main():
    # 先做依赖检查；未安装则会在内部 sys.exit 退出
    _check_dependency()

    print("\n" + "▇" * 70)
    print("▇  文档分块进阶教程 —— 使用 LangChain")
    print("▇" * 70)

    text = get_sample_text("zh")
    print(f"\n原始文档字符数: {len(text)}")

    # 依次演示三种策略
    demo_recursive_splitter(text)
    demo_character_splitter(text)
    demo_token_splitter(text)

    # 总结
    print("\n" + "▇" * 70)
    print("▇  进阶版小结")
    print("▇" * 70)
    print("  • RecursiveCharacterTextSplitter 是生产 RAG 的首选，智能保留语义边界")
    print("  • CharacterTextSplitter 适合段落清晰的简单文档")
    print("  • 按 token 分块最贴近 LLM 真实计量，但需要额外依赖")
    print("  • 实际项目中，chunk_size / chunk_overlap 需要根据你的文档和模型调试")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
