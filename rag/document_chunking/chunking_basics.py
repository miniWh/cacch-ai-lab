"""
文档分块（Document Chunking）基础教程 —— 纯 Python 实现
===========================================================

【学习目标】
    本文件使用「纯 Python 标准库」实现 4 种最常见的文档分块策略，
    不依赖任何第三方库，可以直接 `python chunking_basics.py` 运行。
    读完本文件后，你将理解：
        1. 固定长度分块（Fixed-size Chunking）
        2. 按句子分块（Sentence-based Chunking）
        3. 按段落分块（Paragraph-based Chunking）
        4. 滑动窗口分块（Sliding Window Chunking，带重叠 overlap）

【为什么需要文档分块？】
    在 RAG（检索增强生成）系统中，文档分块是连接「原始文档」与「向量检索」的桥梁：
        原始长文档  ->  [分块]  ->  多个短文本块  ->  [向量化]  ->  存入向量数据库
                                                                    |
        用户提问  ->  [向量化]  ->  在向量库中检索 Top-K 相关块  ->  喂给 LLM 生成回答

    分块质量直接决定检索质量，进而决定 RAG 的最终回答质量。

【运行方式】
    在本文件所在目录下执行：
        python chunking_basics.py
"""

# 导入本目录下的示例文本模块
# （同一目录下的 .py 文件可以相互导入，无需额外配置）
from sample_text import get_sample_text

# 导入 Python 内置的正则表达式模块，用于按句子切分
import re


# ===========================================================================
# 方法 1：固定长度分块（Fixed-size Chunking）
# ===========================================================================
def fixed_size_chunking(text: str, chunk_size: int = 100) -> list:
    """
    最简单的分块策略：按固定字符数切分文本。

    原理:
        把文本看作一个连续的字符串，每隔 chunk_size 个字符切一刀。
        这是最暴力、最不关心语义的方法，但实现最简单。

    优点:
        - 实现极其简单
        - 每个块大小一致，便于批量处理

    缺点:
        - 完全无视语义边界，可能把一个词/一句话从中间切断
        - 例如 "人工智能" 可能被切成 "人工智" + "能"

    参数:
        text:       待分块的原始文本
        chunk_size: 每个块的最大字符数（注意：这里按「字符」而非「token」计）

    返回:
        分块后的字符串列表
    """
    chunks = []
    # range(start, stop, step)：从 0 开始，每次前进 chunk_size，直到文本末尾
    for i in range(0, len(text), chunk_size):
        # text[i : i + chunk_size] 是 Python 切片语法，截取第 i 到 i+chunk_size 个字符
        chunk = text[i : i + chunk_size]
        chunks.append(chunk)
    return chunks


# ===========================================================================
# 方法 2：按句子分块（Sentence-based Chunking）
# ===========================================================================
def sentence_chunking(text: str, sentences_per_chunk: int = 2) -> list:
    """
    按句子粒度分块：先把文本切成句子，再把若干句子合并成一个块。

    原理:
        利用标点符号（中文的「。！？」和英文的 ".!?"）作为句子边界，
        用正则表达式切分出句子，然后每 N 个句子合并为一个块。

    优点:
        - 保留了句子的完整性，不会从句子中间切断
        - 语义粒度更自然，适合大多数 RAG 场景

    缺点:
        - 句子长度本身不均匀，导致每个块的字符数差异较大
        - 对缩写（如 "Mr." "Dr."）会出现误切（本简易版未处理，进阶库会处理）

    参数:
        text:                待分块的原始文本
        sentences_per_chunk: 每个块包含多少个句子

    返回:
        分块后的字符串列表
    """
    # 正则解释：
    #   [。！？.!?]  -> 匹配中英文的句末标点
    #   \s*          -> 匹配标点后可能跟随的空白字符（空格、换行等）
    #   (...)        -> 捕获组，配合 split 保留分隔符（让标点留在句子里）
    # re.split 会按匹配位置拆分；由于使用了捕获组，分隔符也会出现在结果里
    sentences = re.split(r'([。！？.!?]\s*)', text)

    # 上述 split 的结果是「句子片段」与「标点」交替出现，例如：
    #   ["你好", "。", "世界", "！", ""]
    # 我们需要把句子片段和它后面的标点重新拼回完整句子
    merged_sentences = []
    for i in range(0, len(sentences) - 1, 2):
        # sentences[i] 是句子主体，sentences[i+1] 是其后的标点
        sentence = sentences[i] + (sentences[i + 1] if i + 1 < len(sentences) else "")
        # strip() 去除首尾空白后，跳过空句子
        if sentence.strip():
            merged_sentences.append(sentence.strip())

    # 把每 sentences_per_chunk 个句子合并成一个块
    chunks = []
    for i in range(0, len(merged_sentences), sentences_per_chunk):
        # 取连续的 N 个句子，用空字符串连接（因为标点已经在句子里了）
        chunk = "".join(merged_sentences[i : i + sentences_per_chunk])
        chunks.append(chunk)
    return chunks


# ===========================================================================
# 方法 3：按段落分块（Paragraph-based Chunking）
# ===========================================================================
def paragraph_chunking(text: str, max_chars: int = 200) -> list:
    """
    按段落粒度分块：以空行作为段落边界，并在段落过长时二次切分。

    原理:
        文档通常用「空行」（即连续两个换行符 \n\n）来分隔段落。
        我们先按段落切分；如果某个段落本身超过了 max_chars 上限，
        就退化为按句子再切一次，保证单个块不会过大。

    优点:
        - 完整保留段落语义，最适合结构清晰的文档（如文章、说明文档）
        - 块内主题集中，检索相关性高

    缺点:
        - 依赖文档本身有良好的段落格式；若文档无空行，则退化为一个大块
        - 不同段落长度差异大

    参数:
        text:     待分块的原始文本
        max_chars: 单个块的最大字符数上限（超过则对该段落二次切分）

    返回:
        分块后的字符串列表
    """
    # \n\n 是段落的常见分隔符；split 会产生空字符串，用列表推导式过滤掉
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks = []
    for para in paragraphs:
        # 情况 A：段落长度在允许范围内，直接作为一个块
        if len(para) <= max_chars:
            chunks.append(para)
        else:
            # 情况 B：段落过长，按句子二次切分，再尝试合并到不超过 max_chars
            # 复用前面的句子切分逻辑（每 1 句为一个单元，逐步累加）
            sub_sentences = sentence_chunking(para, sentences_per_chunk=1)
            buffer = ""
            for sent in sub_sentences:
                # 如果加入当前句子后还未超限，就先攒着
                if len(buffer) + len(sent) <= max_chars:
                    buffer += sent
                else:
                    # 攒够一个块就输出，然后开启新块
                    if buffer:
                        chunks.append(buffer)
                    buffer = sent
            # 别忘了处理最后剩余的 buffer
            if buffer:
                chunks.append(buffer)
    return chunks


# ===========================================================================
# 方法 4：滑动窗口分块（Sliding Window Chunking，带重叠 overlap）
# ===========================================================================
def sliding_window_chunking(text: str, chunk_size: int = 120, overlap: int = 30) -> list:
    """
    滑动窗口分块：固定长度 + 相邻块之间保留一定重叠区域。

    原理:
        类似方法 1 的固定长度切分，但每次前进的「步长」不是 chunk_size，
        而是 (chunk_size - overlap)。这样相邻两个块会共享一段长度为 overlap
        的文本，避免在边界处丢失上下文。

        示意（chunk_size=10, overlap=3，步长=7）：
            块1: [0  1  2  3  4  5  6  7  8  9]
            块2:                [7  8  9 10 11 12 13 14 15 16]
                            ^^^ 这 3 个字符是重叠部分

    优点:
        - 重叠区保证了上下文的连续性，跨块的关键信息不会在边界被切断
        - 是 RAG 中最常用的分块策略之一（LangChain 的 splitter 也广泛采用类似思想）

    缺点:
        - 因为有重叠，会产生冗余存储（同一段文本存了多份）
        - overlap 设太大意义不大且浪费存储，设太小又起不到保护上下文的作用

    参数:
        text:       待分块的原始文本
        chunk_size: 每个块的字符数
        overlap:    相邻块之间的重叠字符数（必须小于 chunk_size）

    返回:
        分块后的字符串列表
    """
    # 参数校验：overlap 必须小于 chunk_size，否则会陷入死循环（步长 <= 0）
    if overlap >= chunk_size:
        raise ValueError(f"overlap({overlap}) 必须小于 chunk_size({chunk_size})")

    chunks = []
    # 步长 = 块大小 - 重叠长度；这正是「窗口」每次向前滑动的距离
    step = chunk_size - overlap
    # 用 while 循环手动控制起点，比 for range 更直观地体现「滑动窗口」概念
    start = 0
    while start < len(text):
        # 取 [start, start+chunk_size) 这一段作为一个块
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        # 窗口向前滑动 step 个字符
        start += step
    return chunks


# ===========================================================================
# 辅助函数：打印分块结果，便于直观对比
# ===========================================================================
def print_chunks(title: str, chunks: list) -> None:
    """
    以统一格式打印分块结果，方便观察每个块的边界和内容。

    参数:
        title:  本次分块的标题（说明用了哪种策略）
        chunks: 分块结果列表
    """
    print("=" * 70)
    print(f"【{title}】 共得到 {len(chunks)} 个块")
    print("=" * 70)
    for idx, chunk in enumerate(chunks, start=1):
        # 用 ↩ 表示换行，让单行打印更紧凑可读
        preview = chunk.replace("\n", " ↩ ")
        # 每个块显示：编号、字符数、内容预览
        print(f"[块 {idx}] (长度 {len(chunk)} 字符)")
        print(f"  {preview}")
        print("-" * 70)


# ===========================================================================
# 主程序：演示各种分块策略的效果
# ===========================================================================
def main():
    """
    主流程：依次演示 4 种分块策略在同一段文本上的效果。
    通过对比输出，可以直观感受不同策略的差异。
    """
    print("\n" + "▇" * 70)
    print("▇  文档分块（Document Chunking）基础教程 —— 纯 Python 实现")
    print("▇" * 70 + "\n")

    # 获取中文示例文本
    text = get_sample_text("zh")
    print(f"原始文档字符数: {len(text)}\n")

    # ---- 策略 1：固定长度分块 ----
    # 每 100 个字符切一刀，最容易理解，但会切断句子
    chunks1 = fixed_size_chunking(text, chunk_size=100)
    print_chunks("策略 1: 固定长度分块 (chunk_size=100)", chunks1)

    # ---- 策略 2：按句子分块 ----
    # 每 2 个句子合并成一个块，保留句子完整性
    chunks2 = sentence_chunking(text, sentences_per_chunk=2)
    print_chunks("策略 2: 按句子分块 (2 句/块)", chunks2)

    # ---- 策略 3：按段落分块 ----
    # 按空行分段，超长段落自动按句子二次切分，上限 200 字符
    chunks3 = paragraph_chunking(text, max_chars=200)
    print_chunks("策略 3: 按段落分块 (max_chars=200)", chunks3)

    # ---- 策略 4：滑动窗口分块 ----
    # 每块 120 字符，相邻块重叠 30 字符，保护边界上下文
    chunks4 = sliding_window_chunking(text, chunk_size=120, overlap=30)
    print_chunks("策略 4: 滑动窗口分块 (chunk_size=120, overlap=30)", chunks4)

    # ---- 总结对比 ----
    print("\n" + "▇" * 70)
    print("▇  策略对比总结")
    print("▇" * 70)
    print(f"  固定长度分块:   {len(chunks1)} 块 | 实现最简单，但会切断句子")
    print(f"  按句子分块:     {len(chunks2)} 块 | 保留句子完整，但块大小不均")
    print(f"  按段落分块:     {len(chunks3)} 块 | 语义最完整，适合结构化文档")
    print(f"  滑动窗口分块:   {len(chunks4)} 块 | 有重叠保护边界，RAG 最常用")
    print("\n  提示: 实际 RAG 项目中，通常会使用 LangChain / LlamaIndex 等框架")
    print("        提供的更完善的 Splitter（见 chunking_with_langchain.py）")
    print("=" * 70 + "\n")


# Python 的标准入口写法：
# 当本文件被直接运行（python chunking_basics.py）时，执行 main()；
# 当本文件被 import 时，不执行 main()，只暴露分块函数供外部调用。
if __name__ == "__main__":
    main()
