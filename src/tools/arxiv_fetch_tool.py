# arxiv_fetch_tool.py
"""
LangChain 工具：arXiv 论文搜索与下载工具

将用户自然语言请求转换为 arXiv 查询，获取论文元数据并下载 PDF/HTML 全文。
使用 @tool 装饰器，可直接集成到 LangChain Agent 中。

依赖安装：
    pip install langchain langchain-ollama arxiv requests
"""

import os
import logging
import time
from typing import Optional, List, Dict, Any

from langchain.tools import tool
from langchain_core.tools import ToolException

# 导入项目已有模块（假设它们在同一目录下）
from ..data_pipeline.get_paper import query_paper
from ..input_process.topic_extraction import TopicExtractor
from ..input_process.query_builder import ArxivQueryBuilder

# 配置日志
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# 常量配置
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
DEFAULT_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MAX_RESULTS = 3
DEFAULT_OUTPUT_LANGUAGE = "english"  # 英文短语更利于 arXiv 检索
NAME_TO_CODE_PATH = "./data/name_to_code.json"  # 分类映射文件路径

# 确保必要的目录存在
os.makedirs("./data/html", exist_ok=True)
os.makedirs("./data/pdf", exist_ok=True)


class ArxivFetchToolError(ToolException):
    """工具执行过程中的自定义异常"""
    pass


@tool
def fetch_arxiv_papers(
    user_request: str,
    max_results: int = DEFAULT_MAX_RESULTS,
    prefer_html: bool = True,
    output_language: str = DEFAULT_OUTPUT_LANGUAGE,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
) -> str:
    """
    根据用户的自然语言请求搜索并下载 arXiv 论文。

    该工具会：
    1. 从用户请求中提取学术主题/领域短语（使用本地 Ollama 小模型）。
    2. 将主题短语转换为符合 arXiv API 的查询字符串（如 "cat:cs.CV AND all:object detection"）。
    3. 调用 arXiv API 获取最新论文，优先尝试下载 HTML 全文，若不可用则回退到 PDF。
    4. 返回获取的论文列表摘要，包括标题、作者、摘要片段、文件类型和本地存储路径。

    Args:
        user_request (str): 用户的自然语言请求，例如 "帮我找一些关于计算机视觉中目标检测的最新论文"。
        max_results (int, optional): 最多返回的论文数量。默认 3。
        prefer_html (bool, optional): 是否优先下载 HTML 版本（仅限 2023 年 12 月后的论文）。默认 True。
        output_language (str, optional): 提取短语的语言，'english' 或 'chinese'。英文检索效果更佳，默认 'english'。
        model (str, optional): Ollama 模型名称。默认 "qwen2.5:1.5b"。
        base_url (str, optional): Ollama 服务地址。默认 "http://localhost:11434"。

    Returns:
        str: 格式化后的论文信息摘要。若未获取到任何论文，返回提示信息。

    Raises:
        ArxivFetchToolError: 当用户请求为空或主题提取/查询构建完全失败时抛出。
    """
    if not user_request or not user_request.strip():
        raise ArxivFetchToolError("用户请求不能为空")

    logger.info(f"接收到论文搜索请求: {user_request}")

    # 1. 主题提取
    try:
        extractor = TopicExtractor(
            model=model,
            output_language=output_language,
            base_url=base_url,
        )
        topic_phrase = extractor.extract(user_request)
        logger.info(f"提取的主题短语: {topic_phrase}")
    except Exception as e:
        raise ArxivFetchToolError(f"主题提取失败: {str(e)}")

    if not topic_phrase:
        raise ArxivFetchToolError("未能从请求中提取到有效主题短语")

    # 2. 构建 arXiv 查询
    try:
        builder = ArxivQueryBuilder(mapping_path=NAME_TO_CODE_PATH)
        query_string = builder.build_query(topic_phrase, language=output_language)
        logger.info(f"构建的 arXiv 查询: {query_string}")
    except FileNotFoundError as e:
        raise ArxivFetchToolError(f"分类映射文件缺失: {str(e)}")
    except Exception as e:
        raise ArxivFetchToolError(f"查询构建失败: {str(e)}")

    if not query_string:
        raise ArxivFetchToolError("生成的查询字符串为空")

    # 3. 调用下载函数
    try:
        papers = query_paper(
            query=query_string,
            max_results=max_results,
            prefer_html=prefer_html,
            concurrent=True,
        )
    except Exception as e:
        raise ArxivFetchToolError(f"arXiv 搜索/下载失败: {str(e)}")

    if not papers:
        return "未找到符合条件的论文。"

    # 4. 格式化返回结果
    summary_lines = [f"成功获取 {len(papers)} 篇论文:\n"]
    for i, paper in enumerate(papers, 1):
        summary_lines.append(f"{i}. 标题: {paper['title']}")
        summary_lines.append(f"   作者: {paper['authors']}")
        summary_lines.append(f"   摘要: {paper['abstract']}")
        summary_lines.append(f"   文件类型: {paper['source_type'].upper()}")
        summary_lines.append(f"   本地路径: {paper['local_path']}\n")

    return "\n".join(summary_lines)


# 可选：提供配置化便捷函数
def create_arxiv_tool(
    model: str = DEFAULT_MODEL,
    max_results: int = DEFAULT_MAX_RESULTS,
    output_language: str = DEFAULT_OUTPUT_LANGUAGE,
    **kwargs
):
    """
    创建配置好的 arXiv 论文获取工具实例。
    便于在 Agent 初始化时自定义参数。
    """
    from functools import partial

    return tool(partial(
        fetch_arxiv_papers.func,
        model=model,
        max_results=max_results,
        output_language=output_language,
        **kwargs
    ))


# 测试代码（直接运行该文件时执行）
if __name__ == "__main__":
    # 测试工具调用
    test_request = "帮我找一些关于大语言模型推理加速的最新论文"
    try:
        result = fetch_arxiv_papers.invoke({"user_request": test_request})
        print("=== 工具返回结果 ===")
        print(result)
    except Exception as e:
        print(f"工具执行出错: {e}")