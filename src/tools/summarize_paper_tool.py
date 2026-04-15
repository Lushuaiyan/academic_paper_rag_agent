# summarize_paper_tool.py
"""
LangChain 工具：论文自动总结与报告生成

提供两个工具：
- summarize_paper: 对已入库的论文生成总结报告
- summarize_paper_from_html: 直接从 HTML 文件生成总结报告（不存入向量库）
"""

import os
import logging
from typing import Optional, List

from langchain_core.tools import tool
from langchain_core.documents import Document

from ..data_process.html_chunks import EnhancedArxivHTMLParser
from ..rag.vector_store import PaperVectorStore
from ..agent.config import AgentConfig
from .paper_summarizer import (
    PaperSummarizer,
    ReportGenerator,
    group_chunks_by_section,
)

logger = logging.getLogger(__name__)


@tool
def summarize_paper(
    paper_id: str,
    persist_directory: str = AgentConfig.CHROMA_PERSIST_DIR,
    collection_name: str = "papers",
    output_dir: str = "./reports",
    force_regenerate: bool = False,
) -> str:
    """
    对已存入向量库的论文生成结构化总结报告（Markdown格式）。

    工具会从向量库中提取论文的所有分块，自动识别章节（摘要、引言、方法、实验、结论等），
    并调用大模型为每个章节生成精炼摘要，最后组合成报告保存到本地。

    Args:
        paper_id (str): 论文的唯一标识（如 arXiv ID）。
        persist_directory (str, optional): 向量库目录，默认使用配置中的 CHROMA_PERSIST_DIR。
        collection_name (str, optional): 向量库集合名称，默认为 'papers'。
        output_dir (str, optional): 报告输出目录，默认为 './reports'。
        force_regenerate (bool, optional): 是否强制重新生成（即使已存在报告文件），默认为 False。

    Returns:
        str: 操作结果描述，包含报告保存路径。
    """
    logger.info(f"开始为论文 {paper_id} 生成总结报告")

    # 1. 从向量库获取论文分块
    try:
        vector_store = PaperVectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
        chunks = vector_store.get_paper_chunks(paper_id, sort_by_index=True)
    except Exception as e:
        return f"从向量库读取论文失败: {str(e)}"

    if not chunks:
        return f"未在向量库中找到论文 {paper_id}，请先使用 ingest_paper_tool 导入。"

    # 2. 检查是否已存在报告（若不允许强制重新生成）
    report_path = os.path.join(output_dir, f"{paper_id}_summary.md")
    if not force_regenerate and os.path.exists(report_path):
        return f"报告已存在: {report_path}\n如需重新生成，请设置 force_regenerate=True。"

    # 3. 章节分组
    section_groups = group_chunks_by_section(chunks)
    logger.info(f"论文共分为 {len(section_groups)} 个章节组")

    # 4. 初始化总结器并生成摘要
    summarizer = PaperSummarizer(
        llm_model=AgentConfig.DEEPSEEK_MODEL,
        llm_api_key=AgentConfig.DEEPSEEK_API_KEY,
        llm_base_url=AgentConfig.DEEPSEEK_BASE_URL,
        temperature=AgentConfig.TEMPERATURE,
    )
    summaries = summarizer.summarize_all(section_groups)

    if not summaries:
        return "摘要生成失败，所有章节均未产生有效摘要。"

    # 5. 生成并保存报告
    report_gen = ReportGenerator(output_dir=output_dir)
    markdown = report_gen.generate_markdown(
        paper_id=paper_id,
        chunks=chunks,
        section_groups=section_groups,
        summaries=summaries,
    )
    saved_path = report_gen.save_report(paper_id, markdown)

    # 6. 返回结果
    title = vector_store.get_paper_title(paper_id) or "未知标题"
    summary_count = len(summaries)
    return (
        f"✅ 成功为论文 '{title}' (ID: {paper_id}) 生成总结报告。\n"
        f"共处理 {summary_count} 个章节，报告已保存至:\n{saved_path}"
    )


@tool
def summarize_paper_from_html(
    html_file_path: str,
    paper_id: Optional[str] = None,
    output_dir: str = "./reports",
    chunk_size: int = 512,
    chunk_overlap: int = 60,
) -> str:
    """
    直接从 arXiv HTML 文件生成论文总结报告（不依赖向量库）。

    适用于尚未入库或临时分析单篇论文的场景。

    Args:
        html_file_path (str): HTML 论文文件路径。
        paper_id (str, optional): 论文标识，若不提供则从 HTML 中自动提取。
        output_dir (str, optional): 报告输出目录，默认为 './reports'。
        chunk_size (int, optional): 分块大小，默认为 512。
        chunk_overlap (int, optional): 分块重叠，默认为 60。

    Returns:
        str: 操作结果描述。
    """
    if not os.path.isfile(html_file_path):
        return f"错误：文件不存在 - {html_file_path}"

    logger.info(f"开始解析 HTML 文件: {html_file_path}")

    # 1. 解析 HTML 并分块
    try:
        with open(html_file_path, "r", encoding="utf-8") as f:
            html_content = f.read()
    except Exception as e:
        return f"读取 HTML 文件失败: {str(e)}"

    try:
        parser = EnhancedArxivHTMLParser(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_chunk_tokens=50,
        )
        chunks: List[Document] = parser.parse_and_chunk(html_content)
    except Exception as e:
        return f"解析 HTML 失败: {str(e)}"

    if not chunks:
        return "解析完成，但未生成任何有效分块，无法生成总结。"

    # 2. 确定 paper_id
    if paper_id is None:
        meta = chunks[0].metadata
        paper_id = meta.get("arxiv_id")
        if not paper_id:
            import time
            paper_id = f"unknown_{int(time.time())}"
            logger.warning(f"未找到 arXiv ID，使用生成 ID: {paper_id}")

    # 3. 章节分组
    section_groups = group_chunks_by_section(chunks)
    logger.info(f"论文共分为 {len(section_groups)} 个章节组")

    # 4. 生成摘要
    summarizer = PaperSummarizer(
        llm_model=AgentConfig.DEEPSEEK_MODEL,
        llm_api_key=AgentConfig.DEEPSEEK_API_KEY,
        llm_base_url=AgentConfig.DEEPSEEK_BASE_URL,
        temperature=AgentConfig.TEMPERATURE,
    )
    summaries = summarizer.summarize_all(section_groups)

    if not summaries:
        return "摘要生成失败，所有章节均未产生有效摘要。"

    # 5. 生成并保存报告
    report_gen = ReportGenerator(output_dir=output_dir)
    markdown = report_gen.generate_markdown(
        paper_id=paper_id,
        chunks=chunks,
        section_groups=section_groups,
        summaries=summaries,
    )
    saved_path = report_gen.save_report(paper_id, markdown)

    title = chunks[0].metadata.get("title", "未知标题")
    return (
        f"✅ 成功为论文 '{title}' (ID: {paper_id}) 生成总结报告。\n"
        f"报告已保存至:\n{saved_path}"
    )


# 导出工具列表
SUMMARIZE_TOOLS = [summarize_paper, summarize_paper_from_html]