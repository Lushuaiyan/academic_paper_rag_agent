# paper_ingestion_tool.py
"""
LangChain Tool：将 arXiv HTML 论文解析、分块、向量化并存入向量库。
支持可选自动生成总结报告。
"""

import os
import logging
from typing import Optional

from langchain_core.tools import tool
from langchain_core.documents import Document

from ..data_process.html_chunks import EnhancedArxivHTMLParser
from ..rag.embedder import OllamaBGEMM3Embedder
from ..rag.vector_store import PaperVectorStore
from ..agent.config import AgentConfig

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@tool
def ingest_paper_tool(
    file_path: str,
    paper_id: Optional[str] = None,
    persist_directory: str = AgentConfig.CHROMA_PERSIST_DIR,
    collection_name: str = "papers",
    chunk_size: int = 512,
    chunk_overlap: int = 60,
    min_chunk_tokens: int = 50,
    auto_summarize: bool = False,          # 新增：是否自动生成总结报告
    report_output_dir: str = AgentConfig.REPORT_OUTPUT_DIR,  # 新增：报告输出目录
) -> str:
    """
    将一篇 arXiv HTML 论文解析、分块、向量化并存入 ChromaDB 向量库。
    可选自动生成结构化总结报告。

    Args:
        file_path: HTML 论文文件的路径。
        paper_id: 论文唯一标识（如 arXiv ID）。若未提供，将自动从 HTML 中提取。
        persist_directory: ChromaDB 持久化目录，默认为配置中的 CHROMA_PERSIST_DIR。
        collection_name: 向量库集合名称，默认为 'papers'。
        chunk_size: 分块大小（token 数），默认为 512。
        chunk_overlap: 分块重叠 token 数，默认为 60。
        min_chunk_tokens: 最小分块 token 数，低于此值的块将被丢弃，默认为 50。
        auto_summarize: 是否在入库后自动生成总结报告，默认为 False。
        report_output_dir: 总结报告输出目录，默认为配置中的 REPORT_OUTPUT_DIR。

    Returns:
        操作结果描述字符串。
    """
    # 1. 读取 HTML 文件内容
    if not os.path.isfile(file_path):
        return f"错误：文件不存在 - {file_path}"
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            html_content = f.read()
    except Exception as e:
        return f"读取 HTML 文件失败: {str(e)}"

    # 2. 解析 HTML 并分块
    logger.info(f"开始解析 HTML 论文: {file_path}")
    try:
        parser = EnhancedArxivHTMLParser(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_chunk_tokens=min_chunk_tokens
        )
        docs: list[Document] = parser.parse_and_chunk(html_content)
    except Exception as e:
        return f"解析 HTML 论文失败: {str(e)}"

    if not docs:
        return "解析完成，但未生成任何有效分块（可能内容过短或全是噪音）。"

    # 3. 提取或确定 paper_id
    if paper_id is None:
        meta = docs[0].metadata
        paper_id = meta.get("arxiv_id")
        if not paper_id:
            base = os.path.basename(file_path)
            paper_id = os.path.splitext(base)[0]
            logger.warning(f"未找到 arXiv ID，使用文件名作为 paper_id: {paper_id}")

    # 4. 初始化嵌入模型
    try:
        embedder = OllamaBGEMM3Embedder()
    except Exception as e:
        return f"初始化 Ollama 嵌入模型失败（请确保 Ollama 服务运行且已拉取 bge-m3:567m）: {str(e)}"

    # 5. 向量化所有分块
    logger.info(f"开始向量化，共 {len(docs)} 个分块")
    try:
        texts, metadatas, embeddings = embedder.embed_paper_documents(docs)
    except Exception as e:
        return f"向量化过程失败: {str(e)}"

    # 6. 存入向量库
    logger.info(f"开始存入向量库，目录: {persist_directory}, 集合: {collection_name}")
    try:
        vector_store = PaperVectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_function=embedder.embeddings
        )
        vector_store.add_paper(
            paper_id=paper_id,
            texts=texts,
            metadatas=metadatas,
            embeddings=embeddings
        )
    except Exception as e:
        return f"存入向量库失败: {str(e)}"

    # 7. 获取标题
    title = vector_store.get_paper_title(paper_id) or "未知标题"
    base_msg = (
        f"成功处理论文 '{title}' (ID: {paper_id})\n"
        f"共生成 {len(docs)} 个分块，已存入向量库 '{collection_name}'。"
    )

    # 8. 自动总结（如果开启）
    if auto_summarize:
        logger.info(f"开始自动生成总结报告: {paper_id}")
        try:
            # 动态导入避免循环依赖
            from ..tools.summarize_paper_tool import summarize_paper
            # 调用总结工具
            summary_result = summarize_paper.invoke({
                "paper_id": paper_id,
                "persist_directory": persist_directory,
                "collection_name": collection_name,
                "output_dir": report_output_dir,
                "force_regenerate": True,
            })
            base_msg += f"\n\n📝 自动总结报告：\n{summary_result}"
        except Exception as e:
            base_msg += f"\n\n⚠️ 自动总结失败: {str(e)}"

    return base_msg


# 直接处理 HTML 字符串的变体工具（同样增加自动总结选项）
@tool
def ingest_paper_from_html_string_tool(
    html_content: str,
    paper_id: Optional[str] = None,
    persist_directory: str = AgentConfig.CHROMA_PERSIST_DIR,
    collection_name: str = "papers",
    chunk_size: int = 512,
    chunk_overlap: int = 60,
    min_chunk_tokens: int = 50,
    auto_summarize: bool = False,
    report_output_dir: str = AgentConfig.REPORT_OUTPUT_DIR,
) -> str:
    """
    功能与 ingest_paper_tool 相同，但直接接受 HTML 字符串而非文件路径。
    """
    logger.info("开始解析 HTML 字符串")
    try:
        parser = EnhancedArxivHTMLParser(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_chunk_tokens=min_chunk_tokens
        )
        docs: list[Document] = parser.parse_and_chunk(html_content)
    except Exception as e:
        return f"解析 HTML 论文失败: {str(e)}"

    if not docs:
        return "解析完成，但未生成任何有效分块。"

    if paper_id is None:
        meta = docs[0].metadata
        paper_id = meta.get("arxiv_id")
        if not paper_id:
            import time
            paper_id = f"unknown_{int(time.time())}"
            logger.warning(f"未找到 arXiv ID，使用生成 ID: {paper_id}")

    try:
        embedder = OllamaBGEMM3Embedder()
    except Exception as e:
        return f"初始化嵌入模型失败: {str(e)}"

    logger.info(f"向量化 {len(docs)} 个分块")
    try:
        texts, metadatas, embeddings = embedder.embed_paper_documents(docs)
    except Exception as e:
        return f"向量化失败: {str(e)}"

    try:
        vector_store = PaperVectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_function=embedder.embeddings
        )
        vector_store.add_paper(
            paper_id=paper_id,
            texts=texts,
            metadatas=metadatas,
            embeddings=embeddings
        )
    except Exception as e:
        return f"存入向量库失败: {str(e)}"

    title = vector_store.get_paper_title(paper_id) or "未知标题"
    base_msg = f"成功处理论文 '{title}' (ID: {paper_id})，共 {len(docs)} 个分块。"

    if auto_summarize:
        logger.info(f"开始自动生成总结报告: {paper_id}")
        try:
            from ..tools.summarize_paper_tool import summarize_paper
            summary_result = summarize_paper.invoke({
                "paper_id": paper_id,
                "persist_directory": persist_directory,
                "collection_name": collection_name,
                "output_dir": report_output_dir,
                "force_regenerate": True,
            })
            base_msg += f"\n\n📝 自动总结报告：\n{summary_result}"
        except Exception as e:
            base_msg += f"\n\n⚠️ 自动总结失败: {str(e)}"

    return base_msg


TOOLS = [ingest_paper_tool, ingest_paper_from_html_string_tool]