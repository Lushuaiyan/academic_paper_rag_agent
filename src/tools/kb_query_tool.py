# kb_query_tool.py
"""
LangChain 工具：从向量库中检索论文片段并生成回答（RAG）。

使用示例：
    from kb_query_tool import query_knowledge_base
    result = query_knowledge_base.invoke({
        "question": "什么是 Scaled Dot-Product Attention？",
        "top_k": 5
    })
"""

import os
import logging
from typing import Optional, List, Dict, Any

from langchain_core.tools import tool
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

# 导入项目内部模块（根据实际包结构调整）
from ..rag.embedder import OllamaBGEMM3Embedder
from ..rag.vector_store import PaperVectorStore
from ..agent.config import AgentConfig

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class KnowledgeBaseRAG:
    """
    知识库检索增强生成器，负责：
    1. 向量化用户问题
    2. 在向量库中检索相似论文分块
    3. 将检索到的上下文与问题组合成提示词
    4. 调用大模型生成最终回答
    """

    def __init__(
        self,
        persist_directory: str = AgentConfig.CHROMA_PERSIST_DIR,
        collection_name: str = "papers",
        llm_model: str = AgentConfig.DEEPSEEK_MODEL,
        llm_api_key: str = AgentConfig.DEEPSEEK_API_KEY,
        llm_base_url: str = AgentConfig.DEEPSEEK_BASE_URL,
        llm_temperature: float = AgentConfig.TEMPERATURE,
        embed_model: str = "bge-m3:567m",
        embed_base_url: str = AgentConfig.OLLAMA_BASE_URL,
    ):
        """
        初始化 RAG 组件。

        Args:
            persist_directory: ChromaDB 持久化目录。
            collection_name: 向量库集合名称。
            llm_model: 大语言模型名称（DeepSeek）。
            llm_api_key: DeepSeek API 密钥。
            llm_base_url: DeepSeek API 地址。
            llm_temperature: 生成温度。
            embed_model: Ollama 嵌入模型名称。
            embed_base_url: Ollama 服务地址。
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name

        # 初始化嵌入模型
        self.embedder = OllamaBGEMM3Embedder(
            model=embed_model,
            base_url=embed_base_url
        )

        # 初始化向量库（需要嵌入函数以支持文本检索，但我们使用向量检索，故可不传 embedding_function）
        self.vector_store = PaperVectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_function=self.embedder.embeddings  # 可选，用于文本检索
        )

        # 初始化大语言模型
        self.llm = ChatOpenAI(
            model=llm_model,
            openai_api_key=llm_api_key,
            openai_api_base=llm_base_url,
            temperature=llm_temperature,
            streaming=False,
        )

        logger.info("KnowledgeBaseRAG 初始化完成")

    def retrieve(self, question: str, top_k: int = 5) -> List[Document]:
        """
        根据问题检索相关文档分块。

        Args:
            question: 用户问题。
            top_k: 返回最相似的 top_k 个分块。

        Returns:
            LangChain Document 列表。
        """
        # 向量化问题
        query_vector = self.embedder.embed_query(question)

        # 使用向量检索
        docs = self.vector_store.search_by_vector(
            embedding=query_vector,
            k=top_k
        )
        logger.info(f"检索到 {len(docs)} 个相关分块")
        return docs

    def generate_answer(self, question: str, context_docs: List[Document]) -> str:
        """
        基于检索到的上下文生成回答。

        Args:
            question: 用户问题。
            context_docs: 检索到的文档列表。

        Returns:
            生成的回答文本。
        """
        if not context_docs:
            return "未在知识库中找到相关论文内容，无法回答该问题。"

        # 构建上下文文本
        context_parts = []
        for i, doc in enumerate(context_docs, 1):
            title = doc.metadata.get("title", "未知标题")
            section = " > ".join(doc.metadata.get("section_path", []))
            source_info = f"[来源 {i}] 论文: {title}"
            if section:
                source_info += f" | 章节: {section}"
            context_parts.append(f"{source_info}\n{doc.page_content}")

        context_text = "\n\n---\n\n".join(context_parts)

        # 构建提示词
        prompt = f"""你是一个科研助手，请基于以下从论文中检索到的内容回答用户的问题。如果内容不足以回答问题，请如实说明。

检索到的论文内容：
{context_text}

用户问题：{question}

请用专业、清晰的语言回答，并适当引用来源（如“根据论文[来源 X]...”）。"""

        # 调用大模型生成回答
        response = self.llm.invoke(prompt)
        return response.content


# 全局单例（可选，避免重复初始化）
_rag_instance: Optional[KnowledgeBaseRAG] = None


def get_rag() -> KnowledgeBaseRAG:
    """获取 RAG 单例实例。"""
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = KnowledgeBaseRAG()
    return _rag_instance


@tool
def query_knowledge_base(
    question: str,
    top_k: int = 5,
    persist_directory: str = AgentConfig.CHROMA_PERSIST_DIR,
    collection_name: str = "papers",
) -> str:
    """
    从已存入向量库的论文中检索相关内容，并基于检索结果回答用户的问题。

    适用场景：
    - 用户询问已入库论文的具体内容、方法、结论等。
    - 用户需要跨论文的综合性解答（工具会自动检索最相关的多个片段）。

    注意：该工具仅能回答向量库中已有论文的内容，若未入库论文请先使用 ingest_paper_tool 导入。

    Args:
        question (str): 用户想要询问的具体问题。
        top_k (int, optional): 检索返回的相关片段数量，默认为 5。
        persist_directory (str, optional): 向量库目录，默认为配置中的 CHROMA_PERSIST_DIR。
        collection_name (str, optional): 向量库集合名称，默认为 'papers'。

    Returns:
        str: 基于检索内容生成的回答。
    """
    if not question or not question.strip():
        return "错误：问题不能为空。"

    logger.info(f"收到知识库查询: {question}")

    try:
        # 创建 RAG 实例（使用传入的参数覆盖默认值）
        rag = KnowledgeBaseRAG(
            persist_directory=persist_directory,
            collection_name=collection_name,
        )

        # 检索相关文档
        docs = rag.retrieve(question, top_k=top_k)
        if not docs:
            return "在知识库中没有找到与问题相关的内容。请先导入相关论文或尝试更宽泛的提问。"

        # 生成回答
        answer = rag.generate_answer(question, docs)
        return answer

    except Exception as e:
        logger.error(f"知识库查询失败: {e}", exc_info=True)
        return f"查询过程中发生错误: {str(e)}"


# 可选：提供一个更灵活的查询工具，允许指定过滤条件
@tool
def query_paper_by_id(
    paper_id: str,
    question: Optional[str] = None,
    persist_directory: str = AgentConfig.CHROMA_PERSIST_DIR,
    collection_name: str = "papers",
) -> str:
    """
    查询特定论文的全部内容或针对该论文提问。

    若只提供 paper_id，则返回论文的摘要信息（标题、作者、摘要等）。
    若同时提供 question，则仅从该论文的内容中检索并回答该问题。

    Args:
        paper_id (str): 论文的唯一标识（如 arXiv ID）。
        question (str, optional): 针对该论文的具体问题。若不提供，则返回论文基本信息。
        persist_directory (str, optional): 向量库目录。
        collection_name (str, optional): 集合名称。

    Returns:
        str: 回答或论文摘要。
    """
    logger.info(f"查询论文 {paper_id}，问题: {question}")

    try:
        rag = KnowledgeBaseRAG(
            persist_directory=persist_directory,
            collection_name=collection_name,
        )

        # 获取论文所有分块（已按索引排序）
        chunks = rag.vector_store.get_paper_chunks(paper_id, sort_by_index=True)
        if not chunks:
            return f"未在知识库中找到论文 {paper_id}。"

        if question is None:
            # 返回论文摘要信息
            meta = chunks[0].metadata
            title = meta.get("title", "未知标题")
            authors = ", ".join(meta.get("authors", []))
            abstract = meta.get("abstract", "无摘要")
            arxiv_id = meta.get("arxiv_id", paper_id)
            chunk_count = len(chunks)

            summary = (
                f"论文标题: {title}\n"
                f"arXiv ID: {arxiv_id}\n"
                f"作者: {authors}\n"
                f"摘要: {abstract}\n"
                f"总分块数: {chunk_count}"
            )
            return summary
        else:
            # 针对该论文检索相关片段
            query_vector = rag.embedder.embed_query(question)

            # 使用向量检索，并限定 paper_id
            docs = rag.vector_store.search_by_vector(
                embedding=query_vector,
                k=5,
                filter_metadata={"paper_id": paper_id}
            )
            if not docs:
                return f"在论文 {paper_id} 中未找到与问题相关的内容。"

            answer = rag.generate_answer(question, docs)
            return answer

    except Exception as e:
        logger.error(f"查询论文失败: {e}", exc_info=True)
        return f"查询过程中发生错误: {str(e)}"


# 导出工具列表（便于在 agent/tools.py 中统一收集）
KB_TOOLS = [query_knowledge_base, query_paper_by_id]


if __name__ == "__main__":
    # 简单测试
    test_question = "什么是注意力机制？"
    result = query_knowledge_base.invoke({"question": test_question, "top_k": 3})
    print("=== 工具返回结果 ===")
    print(result)