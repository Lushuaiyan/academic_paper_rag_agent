# embedder.py
"""
向量化模块：通过 Ollama 调用本地 BGE-M3:567m 模型将文本转化为向量。
使用示例：
    embedder = OllamaBGEMM3Embedder()
    texts = ["Hello world", "Another sentence"]
    vectors = embedder.embed_texts(texts)
    # 处理 Document 对象列表
    texts, metadatas, vectors = embedder.embed_paper_documents(docs)
    # 处理用户查询
    query_vector = embedder.embed_query("用户的问题")
"""
import logging
from typing import List, Tuple, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

logger = logging.getLogger(__name__)


class OllamaBGEMM3Embedder:
    """
    本地 Ollama BGE-M3 嵌入模型封装。
    默认使用 bge-m3:567m 模型，向量维度为 1024。
    """

    def __init__(
        self,
        model: str = "bge-m3:567m",          # 使用 567m 版本
        base_url: str = "http://localhost:11434",
        batch_size: int = 100,
        **kwargs
    ):
        """
        初始化 Ollama 嵌入模型。

        Args:
            model: Ollama 模型名称，默认为 bge-m3:567m
            base_url: Ollama 服务地址，默认为本地 11434 端口
            batch_size: 批量处理大小
            **kwargs: 传递给 OllamaEmbeddings 的其他参数
        """
        self.model = model
        self.base_url = base_url
        self.batch_size = batch_size

        # 初始化 OllamaEmbeddings
        try:
            self.embeddings = OllamaEmbeddings(
                model=self.model,
                base_url=self.base_url,
                **kwargs
            )
            logger.info(f"成功初始化本地嵌入模型: {self.model}")
        except Exception as e:
            logger.error(f"初始化 Ollama 嵌入模型失败: {e}")
            raise

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        将文本列表转化为向量列表。

        Args:
            texts: 待向量化的文本列表

        Returns:
            与输入顺序一致的向量列表
        """
        if not texts:
            return []
        logger.info(f"开始向量化 {len(texts)} 条文本（使用模型: {self.model}）")
        vectors = self.embeddings.embed_documents(texts)
        logger.info(f"向量化完成，维度: {len(vectors[0]) if vectors else 0}")
        return vectors

    def embed_query(self, query: str) -> List[float]:
        """
        将用户查询问题转化为向量。

        Args:
            query: 用户输入的查询字符串

        Returns:
            查询文本对应的向量表示
        """
        if not query:
            raise ValueError("查询文本不能为空")
        logger.info("开始向量化...")
        vector = self.embeddings.embed_query(query)
        logger.info(f"查询向量化完成，维度: {len(vector)}")
        return vector

    def embed_paper_documents(
        self, docs: List[Document]
    ) -> Tuple[List[str], List[Dict[str, Any]], List[List[float]]]:
        """
        处理 LangChain Document 列表，提取文本和元数据，并生成向量。

        Args:
            docs: Document 对象列表

        Returns:
            (texts, metadatas, embeddings) 三元组
        """
        texts = []
        metadatas = []
        
        for doc in docs:
            texts.append(doc.page_content)
            # 复制元数据以避免修改原始 Document
            meta = doc.metadata.copy()
            
            # 清洗元数据：将空列表字段替换为 [""] 以满足 ChromaDB 约束
            for key, value in meta.items():
                if isinstance(value, list) and not value:
                    meta[key] = [""]
                    logger.debug(f"已将元数据字段 '{key}' 的空列表替换为 ['']")
            
            metadatas.append(meta)
        
        embeddings = self.embed_texts(texts)
        return texts, metadatas, embeddings


if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(level=logging.INFO)

    # 测试初始化
    embedder = OllamaBGEMM3Embedder()

    # 测试单个查询向量化
    query_vector = embedder.embed_query("这是一个测试问题")
    print(f"查询向量维度: {len(query_vector)}")
    print(f"前5个元素: {query_vector[:5]}")

    # 测试多文本向量化
    test_texts = ["Hello world", "Another sentence", "Python 编程"]
    vectors = embedder.embed_texts(test_texts)
    print(f"\n共生成 {len(vectors)} 个向量，每个维度: {len(vectors[0])}")