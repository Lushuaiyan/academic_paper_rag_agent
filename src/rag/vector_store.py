# vector_store.py
"""
向量库模块：基于 ChromaDB 持久化存储论文向量数据。
提供论文级别的增、删、查功能。
使用示例：
    store = PaperVectorStore(persist_directory="./chroma_db")
    # 添加论文
    store.add_paper(paper_id="arxiv_1234.5678", texts=texts, metadatas=metadatas, embeddings=embeddings, title="My Paper Title")
    # 删除论文
    store.delete_paper(paper_id="arxiv_1234.5678")
    # 检索
    results = store.search("attention mechanism", k=5)
    # 查询单篇论文的所有分块
    chunks = store.get_paper_chunks("arxiv_1234.5678")
    # 获取所有论文ID与标题的映射
    mapping = store.get_paper_mapping()
"""
import os
import json
import logging
import tempfile
from typing import List, Dict, Any, Optional, Union
from uuid import uuid4

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class PaperVectorStore:
    """
    论文向量存储管理类，内部使用 ChromaDB 作为持久化后端。
    通过 paper_id 字段实现论文级别的删除，并自动维护 paper_id -> title 的映射表。
    """

    def __init__(
        self,
        persist_directory: str,
        collection_name: str = "papers",
        embedding_function: Optional[Any] = None,
    ):
        """
        Args:
            persist_directory: ChromaDB 持久化目录路径
            collection_name: 集合名称
            embedding_function: 嵌入函数实例（用于后续查询时的向量化），
                                添加时可直接传入已计算好的向量，故此处可传 None。
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.embedding_function = embedding_function

        # 确保持久化目录存在
        os.makedirs(persist_directory, exist_ok=True)

        # 初始化 Chroma 客户端（使用持久化设置）
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )

        # 获取或创建集合
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # 使用余弦相似度
        )

        # 为了兼容 LangChain 的 Document 接口，同时保留一个 LangChain Chroma 包装器（可选）
        if embedding_function is not None:
            self.langchain_store = Chroma(
                client=self.client,
                collection_name=collection_name,
                embedding_function=embedding_function,
                persist_directory=persist_directory,
            )
        else:
            self.langchain_store = None

        # 映射文件路径
        self.mapping_file = os.path.join(persist_directory, "paper_title_mapping.json")
        self._load_mapping()

    # -------------------- 映射表维护 --------------------
    def _load_mapping(self) -> None:
        """从磁盘加载 paper_id -> title 映射表。"""
        if os.path.exists(self.mapping_file):
            try:
                with open(self.mapping_file, "r", encoding="utf-8") as f:
                    self.paper_mapping: Dict[str, str] = json.load(f)
                logger.info(f"加载映射表成功，共 {len(self.paper_mapping)} 条记录")
            except Exception as e:
                logger.error(f"加载映射表失败: {e}")
                self.paper_mapping = {}
        else:
            self.paper_mapping = {}
            logger.info("未找到映射表文件，初始化为空")

    def _save_mapping(self) -> None:
        """将当前映射表原子写入磁盘（先写临时文件再替换）。"""
        try:
            # 写入临时文件
            fd, temp_path = tempfile.mkstemp(dir=self.persist_directory, suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.paper_mapping, f, ensure_ascii=False, indent=2)
            # 原子替换
            os.replace(temp_path, self.mapping_file)
            logger.debug(f"映射表已保存，共 {len(self.paper_mapping)} 条记录")
        except Exception as e:
            logger.error(f"保存映射表失败: {e}")

    def get_paper_mapping(self) -> Dict[str, str]:
        """返回 paper_id -> title 映射表的副本。"""
        return self.paper_mapping.copy()

    def get_paper_title(self, paper_id: str) -> Optional[str]:
        """获取指定论文的标题，若不存在则返回 None。"""
        return self.paper_mapping.get(paper_id)

    def get_all_paper_ids(self) -> List[str]:
        """获取所有已存储论文的 ID 列表。"""
        return list(self.paper_mapping.keys())

    def rebuild_mapping_from_collection(self) -> None:
        """
        从当前向量库中重建映射表。
        遍历集合中所有文档，提取每个 paper_id 对应的标题（从任意一个分块的 metadata 中获取 'title' 字段）。
        注意：这可能会覆盖已有的映射关系，适用于修复不一致情况。
        """
        logger.info("开始从向量库重建映射表...")
        new_mapping = {}
        # 分批次获取所有文档，避免一次性加载过多
        all_ids = self.collection.get()["ids"]
        batch_size = 1000
        for i in range(0, len(all_ids), batch_size):
            batch_ids = all_ids[i:i+batch_size]
            results = self.collection.get(ids=batch_ids, include=["metadatas"])
            if results["metadatas"]:
                for meta in results["metadatas"]:
                    pid = meta.get("paper_id")
                    title = meta.get("title")  # 假设 metadata 中有 title 字段
                    if pid and title:
                        new_mapping[pid] = title
                    elif pid and pid not in new_mapping:
                        # 如果没有 title 字段，用空字符串占位
                        new_mapping[pid] = ""
        self.paper_mapping = new_mapping
        self._save_mapping()
        logger.info(f"重建映射表完成，共 {len(self.paper_mapping)} 篇论文")

    # -------------------- 核心 CRUD --------------------
    def add_paper(
        self,
        paper_id: str,
        texts: List[str],
        metadatas: List[Dict[str, Any]],
        embeddings: List[List[float]],
        title: Optional[str] = None,
        batch_size: int = 100,
    ) -> None:
        """
        添加一篇论文的所有分块到向量库。
        若论文已存在，会先删除旧数据再添加新数据，避免重复累积。
        Args:
            paper_id: 论文唯一标识（如 arXiv ID 或自定义 ID）
            texts: 分块文本列表
            metadatas: 每个分块对应的元数据字典列表（长度与 texts 一致）
            embeddings: 每个分块对应的向量列表（长度与 texts 一致）
            title: 论文标题。若不提供，则尝试从 metadatas[0] 中获取 "title" 字段；若仍失败，则映射表中标题设为空字符串。
            batch_size: 分批添加的大小
        """
        if not texts:
            logger.warning(f"论文 {paper_id} 没有文本内容，跳过添加")
            return

        # 确保列表长度一致
        if not (len(texts) == len(metadatas) == len(embeddings)):
            raise ValueError("texts, metadatas, embeddings 长度必须一致")

        # 获取标题
        if title is None:
            # 尝试从第一个分块的元数据中提取 title
            if metadatas and "title" in metadatas[0]:
                title = metadatas[0]["title"]
            else:
                title = ""
                logger.warning(f"论文 {paper_id} 未提供标题，映射表中将存储空字符串")

        # 先删除旧数据（包括旧映射条目）
        self.delete_paper(paper_id)

        # 为每个分块添加 paper_id 和 chunk_index 元数据
        for idx, meta in enumerate(metadatas):
            meta["paper_id"] = paper_id
            meta["chunk_index"] = idx   # 新增索引字段，便于后续排序
            # 确保每个分块都带有标题（可选，便于检索时显示）
            if "title" not in meta:
                meta["title"] = title

        total = len(texts)
        logger.info(f"开始添加论文 {paper_id}（{title}），共 {total} 个分块")

        for i in range(0, total, batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_metadatas = metadatas[i : i + batch_size]
            batch_embeddings = embeddings[i : i + batch_size]

            # 生成唯一 ID（基于 paper_id 和分块索引，避免重复插入）
            batch_ids = [
                f"{paper_id}_chunk_{j}" for j in range(i, i + len(batch_texts))
            ]

            self.collection.add(
                ids=batch_ids,
                documents=batch_texts,
                metadatas=batch_metadatas,
                embeddings=batch_embeddings,
            )
            logger.debug(f"已添加批次 {i//batch_size + 1}/{(total-1)//batch_size + 1}")

        # 更新映射表并持久化
        self.paper_mapping[paper_id] = title
        self._save_mapping()
        logger.info(f"论文 {paper_id} 添加完成，映射表已更新")

    def delete_paper(self, paper_id: str) -> None:
        """
        删除指定论文的所有分块，并同步删除映射表中的条目。
        Args:
            paper_id: 要删除的论文 ID
        """
        # 通过 metadata 过滤获取该论文的所有文档 ID
        results = self.collection.get(
            where={"paper_id": paper_id},
            include=[]  # 仅需 ID
        )
        ids_to_delete = results.get("ids", [])
        if ids_to_delete:
            self.collection.delete(ids=ids_to_delete)
            logger.info(f"已删除论文 {paper_id} 的 {len(ids_to_delete)} 个分块")
        else:
            logger.warning(f"未找到论文 {paper_id} 的文档，删除操作无效")

        # 无论向量库中是否存在，都从映射表中删除该条目
        if paper_id in self.paper_mapping:
            del self.paper_mapping[paper_id]
            self._save_mapping()
            logger.info(f"映射表中已移除论文 {paper_id}")
        else:
            logger.debug(f"映射表中不存在论文 {paper_id}，无需移除")

    # -------------------- 检索与查询 --------------------
    def search(
        self,
        query: Union[str, List[float]],
        k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """
        检索与查询最相似的文档。
        Args:
            query: 查询文本（需配合 embedding_function）或直接传入查询向量
            k: 返回结果数量
            filter_metadata: 元数据过滤条件（Chroma where 格式）
        Returns:
            LangChain Document 列表
        """
        if self.langchain_store is None:
            raise ValueError(
                "检索功能需要 embedding_function，请在初始化时传入。"
                "如果仅需通过向量查询，请使用 search_by_vector 方法。"
            )
        return self.langchain_store.similarity_search(
            query=query, k=k, filter=filter_metadata
        )

    def search_by_vector(
        self,
        embedding: List[float],
        k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """
        使用查询向量直接检索（不依赖 embedding_function）。
        Args:
            embedding: 查询向量
            k: 返回结果数量
            filter_metadata: 元数据过滤条件
        Returns:
            LangChain Document 列表
        """
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=k,
            where=filter_metadata,
            include=["documents", "metadatas", "distances"],
        )
        docs = []
        if results["documents"] and results["documents"][0]:
            for doc_text, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                meta["score"] = 1 - dist  # cosine distance -> similarity
                docs.append(Document(page_content=doc_text, metadata=meta))
        return docs

    def get_paper_chunks(
        self, paper_id: str, sort_by_index: bool = True
    ) -> List[Document]:
        """
        查询指定论文的所有分块。
        Args:
            paper_id: 论文唯一标识
            sort_by_index: 是否按分块索引排序（需要元数据中包含 chunk_index 字段）
        Returns:
            LangChain Document 列表，每个 Document 的 metadata 中包含原始元数据及 paper_id、chunk_index（如果有）
        """
        results = self.collection.get(
            where={"paper_id": paper_id},
            include=["documents", "metadatas"]
        )
        ids = results.get("ids", [])
        documents = results.get("documents", [])
        metadatas = results.get("metadatas", [])

        docs = []
        for doc_id, doc_text, meta in zip(ids, documents, metadatas):
            # 保留原始元数据，并将文档 ID 存入 metadata 便于调试（可选）
            meta["_id"] = doc_id
            docs.append(Document(page_content=doc_text, metadata=meta))

        if sort_by_index and docs:
            # 优先使用元数据中的 chunk_index 排序
            if all("chunk_index" in doc.metadata for doc in docs):
                docs.sort(key=lambda d: d.metadata["chunk_index"])
            else:
                # 降级方案：从文档 ID 中解析 chunk 索引（假设格式为 {paper_id}_chunk_{数字}）
                logger.warning("部分分块缺少 chunk_index 字段，尝试从 ID 解析排序")
                def extract_index(doc):
                    try:
                        # ID 格式: paper_id_chunk_123
                        return int(doc.metadata["_id"].split("_chunk_")[-1])
                    except (ValueError, IndexError):
                        return 0
                docs.sort(key=extract_index)

        logger.info(f"查询论文 {paper_id} 共 {len(docs)} 个分块")
        return docs

    def get_collection_stats(self) -> Dict[str, Any]:
        """获取集合统计信息"""
        return {
            "name": self.collection_name,
            "count": self.collection.count(),
            "metadata": self.collection.metadata,
            "mapping_size": len(self.paper_mapping),
        }