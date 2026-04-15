import re
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

from langchain_community.document_loaders import PyPDFLoader, UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import tiktoken

# ------------------------------------------------------------
# 元数据定义（与 HTML 处理代码一致）
# ------------------------------------------------------------
@dataclass
class PaperMetadata:
    title: Optional[str] = None
    authors: List[str] = field(default_factory=list)
    abstract: Optional[str] = None
    doi: Optional[str] = None
    journal: Optional[str] = None
    year: Optional[int] = None
    sections: List[str] = field(default_factory=list)


class LangChainPDFPaperParser:
    """
    使用 LangChain 框架处理学术论文 PDF，
    支持基础文本提取和可选的 Unstructured 语义解析。
    """
    def __init__(
        self,
        chunk_size: int = 400,
        chunk_overlap: int = 60,
        use_unstructured: bool = True,
        unstructured_mode: str = "auto"  # "auto", "fast", "hi_res"
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.use_unstructured = use_unstructured
        self.unstructured_mode = unstructured_mode
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        # 二级文本分割器
        self.text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    # --------------------------------------------------------
    # PDF 加载方法
    # --------------------------------------------------------
    def _load_with_pypdf(self, pdf_path: str) -> List[Document]:
        """使用 PyPDFLoader 加载 PDF"""
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        # 为每个页面添加元数据
        for doc in docs:
            doc.metadata["page_num"] = doc.metadata.get("page", 0)
            doc.metadata["source_type"] = "pypdf"
        return docs
    
    def _load_with_unstructured(self, pdf_path: str) -> List[Document]:
        """使用 UnstructuredPDFLoader 加载 PDF，保留更多语义信息"""
        loader = UnstructuredPDFLoader(
            pdf_path,
            mode="elements",  # 返回结构化元素（标题、段落等）
            strategy=self.unstructured_mode
        )
        docs = loader.load()
        for doc in docs:
            doc.metadata["source_type"] = "unstructured"
            # 记录元素类型用于后续处理
            doc.metadata["element_type"] = doc.metadata.get("category", "Unknown")
        return docs
    
    # --------------------------------------------------------
    # 元数据提取（基于 PDF 内嵌信息）
    # --------------------------------------------------------
    def _extract_metadata_from_pdf(self, pdf_path: str, first_page_text: str = "") -> PaperMetadata:
        """
        从 PDF 提取论文元数据。
        注：PDF 内嵌元数据有限，此处尽量从文档内容补充。
        """
        meta = PaperMetadata()
        
        # 尝试从第一页提取标题（假设标题在文档开头，且为单独一行）
        if first_page_text:
            lines = first_page_text.strip().split('\n')
            for line in lines[:10]:  # 检查前10行
                line = line.strip()
                # 标题通常特征：较短（50-200字符）、不含标点句号结尾
                if 20 < len(line) < 200 and not line.endswith('.') and not line.startswith(('Abstract', '摘要')):
                    meta.title = line
                    break
        
        # 尝试从第一页提取摘要（中英文皆支持）
        if first_page_text:
            # 匹配英文摘要
            abstract_match = re.search(
                r'Abstract[\.\s:]*\n?(.*?)(?=\n\s*(?:Introduction|1\.|I\.|关键词|Keywords)|\Z)',
                first_page_text,
                re.IGNORECASE | re.DOTALL
            )
            # 匹配中文摘要
            if not abstract_match:
                abstract_match = re.search(
                    r'摘要[\.\s:]*\n?(.*?)(?=\n\s*(?:引言|1\.|一、|关键词)|\Z)',
                    first_page_text,
                    re.DOTALL
                )
            if abstract_match:
                meta.abstract = abstract_match.group(1).strip()
        
        return meta
    
    # --------------------------------------------------------
    # 主处理流程
    # --------------------------------------------------------
    def parse_and_chunk(self, pdf_path: str) -> List[Document]:
        """
        主处理流程：加载 -> 提取元数据 -> 分块 -> 构建 Document 对象
        """
        # 1. 加载 PDF
        if self.use_unstructured:
            try:
                docs = self._load_with_unstructured(pdf_path)
                print(f"使用 Unstructured 加载，共 {len(docs)} 个元素")
            except Exception as e:
                print(f"Unstructured 加载失败，回退到 PyPDFLoader: {e}")
                docs = self._load_with_pypdf(pdf_path)
        else:
            docs = self._load_with_pypdf(pdf_path)
        
        if not docs:
            return []
        
        # 2. 提取元数据（使用第一页内容）
        first_page_content = docs[0].page_content if docs else ""
        metadata = self._extract_metadata_from_pdf(pdf_path, first_page_content)
        
        # 3. 处理每个文档元素
        final_documents = []
        current_section_path = []  # 用于追踪章节路径
        
        for idx, doc in enumerate(docs):
            content = doc.page_content
            if not content or len(content.strip()) < 10:
                continue
            
            # 检测是否为标题（基于 element_type 或特征）
            element_type = doc.metadata.get("element_type", "").lower()
            is_header = (
                "title" in element_type or 
                "header" in element_type or
                doc.metadata.get("category") == "Title" or
                doc.metadata.get("category") == "Header"
            )
            
            if is_header:
                # 保存当前章节的旧内容
                if current_section_path:
                    # 这一块会在后续累积到当前section中，无需立即保存
                    pass
                # 更新章节路径
                current_section_path.append(content.strip())
                if metadata:
                    metadata.sections.append(content.strip())
                continue
            
            # 处理正文内容：判断是否超过 chunk_size
            token_count = len(self.tokenizer.encode(content))
            
            if token_count <= self.chunk_size:
                # 短内容直接封装
                chunk_metadata = self._build_chunk_metadata(
                    metadata, current_section_path,
                    chunk_index=idx, total_chunks=len(docs),
                    token_count=token_count,
                    page_num=doc.metadata.get("page_num", idx + 1)
                )
                # 可选：在内容前添加章节路径前缀
                if current_section_path:
                    prefix = " > ".join(current_section_path) + "\n\n"
                    content = prefix + content
                final_documents.append(Document(page_content=content, metadata=chunk_metadata))
            else:
                # 长内容使用二级分割器切分
                sub_chunks = self.text_splitter.split_text(content)
                total = len(sub_chunks)
                for chunk_idx, sub_chunk in enumerate(sub_chunks):
                    sub_token_cnt = len(self.tokenizer.encode(sub_chunk))
                    chunk_metadata = self._build_chunk_metadata(
                        metadata, current_section_path,
                        chunk_index=chunk_idx, total_chunks=total,
                        token_count=sub_token_cnt,
                        page_num=doc.metadata.get("page_num", idx + 1)
                    )
                    if current_section_path:
                        prefix = " > ".join(current_section_path) + "\n\n"
                        sub_chunk = prefix + sub_chunk
                    final_documents.append(Document(page_content=sub_chunk, metadata=chunk_metadata))
        
        return final_documents
    
    def _build_chunk_metadata(
        self,
        paper_meta: PaperMetadata,
        section_path: List[str],
        chunk_index: int,
        total_chunks: int,
        token_count: int,
        page_num: int = 0
    ) -> Dict:
        """构建分块的元数据"""
        meta_dict = {
            "source": "pdf_paper",
            "title": paper_meta.title,
            "authors": paper_meta.authors,
            "year": paper_meta.year,
            "doi": paper_meta.doi,
            "section_path": section_path,
            "chunk_index": chunk_index,
            "total_chunks_in_section": total_chunks,
            "token_count": token_count,
            "page_num": page_num
        }
        return {k: v for k, v in meta_dict.items() if v is not None}


# ------------------------------------------------------------
# 使用示例
# ------------------------------------------------------------
def process_pdf_paper_with_langchain(file_path: str, use_unstructured: bool = True) -> List[Document]:
    """
    处理 PDF 论文文件
    
    Args:
        file_path: PDF 文件路径
        use_unstructured: 是否使用 Unstructured 进行语义解析（推荐学术论文开启）
    """
    parser = LangChainPDFPaperParser(
        chunk_size=400,
        chunk_overlap=60,
        use_unstructured=use_unstructured,
        unstructured_mode="hi_res"  # 高精度模式，适合学术论文
    )
    documents = parser.parse_and_chunk(file_path)
    
    print(f"生成 {len(documents)} 个语义分块")
    if documents:
        print(f"示例块元数据：{documents[0].metadata}")
        print(f"示例块内容前200字符：\n{documents[0].page_content[:200]}...")
    return documents


if __name__ == "__main__":
    docs = process_pdf_paper_with_langchain(r"D:\project\academic_paper_rag_agent\data\pdf\2012.10066v1.pdf")