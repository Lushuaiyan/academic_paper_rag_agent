import re
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from bs4 import BeautifulSoup, Tag
from langchain_text_splitters import HTMLHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import tiktoken


@dataclass
class PaperMetadata:
    """论文元数据容器"""
    title: Optional[str] = None
    authors: List[str] = field(default_factory=list)
    abstract: Optional[str] = None
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    journal: Optional[str] = None
    year: Optional[int] = None


class EnhancedArxivHTMLParser:
    """
    增强版 arXiv HTML 论文解析器，专为 LaTeXML 生成的 HTML 设计。
    修复了表格数据丢失、引用残留、上下文断裂等问题。
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 60,
        min_chunk_tokens: int = 100,  # 提高最小块限制，减少碎片
        headers_to_split_on: List[Tuple[str, str]] = None
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_tokens = min_chunk_tokens
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

        if headers_to_split_on is None:
            headers_to_split_on = [
                ("h1", "Header 1"),
                ("h2", "Header 2"),
                ("h3", "Header 3"),
            ]
        self.headers_to_split_on = headers_to_split_on

        self.text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        self.html_splitter = HTMLHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on,
            return_each_element=False
        )

    # ========== 公开接口 ==========
    def parse_and_chunk(self, html_content: str) -> List[Document]:
        raw_soup = BeautifulSoup(html_content, 'lxml')
        paper_meta = MetadataExtractor(raw_soup).extract()

        content_soup = self._extract_core_content(raw_soup)
        if content_soup is None:
            content_soup = self._fallback_content_extraction(raw_soup)

        # 核心清洗流程
        self._process_content_soup(content_soup)

        # 按标题分割
        header_docs = self.html_splitter.split_text(str(content_soup))

        final_docs = []
        for doc in header_docs:
            section_path = self._extract_section_path_from_metadata(doc.metadata)
            content = self._clean_text(doc.page_content)
            if not content:
                continue

            # 因为参考文献已被物理删除，这里不需要再判断 is_reference_section
            section_docs = self._process_regular_section(
                content, section_path, paper_meta
            )
            final_docs.extend(section_docs)

        return final_docs

    # ========== 核心内容提取 ==========
    def _extract_core_content(self, raw_soup: BeautifulSoup) -> Optional[BeautifulSoup]:
        toc_nav = raw_soup.select_one('body > nav.ltx_page_navbar nav.ltx_TOC')
        main_div = raw_soup.select_one('body > div.ltx_page_main')

        if not main_div:
            return None

        new_soup = BeautifulSoup('<html><body></body></html>', 'lxml')
        body = new_soup.body

        if toc_nav:
            body.append(toc_nav.__copy__())
        body.append(main_div.__copy__())

        return new_soup

    def _fallback_content_extraction(self, raw_soup: BeautifulSoup) -> BeautifulSoup:
        main_container = None
        for selector in ['.ltx_page_main', '.ltx_document', 'article', 'main']:
            container = raw_soup.select_one(selector)
            if container:
                main_container = container
                break
        if main_container is None:
            abstract = raw_soup.find('div', class_='ltx_abstract')
            if abstract:
                main_container = abstract.find_parent('div', class_='ltx_page_main') or abstract.find_parent('article')
        if main_container is None:
            main_container = raw_soup.body

        new_soup = BeautifulSoup('<html><body></body></html>', 'lxml')
        new_soup.body.append(main_container.__copy__())
        return new_soup

    # ========== 内容清洗与转换 ==========
    def _process_content_soup(self, soup: BeautifulSoup) -> None:
        """对核心内容 soup 执行所有清洗和转换操作"""
        self._remove_reference_sections(soup)
        self._remove_noise_elements(soup)
        # 新增：处理 <cite> 标签，防止引用残留
        self._process_cite_tags(soup)
        self._convert_math_to_latex(soup)
        self._convert_tables_to_markdown(soup)
        self._convert_figures_to_text(soup)
        self._remove_svg_elements(soup)
        self._clean_latexml_residue(soup)

    def _process_cite_tags(self, soup: BeautifulSoup) -> None:
        """将 <cite> 引用标签转换为纯文本，避免残留破碎格式"""
        for cite in soup.find_all('cite'):
            # 提取作者年份信息
            text = cite.get_text(separator=" ", strip=True)
            # 清理常见的 LaTeXML 残留
            text = re.sub(r'\s+', ' ', text)
            if text:
                cite.replace_with(f" ({text}) ")
            else:
                cite.decompose()

    def _remove_reference_sections(self, soup: BeautifulSoup) -> None:
        """删除所有参考文献相关的 DOM 元素"""
        # 1. 精确删除 id="bib" 的元素
        bib_section = soup.find(id='bib')
        if bib_section:
            bib_section.decompose()

        # 2. 删除其他常见的参考文献容器
        for selector in [
            '.ltx_bibliography', '.bibliography',
            'section[class*="reference"]', 'div[class*="reference"]',
            'section[id*="reference"]', 'div[id*="reference"]'
        ]:
            for element in soup.select(selector):
                element.decompose()

        # 3. 删除 "References" 标题及其后续内容
        for header in soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6']):
            header_text = header.get_text(strip=True).lower()
            if header_text in ('references', 'bibliography', 'works cited'):
                parent = header.find_parent(['section', 'div'])
                if parent:
                    parent.decompose()
                else:
                    current = header.next_sibling
                    while current is not None:
                        next_sib = current.next_sibling
                        if current.name and current.name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                            break
                        if hasattr(current, 'decompose'):
                            current.decompose()
                        current = next_sib
                    header.decompose()

    def _remove_noise_elements(self, soup: BeautifulSoup) -> None:
        noise_selectors = [
            'dialog', '.modal', '.modal-content', '.modal-header', '.modal-footer',
            'script', 'style', 'noscript',
            '[role="navigation"]', '[role="banner"]', '[role="contentinfo"]',
            '.arxiv-html-footer', '.fixed-buttons-container',
            '.keyboard-glossary', '.html-header-nav',
            '.ltx_note.ltx_role_footnote',
            '.ltx_pagination',
            '.ltx_note_mark',
        ]
        for selector in noise_selectors:
            for element in soup.select(selector):
                element.decompose()

    def _convert_math_to_latex(self, soup: BeautifulSoup) -> None:
        for script in soup.find_all('script', type=re.compile(r'math/tex')):
            tex = script.string.strip() if script.string else ''
            if not tex:
                continue
            tex = re.sub(r'\s+', ' ', tex)
            if 'mode=display' in script.get('type', ''):
                replacement = f"$$\n{tex}\n$$"
            else:
                replacement = f"${tex}$"
            script.replace_with(replacement)

        for element in soup.find_all(string=True):
            if element.parent.name in ['script', 'style']:
                continue
            text = element.string
            if not text:
                continue
            new_text = re.sub(
                r'\\\((.+?)\\\)',
                lambda m: f"${re.sub(r'\s+', ' ', m.group(1))}$",
                text
            )
            new_text = re.sub(
                r'\\\[(.+?)\\\]',
                lambda m: f"$$\n{re.sub(r'\s+', ' ', m.group(1))}\n$$",
                new_text,
                flags=re.DOTALL
            )
            if new_text != text:
                element.replace_with(new_text)

    def _convert_tables_to_markdown(self, soup: BeautifulSoup) -> None:
        """将所有 HTML 表格替换为结构化的 Markdown 表格，确保数据不丢失"""
        converter = TableMarkdownConverter()
        for table in soup.find_all('table'):
            try:
                md_table = converter.convert(table)
                wrapped = f"[TABLE]\n{md_table}\n[/TABLE]"
                table.replace_with(wrapped)
            except Exception as e:
                # 降级方案：提取表格中的所有文本，保留行列提示
                rows = table.find_all('tr')
                data = []
                for row in rows:
                    cells = row.find_all(['td', 'th'])
                    cell_texts = [cell.get_text(strip=True) for cell in cells]
                    data.append(' | '.join(cell_texts))
                raw_text = '\n'.join(data)
                table.replace_with(f"[TABLE]\n{raw_text}\n[/TABLE]")

    def _convert_figures_to_text(self, soup: BeautifulSoup) -> None:
        """将图片和图表替换为带标识的文本描述"""
        for fig in soup.find_all(['figure', 'img']):
            fig_id = fig.get('id', '')
            caption = fig.find('figcaption')
            alt_text = fig.get('alt', '')
            
            # 构建更丰富的描述
            desc_parts = []
            if fig_id:
                desc_parts.append(f"ID: {fig_id}")
            if caption:
                desc_parts.append(caption.get_text(strip=True))
            elif alt_text:
                desc_parts.append(alt_text)
            
            description = f"[Figure: {' | '.join(desc_parts)}]" if desc_parts else "[Figure]"
            fig.replace_with(description)

    def _remove_svg_elements(self, soup: BeautifulSoup) -> None:
        for svg in soup.find_all('svg'):
            svg.decompose()

    def _clean_latexml_residue(self, soup: BeautifulSoup) -> None:
        for span in soup.find_all('span', class_='ltx_note ltx_role_footnote'):
            span.decompose()
        for sup in soup.find_all('sup', class_='ltx_note_mark'):
            sup.decompose()
        # 移除分页符
        for div in soup.find_all('div', class_='ltx_pagination'):
            div.decompose()

    # ========== 文本后处理 ==========
    def _clean_text(self, text: str) -> str:
        """规范化文本，修复引用残留，保护数学公式"""
        # 1. 修复破碎的引用格式，例如 "(Author , )" -> "(Author et al.)"
        text = re.sub(r'\(([A-Z][a-z]+)\s*,?\s*\)', r'(\1 et al.)', text)
        text = re.sub(r'\(([A-Z][a-z]+)\s*,\s*([12][0-9]{3})\)', r'(\1, \2)', text)
        # 2. 清理 LaTeXML 生成的奇怪换行
        text = re.sub(r'\(([^()\n]*)\n(\d{4})\)', r'(\1 \2)', text)
        text = re.sub(r'et al\.\s*\n\s*(\d{4})', r'et al. \1', text)
        # 3. 压缩空白行
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        text = '\n'.join(lines)
        text = re.sub(r' +', ' ', text)
        # 4. HTML 实体解码
        text = re.sub(r'&lt;', '<', text)
        text = re.sub(r'&gt;', '>', text)
        text = re.sub(r'&amp;', '&', text)
        return text

    # ========== 章节处理 ==========
    def _extract_section_path_from_metadata(self, metadata: Dict) -> List[str]:
        items = []
        for key, value in metadata.items():
            if key.startswith('Header ') and value:
                try:
                    level = int(key.split()[1])
                except ValueError:
                    level = 0
                items.append((level, value))
        items.sort(key=lambda x: x[0])
        return [v for _, v in items]

    def _process_regular_section(
        self,
        content: str,
        section_path: List[str],
        paper_meta: PaperMetadata
    ) -> List[Document]:
        token_cnt = len(self.tokenizer.encode(content))
        if token_cnt <= self.chunk_size:
            if token_cnt >= self.min_chunk_tokens:
                meta = self._build_chunk_metadata(
                    paper_meta, section_path,
                    chunk_index=0, total_chunks=1,
                    token_count=token_cnt,
                    has_formula=('$' in content),
                    has_figure=('[Figure:' in content),
                    has_table=('[TABLE]' in content)
                )
                return [Document(page_content=content, metadata=meta)]
            return []

        sub_chunks = self.text_splitter.split_text(content)
        total = len(sub_chunks)
        prefix = " > ".join(section_path) if section_path else ""
        docs = []
        for idx, sub_chunk in enumerate(sub_chunks):
            sub_token_cnt = len(self.tokenizer.encode(sub_chunk))
            if sub_token_cnt < self.min_chunk_tokens and total > 1:
                # 如果块太小且后面还有，尝试合并到下一块（简化逻辑，直接丢弃极小块）
                continue
            if prefix and idx == 0 and not sub_chunk.startswith(prefix):
                sub_chunk = f"{prefix}\n\n{sub_chunk}"
            meta = self._build_chunk_metadata(
                paper_meta, section_path,
                chunk_index=idx, total_chunks=total,
                token_count=sub_token_cnt,
                has_formula=('$' in sub_chunk),
                has_figure=('[Figure:' in sub_chunk),
                has_table=('[TABLE]' in sub_chunk)
            )
            docs.append(Document(page_content=sub_chunk, metadata=meta))
        return docs

    # ========== 元数据构建 ==========
    def _build_chunk_metadata(
        self,
        paper_meta: PaperMetadata,
        section_path: List[str],
        chunk_index: int,
        total_chunks: int,
        token_count: int,
        has_formula: bool = False,
        has_figure: bool = False,
        has_table: bool = False,
        extra_metadata: Dict = None
    ) -> Dict:
        meta = {
            "source": "html_paper",
            "title": paper_meta.title,
            "authors": paper_meta.authors,
            "year": paper_meta.year,
            "doi": paper_meta.doi,
            "arxiv_id": paper_meta.arxiv_id,
            "journal": paper_meta.journal,
            "section_path": section_path,
            "chunk_index": chunk_index,
            "total_chunks_in_section": total_chunks,
            "token_count": token_count,
            "chunk_type": "text",
            "has_formula": has_formula,
            "has_figure": has_figure,
            "has_table": has_table
        }
        if extra_metadata:
            meta.update(extra_metadata)
        return {k: v for k, v in meta.items() if v is not None}


# ========== 内部辅助类 ==========
class TableMarkdownConverter:
    """HTML 表格到 Markdown 的增强转换器（绝不丢失数据）"""

    @staticmethod
    def convert(table: Tag) -> str:
        rows = []
        all_rows = []
        thead = table.find('thead')
        if thead:
            all_rows.extend(thead.find_all('tr'))
        tbody = table.find('tbody')
        if tbody:
            all_rows.extend(tbody.find_all('tr'))
        else:
            all_rows.extend(table.find_all('tr'))

        if not all_rows:
            return ""

        # 提取表头
        header_cells = []
        if thead:
            header_cells = thead.find_all('th')
        if not header_cells and all_rows:
            first_row_cells = all_rows[0].find_all('th')
            if first_row_cells:
                header_cells = first_row_cells

        # 确定列数（考虑跨列）
        max_cols = 0
        grid = []  # 存储每个单元格的文本和跨列数
        
        for tr in all_rows:
            row_cells = tr.find_all(['td', 'th'])
            row_data = []
            for cell in row_cells:
                text = TableMarkdownConverter._clean_cell(cell)
                colspan = int(cell.get('colspan', 1))
                row_data.append((text, colspan))
            grid.append(row_data)
            # 粗略估计最大列数
            col_count = sum(colspan for _, colspan in row_data)
            if col_count > max_cols:
                max_cols = col_count

        if max_cols == 0:
            return ""

        # 构建展开后的矩阵
        expanded_rows = []
        for row_data in grid:
            expanded_row = []
            for text, colspan in row_data:
                expanded_row.extend([text] * colspan)
            # 补齐缺失列
            if len(expanded_row) < max_cols:
                expanded_row.extend([""] * (max_cols - len(expanded_row)))
            expanded_rows.append(expanded_row)

        if not expanded_rows:
            return ""

        # 生成 Markdown
        md_lines = []
        # 第一行作为表头（如果没有 thead，使用第一行数据作为表头）
        header = expanded_rows[0]
        md_lines.append("| " + " | ".join(header) + " |")
        md_lines.append("|" + "|".join([" --- " for _ in header]) + "|")
        
        # 数据行
        for row in expanded_rows[1:]:
            md_lines.append("| " + " | ".join(row) + " |")
        
        return "\n".join(md_lines)

    @staticmethod
    def _clean_cell(cell: Tag) -> str:
        text = cell.get_text(separator=" ", strip=True)
        text = re.sub(r'\s+', ' ', text)
        # 转义 Markdown 特殊字符
        text = text.replace('|', '\\|')
        return text


class MetadataExtractor:
    """从 HTML 中提取论文元数据（针对 LaTeXML 优化）"""

    def __init__(self, soup: BeautifulSoup):
        self.soup = soup

    def extract(self) -> PaperMetadata:
        meta = PaperMetadata()
        meta.title = self._extract_title()
        meta.authors = self._extract_authors()
        meta.abstract = self._extract_abstract()
        meta.doi = self._extract_meta_content(['citation_doi', 'dc.identifier'])
        meta.arxiv_id = self._extract_arxiv_id()
        meta.journal = self._extract_meta_content(['citation_journal_title', 'prism.publicationName'])
        meta.year = self._extract_year()
        return meta

    def _extract_title(self) -> Optional[str]:
        title = self._extract_meta_content(['citation_title', 'dc.title', 'og:title'])
        if title:
            return title
        title_tag = self.soup.find('h1', class_='ltx_title_document')
        if title_tag:
            return title_tag.get_text(strip=True)
        first_h1 = self.soup.find('h1')
        return first_h1.get_text(strip=True) if first_h1 else None

    def _extract_authors(self) -> List[str]:
        authors = []
        author_tags = self.soup.find_all('meta', attrs={'name': re.compile(r'citation_author|dc.creator')})
        authors = [tag['content'] for tag in author_tags if tag.get('content') and tag['content'].strip()]
        if not authors:
            author_div = self.soup.find('div', class_='ltx_authors')
            if author_div:
                for span in author_div.find_all('span', class_='ltx_personname'):
                    name = span.get_text(strip=True)
                    if name:
                        authors.append(name)
        seen = set()
        unique = []
        for a in authors:
            if a not in seen:
                seen.add(a)
                unique.append(a)
        return unique

    def _extract_abstract(self) -> Optional[str]:
        abstract = self._extract_meta_content(['citation_abstract', 'dc.description', 'description'])
        if abstract:
            return abstract
        abstract_div = self.soup.find('div', class_='ltx_abstract')
        if abstract_div:
            return abstract_div.get_text(strip=True)
        return None

    def _extract_arxiv_id(self) -> Optional[str]:
        """
        从 #watermark-tr 元素中提取 arXiv ID。
        该元素的文本格式通常为：
            "arXiv:2604.06161v1 [cs.CV] 07 Apr 2026"
        我们提取冒号后、第一个空格前的内容作为 ID。
        """
        watermark = self.soup.find('div', id='watermark-tr')
        if not watermark:
            # 备选：尝试从 meta 标签获取
            meta_tag = self.soup.find('meta', attrs={'name': 'citation_arxiv_id'})
            if meta_tag and meta_tag.get('content'):
                return meta_tag['content'].strip()
            return None

        text = watermark.get_text(strip=True)
        # 使用正则匹配 "arXiv:" 后面的内容，直到遇到空格或字符串结束
        match = re.search(r'arXiv:([^\s]+)', text)
        if match:
            return match.group(1)
        return None

    def _extract_year(self) -> Optional[int]:
        year_str = self._extract_meta_content(['citation_year', 'dc.date'])
        if year_str:
            match = re.search(r'\d{4}', year_str)
            if match:
                return int(match.group())
        return None

    def _extract_meta_content(self, names: List[str]) -> Optional[str]:
        for name in names:
            tag = self.soup.find('meta', attrs={'name': name}) or self.soup.find('meta', attrs={'property': name})
            if tag and tag.get('content'):
                return tag['content']
        return None


# ========== 使用示例 ==========
def process_html_paper_enhanced(file_path: str) -> List[Document]:
    with open(file_path, 'r', encoding='utf-8') as f:
        html_content = f.read()
    parser = EnhancedArxivHTMLParser(chunk_size=512, chunk_overlap=60, min_chunk_tokens=100)
    return parser.parse_and_chunk(html_content)


if __name__ == "__main__":
    import sys
    file_path = sys.argv[1] if len(sys.argv) > 1 else "./data/html/2604.06165v1.html"
    docs = process_html_paper_enhanced(file_path)
    print(f"生成 {len(docs)} 个文档块")
    print(docs)