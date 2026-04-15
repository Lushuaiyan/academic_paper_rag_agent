# paper_summarizer.py
"""
论文自动总结与报告生成核心模块

包含：
- SectionType: 章节类型枚举
- SectionClassifier: 基于 section_path 和内容的章节分类器
- PaperSummarizer: 调用 LLM 生成各章节摘要
- ReportGenerator: 组合摘要生成 Markdown 报告并保存
"""

import os
import re
import logging
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

logger = logging.getLogger(__name__)


class SectionType(str, Enum):
    """论文章节类型枚举"""
    ABSTRACT = "abstract"
    INTRODUCTION = "introduction"
    RELATED_WORK = "related_work"
    BACKGROUND = "background"
    METHOD = "method"
    EXPERIMENT = "experiment"
    RESULTS = "results"
    DISCUSSION = "discussion"
    CONCLUSION = "conclusion"
    APPENDIX = "appendix"
    REFERENCES = "references"
    OTHER = "other"


@dataclass
class SectionGroup:
    """分组后的章节信息"""
    type: SectionType
    display_name: str
    chunks: List[Document] = field(default_factory=list)
    combined_text: str = ""

    def combine_chunks(self) -> str:
        """合并该章节下所有分块文本"""
        if not self.combined_text:
            texts = [chunk.page_content for chunk in self.chunks]
            self.combined_text = "\n\n".join(texts)
        return self.combined_text


class SectionClassifier:
    """
    章节分类器

    根据分块的 section_path 元数据以及内容特征，判断其所属的章节类型。
    """

    # 关键词映射表（小写）
    TYPE_KEYWORDS = {
        SectionType.ABSTRACT: ["abstract", "概要", "摘要"],
        SectionType.INTRODUCTION: ["introduction", "引言", "介绍", "intro"],
        SectionType.RELATED_WORK: ["related work", "相关工作", "previous work", "literature review"],
        SectionType.BACKGROUND: ["background", "背景", "preliminaries", "预备知识"],
        SectionType.METHOD: ["method", "方法", "approach", "proposed method", "model", "architecture", "algorithm"],
        SectionType.EXPERIMENT: ["experiment", "实验", "evaluation", "评估", "setup", "implementation details"],
        SectionType.RESULTS: ["result", "结果", "performance", "analysis", "comparison"],
        SectionType.DISCUSSION: ["discussion", "讨论", "limitation", "future work"],
        SectionType.CONCLUSION: ["conclusion", "结论", "summary", "总结", "concluding remarks"],
        SectionType.APPENDIX: ["appendix", "附录", "supplementary"],
        SectionType.REFERENCES: ["reference", "参考文献", "bibliography"],
    }

    @classmethod
    def classify(cls, doc: Document) -> SectionType:
        """
        对单个 Document 进行分类

        优先级：section_path 中的标题 > 内容中的标题匹配
        """
        section_path = doc.metadata.get("section_path", [])
        
        # 1. 先检查 section_path 中的每个层级
        for path_item in section_path:
            if not path_item:
                continue
            path_lower = path_item.lower()
            for sec_type, keywords in cls.TYPE_KEYWORDS.items():
                if any(kw in path_lower for kw in keywords):
                    return sec_type

        # 2. 检查分块内容的前 200 字符，寻找明确的章节标题
        content_head = doc.page_content[:500].lower()
        # 尝试匹配类似 "1. Introduction" 或 "## Methods" 的模式
        patterns = [
            r'^#+\s*(.+?)$',           # Markdown 标题
            r'^\d+\.?\s+(.+?)$',       # 数字标题如 "1. Introduction"
            r'^([A-Z][A-Z\s]+)$',      # 全大写标题
        ]
        for pattern in patterns:
            match = re.search(pattern, content_head, re.MULTILINE)
            if match:
                title_text = match.group(1).strip().lower()
                for sec_type, keywords in cls.TYPE_KEYWORDS.items():
                    if any(kw in title_text for kw in keywords):
                        return sec_type

        # 3. 默认返回 OTHER
        return SectionType.OTHER


class PaperSummarizer:
    """
    论文摘要生成器

    对分组后的各章节内容，使用 LLM 生成简洁摘要。
    """

    def __init__(
        self,
        llm_model: str,
        llm_api_key: str,
        llm_base_url: str,
        temperature: float = 0.1,
        max_chunk_tokens: int = 4000,   # 单次摘要输入的最大 token 估计值
    ):
        self.llm = ChatOpenAI(
            model=llm_model,
            openai_api_key=llm_api_key,
            openai_api_base=llm_base_url,
            temperature=temperature,
            streaming=False,
        )
        self.max_chunk_tokens = max_chunk_tokens

        # 各章节类型的摘要提示词模板
        self.prompt_templates = {
            SectionType.ABSTRACT: """你是一个学术论文总结助手。请用一段话（不超过150字）概括以下论文摘要的核心内容，突出研究问题、方法和主要贡献。

论文摘要内容：
{content}

请直接输出总结内容，不要包含任何前缀说明。""",

            SectionType.INTRODUCTION: """你是一个学术论文总结助手。请根据以下论文引言部分的内容，用2-3句话总结研究背景、存在的问题以及本文的主要目标/贡献。

引言内容：
{content}

请直接输出总结内容。""",

            SectionType.METHOD: """你是一个学术论文总结助手。请用简洁的语言（不超过200字）总结以下论文方法部分的核心技术思路或模型架构。避免过多细节，抓住主要创新点。

方法内容：
{content}

请直接输出总结内容。""",

            SectionType.EXPERIMENT: """你是一个学术论文总结助手。请用1-2句话概括实验设置（数据集、对比方法、评估指标），再用1-2句话总结主要实验结果和发现。

实验部分内容：
{content}

请直接输出总结内容。""",

            SectionType.CONCLUSION: """你是一个学术论文总结助手。请用一段话（不超过150字）总结论文的结论、局限性和未来工作方向。

结论内容：
{content}

请直接输出总结内容。""",
        }

        # 通用模板（用于未特别定义的章节类型）
        self.general_prompt = """你是一个学术论文总结助手。请用1-2句话简洁概括以下章节的核心内容。

章节内容：
{content}

请直接输出总结内容。"""

    def _estimate_tokens(self, text: str) -> int:
        """粗略估计 token 数（中文约1.5字符/token，英文约4字符/token）"""
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        other_chars = len(text) - chinese_chars
        return int(chinese_chars / 1.5 + other_chars / 4)

    def _truncate_content(self, text: str, max_tokens: int) -> str:
        """如果文本过长，截断并保留首尾"""
        if self._estimate_tokens(text) <= max_tokens:
            return text
        # 简单按字符比例截断
        ratio = max_tokens / self._estimate_tokens(text) * 0.9
        trunc_len = int(len(text) * ratio)
        # 保留开头80%和结尾20%
        head_len = int(trunc_len * 0.8)
        tail_len = trunc_len - head_len
        return text[:head_len] + "\n...[内容过长已截断]...\n" + text[-tail_len:]

    def summarize_section(self, section: SectionGroup) -> Optional[str]:
        """
        为单个章节生成摘要

        返回摘要文本，若无法生成则返回 None
        """
        if not section.chunks:
            return None

        combined = section.combine_chunks()
        if not combined.strip():
            return None

        # 选择对应模板
        template = self.prompt_templates.get(section.type, self.general_prompt)
        
        # 截断过长的内容
        truncated = self._truncate_content(combined, self.max_chunk_tokens)

        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | self.llm

        try:
            response = chain.invoke({"content": truncated})
            summary = response.content.strip()
            logger.info(f"章节 {section.display_name} 摘要生成成功，长度 {len(summary)}")
            return summary
        except Exception as e:
            logger.error(f"章节 {section.display_name} 摘要生成失败: {e}")
            return None

    def summarize_all(
        self,
        section_groups: List[SectionGroup],
        skip_empty: bool = True
    ) -> Dict[str, str]:
        """
        批量生成所有章节摘要

        返回字典：{section_type.value: summary_text}
        """
        summaries = {}
        for group in section_groups:
            if skip_empty and not group.chunks:
                continue
            summary = self.summarize_section(group)
            if summary:
                summaries[group.type.value] = summary
        return summaries


class ReportGenerator:
    """
    报告生成器

    将论文元数据与章节摘要组合成 Markdown 格式报告，并保存到文件。
    """

    def __init__(self, output_dir: str = "./reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _get_paper_metadata(self, chunks: List[Document]) -> Dict[str, Any]:
        """从第一个分块的元数据中提取论文基本信息"""
        if not chunks:
            return {}
        meta = chunks[0].metadata
        return {
            "title": meta.get("title", "未知标题"),
            "authors": meta.get("authors", []),
            "arxiv_id": meta.get("arxiv_id", ""),
            "year": meta.get("year", ""),
            "journal": meta.get("journal", ""),
            "doi": meta.get("doi", ""),
        }

    def generate_markdown(
        self,
        paper_id: str,
        chunks: List[Document],
        section_groups: List[SectionGroup],
        summaries: Dict[str, str],
    ) -> str:
        """
        生成完整的 Markdown 报告字符串
        """
        meta = self._get_paper_metadata(chunks)
        title = meta.get("title", paper_id)
        authors = ", ".join(meta.get("authors", [])) or "未知"
        arxiv_id = meta.get("arxiv_id", paper_id)
        year = meta.get("year", "")
        journal = meta.get("journal", "")

        # 构建 Markdown
        lines = []
        lines.append(f"# {title}\n")
        lines.append(f"**arXiv ID**: {arxiv_id}  ")
        if year:
            lines.append(f"**年份**: {year}  ")
        if journal:
            lines.append(f"**期刊/会议**: {journal}  ")
        lines.append(f"**作者**: {authors}\n")
        lines.append("---\n")
        lines.append("## 📄 自动生成摘要报告\n")

        # 按逻辑顺序排列章节
        order = [
            SectionType.ABSTRACT,
            SectionType.INTRODUCTION,
            SectionType.RELATED_WORK,
            SectionType.BACKGROUND,
            SectionType.METHOD,
            SectionType.EXPERIMENT,
            SectionType.RESULTS,
            SectionType.DISCUSSION,
            SectionType.CONCLUSION,
        ]

        # 先创建类型到显示名称的映射
        type_to_display = {g.type: g.display_name for g in section_groups}

        for sec_type in order:
            if sec_type.value in summaries:
                display = type_to_display.get(sec_type, sec_type.value.capitalize())
                lines.append(f"### {display}\n")
                lines.append(summaries[sec_type.value])
                lines.append("\n")

        # 处理其他未列入 order 的章节
        for sec_type_val, summary in summaries.items():
            if sec_type_val not in [t.value for t in order]:
                display = next((g.display_name for g in section_groups if g.type.value == sec_type_val), sec_type_val.capitalize())
                lines.append(f"### {display}\n")
                lines.append(summary)
                lines.append("\n")

        lines.append("---\n")
        lines.append(f"*报告生成时间: {self._current_time()}*")

        return "\n".join(lines)

    def _current_time(self) -> str:
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def save_report(
        self,
        paper_id: str,
        markdown_content: str,
        filename: Optional[str] = None,
    ) -> str:
        """
        保存 Markdown 报告到文件，返回保存路径
        """
        if filename is None:
            filename = f"{paper_id}_summary.md"
        file_path = self.output_dir / filename
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(markdown_content)
        logger.info(f"报告已保存至: {file_path}")
        return str(file_path)


def group_chunks_by_section(chunks: List[Document]) -> List[SectionGroup]:
    """
    将分块列表按章节类型分组，并合并相邻同类型的块

    返回 SectionGroup 列表
    """
    if not chunks:
        return []

    # 为每个分块分类
    classified = [(chunk, SectionClassifier.classify(chunk)) for chunk in chunks]

    groups: List[SectionGroup] = []
    current_type = None
    current_group: Optional[SectionGroup] = None

    # 章节显示名称映射
    type_display_names = {
        SectionType.ABSTRACT: "摘要",
        SectionType.INTRODUCTION: "引言",
        SectionType.RELATED_WORK: "相关工作",
        SectionType.BACKGROUND: "背景",
        SectionType.METHOD: "方法",
        SectionType.EXPERIMENT: "实验",
        SectionType.RESULTS: "结果",
        SectionType.DISCUSSION: "讨论",
        SectionType.CONCLUSION: "结论",
        SectionType.APPENDIX: "附录",
        SectionType.REFERENCES: "参考文献",
        SectionType.OTHER: "其他章节",
    }

    for chunk, sec_type in classified:
        # 从 section_path 提取更友好的显示名（取最后一个层级）
        section_path = chunk.metadata.get("section_path", [])
        display_name = section_path[-1] if section_path else type_display_names.get(sec_type, sec_type.value)

        if sec_type != current_type:
            # 新章节组
            current_type = sec_type
            current_group = SectionGroup(
                type=sec_type,
                display_name=display_name,
                chunks=[chunk]
            )
            groups.append(current_group)
        else:
            # 同类型，追加并可能更新显示名（若新标题更具体）
            if section_path and section_path[-1] != current_group.display_name:
                # 如果出现新的子标题，可以考虑拆分为新组，这里简化为保留第一个标题
                pass
            current_group.chunks.append(chunk)

    # 合并各组文本
    for group in groups:
        group.combine_chunks()

    return groups