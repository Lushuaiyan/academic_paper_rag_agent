# agent/tools.py
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.tools import BaseTool
from typing import List

# 导入现有工具
try:
    from ..tools.arxiv_fetch_tool import fetch_arxiv_papers
    from ..tools.paper_ingestion_tool import ingest_paper_tool, ingest_paper_from_html_string_tool
except ImportError as e:
    print(f"警告：导入原有工具失败，请检查路径 {e}")
    def fetch_arxiv_papers(*args, **kwargs): return "工具未正确加载"
    def ingest_paper_tool(*args, **kwargs): return "工具未正确加载"
    def ingest_paper_from_html_string_tool(*args, **kwargs): return "工具未正确加载"

# 导入知识库查询工具
try:
    from ..tools.kb_query_tool import query_knowledge_base, query_paper_by_id
except ImportError as e:
    print(f"警告：导入知识库查询工具失败，请检查路径 {e}")
    def query_knowledge_base(*args, **kwargs): return "工具未正确加载"
    def query_paper_by_id(*args, **kwargs): return "工具未正确加载"

# 新增：导入论文总结工具
try:
    from ..tools.summarize_paper_tool import summarize_paper, summarize_paper_from_html
except ImportError as e:
    print(f"警告：导入总结工具失败，请检查路径 {e}")
    def summarize_paper(*args, **kwargs): return "工具未正确加载"
    def summarize_paper_from_html(*args, **kwargs): return "工具未正确加载"


def get_tools() -> List[BaseTool]:
    """返回可用的工具列表"""
    tools = [
        fetch_arxiv_papers,
        ingest_paper_tool,
        ingest_paper_from_html_string_tool,
        query_knowledge_base,
        query_paper_by_id,
        summarize_paper,                 # 新增
        summarize_paper_from_html,       # 新增
    ]
    return [t for t in tools if t is not None]


TOOL_NAMES = [tool.name for tool in get_tools()]