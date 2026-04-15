import arxiv
import os
import requests
import logging
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import wraps

# 配置日志
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# 常量定义
DEFAULT_HTML_DIR = "./data/html"
DEFAULT_PDF_DIR = "./data/pdf"
DOWNLOAD_TIMEOUT = 15
MAX_RETRIES = 3
ABSTRACT_MAX_LEN = 200  # 可配置

def retry(max_retries: int = MAX_RETRIES, delay: float = 1.0):
    """简单重试装饰器"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise
                    logging.warning(f"Retry {attempt+1}/{max_retries} for {func.__name__}: {e}")
                    time.sleep(delay)
            return None
        return wrapper
    return decorator

def get_paper_id_with_version(paper: arxiv.Result) -> str:
    """从paper的entry_id中提取带版本号的ID，例如 '2301.12345v1'"""
    return paper.entry_id.split('/')[-1]

def get_paper_short_id(paper: arxiv.Result) -> str:
    """获取不带版本的短ID，例如 '2301.12345'"""
    return paper.get_short_id()

@retry(max_retries=MAX_RETRIES)
def download_html(paper: arxiv.Result, save_dir: str = DEFAULT_HTML_DIR) -> Optional[str]:
    """
    下载论文的HTML版本（arXiv官方HTML）。
    只有2023年12月之后提交的论文才有HTML版本。
    
    Args:
        paper: arxiv.Result对象
        save_dir: 保存目录
    
    Returns:
        成功返回本地文件路径，失败返回None
    """
    os.makedirs(save_dir, exist_ok=True)
    paper_id_full = get_paper_id_with_version(paper)  # 如 '2301.12345v1'
    html_url = f"https://arxiv.org/html/{paper_id_full}"
    local_path = os.path.join(save_dir, f"{paper_id_full}.html")
    
    # 如果已存在，直接返回
    if os.path.exists(local_path):
        logging.info(f"HTML already exists: {local_path}")
        return local_path
    
    try:
        response = requests.get(html_url, timeout=DOWNLOAD_TIMEOUT)
        if response.status_code == 200:
            # 可选：检查Content-Type
            if 'text/html' not in response.headers.get('Content-Type', ''):
                logging.warning(f"Unexpected content type for {paper_id_full}: {response.headers.get('Content-Type')}")
            with open(local_path, 'w', encoding='utf-8') as f:
                f.write(response.text)
            logging.info(f"Downloaded HTML: {local_path}")
            return local_path
        elif response.status_code == 404:
            logging.info(f"No HTML version for {paper_id_full}")
            return None
        else:
            logging.warning(f"HTTP {response.status_code} for {paper_id_full}")
            return None
    except Exception as e:
        logging.error(f"Failed to download HTML for {paper_id_full}: {e}")
        raise  # 触发重试

@retry(max_retries=MAX_RETRIES)
def download_pdf(paper: arxiv.Result, save_dir: str = DEFAULT_PDF_DIR) -> Optional[str]:
    """
    下载论文的PDF版本。
    
    Args:
        paper: arxiv.Result对象
        save_dir: 保存目录
    
    Returns:
        成功返回本地路径，失败返回None
    """
    os.makedirs(save_dir, exist_ok=True)
    paper_id_short = get_paper_short_id(paper)
    pdf_path = os.path.join(save_dir, f"{paper_id_short}.pdf")
    
    if os.path.exists(pdf_path):
        logging.info(f"PDF already exists: {pdf_path}")
        return pdf_path
    
    try:
        # arxiv库的download_pdf方法会直接写文件
        paper.download_pdf(filename=pdf_path)
        logging.info(f"Downloaded PDF: {pdf_path}")
        return pdf_path
    except Exception as e:
        logging.error(f"Failed to download PDF for {paper_id_short}: {e}")
        raise

def query_paper(
    query: str = "",
    id_list: List[str] = None,
    max_results: int = 3,
    prefer_html: bool = True,
    concurrent: bool = True,
    max_workers: int = 3
) -> List[Dict]:
    """
    查询arXiv论文并下载全文（HTML优先，回退PDF）。
    
    Args:
        query: 搜索查询字符串，如 "cat:eess.SP"
        id_list: 指定的论文ID列表
        max_results: 最大返回论文数量
        prefer_html: 是否优先尝试HTML
        concurrent: 是否并发下载多篇论文
        max_workers: 并发线程数
    
    Returns:
        列表，每个元素包含 title, authors, abstract, source_type, local_path
    """
    client = arxiv.Client(delay_seconds=3)
    search = arxiv.Search(
        query=query,
        id_list=id_list or [],
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending
    )
    
    papers = list(client.results(search))
    results = []
    
    def process_single_paper(paper: arxiv.Result) -> Optional[Dict]:
        """处理单篇论文的下载逻辑，返回结果字典或None"""
        local_path = None
        source_type = None
        
        if prefer_html:
            try:
                html_path = download_html(paper)
                if html_path:
                    local_path, source_type = html_path, "html"
            except Exception as e:
                logging.error(f"HTML download failed for {paper.get_short_id()}: {e}")
        
        # 如果HTML未成功，尝试PDF
        if not local_path:
            try:
                pdf_path = download_pdf(paper)
                if pdf_path:
                    local_path, source_type = pdf_path, "pdf"
            except Exception as e:
                logging.error(f"PDF download failed for {paper.get_short_id()}: {e}")
        
        if not local_path:
            logging.warning(f"Skipping paper {paper.get_short_id()}: no download available")
            return None
        
        return {
            "title": paper.title,
            "authors": ", ".join(a.name for a in paper.authors),
            "abstract": paper.summary[:ABSTRACT_MAX_LEN] + "..." if len(paper.summary) > ABSTRACT_MAX_LEN else paper.summary,
            "source_type": source_type,
            "local_path": local_path
        }
    
    if concurrent and len(papers) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_paper = {executor.submit(process_single_paper, paper): paper for paper in papers}
            for future in as_completed(future_to_paper):
                result = future.result()
                if result:
                    results.append(result)
    else:
        for paper in papers:
            res = process_single_paper(paper)
            if res:
                results.append(res)
    
    return results

if __name__ == "__main__":
    import time  # 用于retry装饰器中的sleep
    # 测试
    papers_info = query_paper(query="cat:cs.CV", max_results=3)
    for info in papers_info:
        print(f"Title: {info['title']}\nType: {info['source_type']}\nPath: {info['local_path']}\n")