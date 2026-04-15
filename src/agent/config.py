# agent/config.py
import os
from dotenv import load_dotenv

load_dotenv()

class AgentConfig:
    # DeepSeek API 配置
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
    DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

    # Ollama 配置（用于嵌入模型，如需从工具内部调用）
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    # 向量库持久化目录
    CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

    # Agent 执行参数
    TEMPERATURE = float(os.getenv("AGENT_TEMPERATURE", "0.1"))
    MAX_ITERATIONS = int(os.getenv("AGENT_MAX_ITERATIONS", "5"))
    VERBOSE = os.getenv("AGENT_VERBOSE", "True").lower() == "true"

    # 报告输出目录（新增）
    REPORT_OUTPUT_DIR = os.getenv("REPORT_OUTPUT_DIR", "./reports")