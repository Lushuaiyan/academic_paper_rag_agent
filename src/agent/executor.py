# src/agent/executor.py
import logging
from typing import List, Optional, Dict, Any

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI

from .config import AgentConfig
from .tools import get_tools
from .session_manager import SessionManager  # 导入会话管理器

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ResearchAgent:
    """
    基于 DeepSeek API 和 LangChain v1 create_agent 的科研助手。
    支持显式传入对话历史，或通过会话管理器自动持久化。
    """

    def __init__(
        self,
        api_key: str = AgentConfig.DEEPSEEK_API_KEY,
        base_url: str = AgentConfig.DEEPSEEK_BASE_URL,
        model: str = AgentConfig.DEEPSEEK_MODEL,
        temperature: float = AgentConfig.TEMPERATURE,
        verbose: bool = AgentConfig.VERBOSE,
        extra_tools: Optional[List] = None,
        session_storage_dir: str = "./conversation_history",  # 会话存储目录
    ):
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY 未设置")

        # 1. 初始化大语言模型 (LLM)
        self.llm = ChatOpenAI(
            model=model,
            openai_api_key=api_key,
            openai_api_base=base_url,
            temperature=temperature,
            streaming=False,
        )

        # 2. 加载工具
        self.tools = get_tools()
        if extra_tools:
            self.tools.extend(extra_tools)

        self.verbose = verbose

        # 3. 定义系统提示词
        self.system_prompt = """
        你是一个科研助手，可以帮助用户搜索 arXiv 论文、下载并解析论文内容，以及回答相关问题。
        你可以使用以下工具：搜索论文、解析论文并存入知识库，以及查询已存储的论文知识。

        当用户要求搜索某个领域的论文时，使用 fetch_arxiv_papers 工具。
        当用户提供一篇论文的 HTML 文件路径（或内容）并希望存入知识库时，使用 ingest_paper_tool 或 ingest_paper_from_html_string_tool。
        当用户询问已存储论文的具体内容时，使用 query_knowledge_base 或 query_paper_by_id 工具。
        如果用户的问题不涉及这些工具，你可以根据自己的知识直接回答。

        注意：
        - 调用工具前，请仔细阅读工具的参数说明。
        - 一次调用最多使用一个工具，完成后再继续。
        - 如果工具返回错误，请向用户说明并提供建议。
        """

        # 4. 使用 create_agent 创建 Agent
        self.agent = create_agent(
            model=self.llm,
            tools=self.tools,
            system_prompt=self.system_prompt,
        )

        # 5. 初始化会话管理器
        self.session_manager = SessionManager(storage_dir=session_storage_dir)

        if self.verbose:
            logger.info(
                "Agent 初始化成功，模型：%s，工具数量：%d，会话存储：%s",
                model,
                len(self.tools),
                session_storage_dir,
            )

    def _format_messages(self, user_input: str, chat_history: Optional[List[Dict]] = None) -> List:
        """
        将用户输入和对话历史格式化为 create_agent 期望的消息列表。
        输入格式：[{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
        输出格式：[HumanMessage(...), AIMessage(...), HumanMessage(...)]
        """
        messages = []
        if chat_history:
            for msg in chat_history:
                role = msg.get("role")
                content = msg.get("content", "")
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))

        # 添加当前用户输入
        messages.append(HumanMessage(content=user_input))
        return messages

    def run(self, user_input: str, chat_history: Optional[List[Dict]] = None) -> str:
        """
        同步执行 Agent 对话（使用显式传入的对话历史）。
        """
        messages = self._format_messages(user_input, chat_history)
        result = self.agent.invoke({"messages": messages})
        final_message = result["messages"][-1]
        return final_message.content

    async def arun(self, user_input: str, chat_history: Optional[List[Dict]] = None) -> str:
        """
        异步执行 Agent 对话（使用显式传入的对话历史）。
        """
        messages = self._format_messages(user_input, chat_history)
        result = await self.agent.ainvoke({"messages": messages})
        final_message = result["messages"][-1]
        return final_message.content

    # ==================== 集成会话管理的新增方法 ====================

    def run_with_session(self, session_id: str, user_input: str) -> str:
        """
        使用会话管理器自动处理对话历史的同步方法。

        参数:
            session_id: 会话 ID（若不存在则自动创建）
            user_input: 用户当前输入

        返回:
            Agent 的回复文本
        """
        # 1. 确保会话存在
        session = self.session_manager.get_session(session_id)
        if session is None:
            # 自动创建会话（标题将在保存第一条用户消息时更新）
            session_id = self.session_manager.create_session()
            chat_history = []
            if self.verbose:
                logger.info(f"自动创建新会话: {session_id}")
        else:
            chat_history = session.get("messages", [])

        # 2. 保存用户消息（持久化）
        self.session_manager.save_message(session_id, "user", user_input)

        # 3. 调用 Agent
        try:
            response = self.run(user_input, chat_history)
        except Exception as e:
            logger.error(f"Agent 执行失败: {e}")
            response = f"抱歉，处理您的请求时出错：{str(e)}"

        # 4. 保存助手回复
        self.session_manager.save_message(session_id, "assistant", response)

        return response

    async def arun_with_session(self, session_id: str, user_input: str) -> str:
        """
        使用会话管理器自动处理对话历史的异步方法。
        """
        # 1. 确保会话存在
        session = self.session_manager.get_session(session_id)
        if session is None:
            session_id = self.session_manager.create_session()
            chat_history = []
            if self.verbose:
                logger.info(f"自动创建新会话: {session_id}")
        else:
            chat_history = session.get("messages", [])

        # 2. 保存用户消息
        self.session_manager.save_message(session_id, "user", user_input)

        # 3. 异步调用 Agent
        try:
            response = await self.arun(user_input, chat_history)
        except Exception as e:
            logger.error(f"Agent 异步执行失败: {e}")
            response = f"抱歉，处理您的请求时出错：{str(e)}"

        # 4. 保存助手回复
        self.session_manager.save_message(session_id, "assistant", response)

        return response

    # 便捷方法：创建新会话并返回 session_id
    def create_new_session(self, title: str = "新对话") -> str:
        """
        创建一个新的空会话并返回其 ID。
        """
        return self.session_manager.create_session(title)

    def get_session_history(self, session_id: str) -> List[Dict]:
        """
        获取指定会话的完整对话历史（原始消息列表）。
        """
        return self.session_manager.get_history_messages(session_id)

    def list_all_sessions(self) -> List[Dict]:
        """
        列出所有已保存的会话摘要信息。
        """
        return self.session_manager.list_sessions()

    def delete_session(self, session_id: str) -> bool:
        """
        删除指定的会话。
        """
        return self.session_manager.delete_session(session_id)


# 全局单例（可选，建议在应用层管理生命周期）
_agent_instance = None


def get_agent(**kwargs) -> ResearchAgent:
    """
    获取全局单例 Agent 实例。
    支持传入自定义参数（仅在首次初始化时生效）。
    """
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = ResearchAgent(**kwargs)
    return _agent_instance