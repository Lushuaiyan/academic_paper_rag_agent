# query_purification.py
"""
查询提取模块：使用本地 Ollama 小模型从用户输入中提取纯查询文本。
支持少样本提示词，强制输出固定格式，无需额外清洗。
"""

import logging
from typing import Optional
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate

logger = logging.getLogger(__name__)


class QueryExtractor:
    """
    使用本地轻量模型提取核心查询，输出格式固定为 "EXTRACTED: 问题内容"
    """

    def __init__(
        self,
        model: str = "qwen2.5:1.5b",  # 推荐非推理模型
        temperature: float = 0.0,
        max_tokens: int = 80,
    ):
        self.model = model
        self.llm = ChatOllama(
            model=model,
            temperature=temperature,
            num_predict=max_tokens,
        )
        self.prompt = self._build_few_shot_prompt()

    def _build_few_shot_prompt(self):
        """
        构建包含少样本示例的提示词模板。
        强制模型输出 "EXTRACTED: 核心问题"
        """

        # 少样本示例（列表形式）
        examples = [
            {
                "input": "我昨天看了Transformer那篇论文，里面提到的Scaled Dot-Product具体是怎么计算的？你最后用中文回答，分点列出。",
                "output": "EXTRACTED: Scaled Dot-Product Attention的计算方法是什么？"
            },
            {
                "input": "请告诉我BERT的预训练任务有哪些？",
                "output": "EXTRACTED: BERT的预训练任务有哪些？"
            },
            {
                "input": "用中文总结一下。",
                "output": "EXTRACTED: 总结"
            }
        ]

        # 将示例转换为提示词消息格式
        example_prompt = ChatPromptTemplate.from_messages([
            ("human", "{input}"),
            ("ai", "{output}")
        ])

        few_shot_prompt = FewShotChatMessagePromptTemplate(
            example_prompt=example_prompt,
            examples=examples,
        )

        # 最终提示词模板：先放少样本示例，再放当前用户输入，并给出严格指令
        final_prompt = ChatPromptTemplate.from_messages([
            ("system", 
             "你是一个查询提取助手。请从用户的消息中提取出用于检索学术论文的**核心问题或关键词**。"
             "忽略所有格式指令（如'用中文回答'、'分点列出'）和无关背景描述。"
             "不要回答用户的问题，只提取核心问题或关键词。"
             "必须严格按以下格式输出，不要添加任何解释、前缀或后缀：\n"
             "EXTRACTED: <核心查询内容>"
            ),
            few_shot_prompt,
            ("human", "{input}")
        ])

        return final_prompt

    def extract_query(self, user_input: str) -> str:
        """
        提取核心查询，并解析固定格式返回纯文本。
        """
        chain = self.prompt | self.llm
        response = chain.invoke({"input": user_input})
        raw_output = response.content.strip()
        logger.debug(f"模型原始输出: {raw_output}")

        # 解析固定格式
        return self._parse_extracted(raw_output, user_input)

    def _parse_extracted(self, raw: str, fallback_input: str) -> str:
        """
        从固定格式 "EXTRACTED: xxx" 中提取内容。
        若模型未遵循格式，启用回退规则。
        """
        if "EXTRACTED:" in raw:
            # 取第一个 EXTRACTED: 后的内容
            extracted = raw.split("EXTRACTED:", 1)[1].strip()
            if extracted:
                return extracted

        # 回退1：如果模型没有输出正确格式，尝试取第一行内容
        first_line = raw.split("\n")[0].strip()
        if first_line and len(first_line) > 2:
            logger.warning(f"模型未遵循格式，使用首行内容: {first_line}")
            return first_line

        # 回退2：取用户输入中的第一个问句
        import re
        match = re.search(r'[^？?]*[？?]', fallback_input)
        if match:
            return match.group(0).strip()

        # 最终回退：返回用户输入的前50字符
        return fallback_input[:50]


# 可选：异步版本
class AsyncQueryExtractor(QueryExtractor):
    async def aextract_query(self, user_input: str) -> str:
        chain = self.prompt | self.llm
        response = await chain.ainvoke({"input": user_input})
        return self._parse_extracted(response.content.strip(), user_input)


if __name__ == "__main__":
    # 测试示例
    logging.basicConfig(level=logging.INFO)

    # 可在此切换模型
    extractor = QueryExtractor(model="qwen2.5:1.5b")

    test_inputs = [
        "我昨天看了那篇关于Attention机制的论文，里面提到的Scaled Dot-Product具体是怎么计算的？你最后用中文回答，并且分点列出步骤。",
        "请告诉我BERT的预训练任务有哪些？",
        "用中文总结一下。",
        "这篇文章的核心贡献是什么？请用英文回答。"
    ]

    for inp in test_inputs:
        query = extractor.extract_query(inp)
        print(f"输入: {inp}\n提取: {query}\n{'-'*50}")