# query_purification.py
"""
查询净化模块：专用于“搜集论文”意图，从用户原始输入中提取用于学术检索的主题/领域短语。
使用本地 Ollama 小模型 + 少样本提示，强制输出固定格式：EXTRACTED: 短语内容
"""

import re
import logging
from typing import Optional

from langchain_ollama import ChatOllama
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
)
from langchain_core.output_parsers import BaseOutputParser
from langchain_core.exceptions import OutputParserException

logger = logging.getLogger(__name__)


class ExtractedQueryOutputParser(BaseOutputParser[str]):
    """自定义输出解析器，从 'EXTRACTED: ...' 格式中提取纯文本。"""

    def parse(self, text: str) -> str:
        text = text.strip()
        match = re.search(r"EXTRACTED:\s*(.*)", text, re.IGNORECASE | re.DOTALL)
        if match:
            extracted = match.group(1).strip()
            if extracted:
                return extracted

        # 回退：取第一行非空内容
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines:
            first_line = lines[0]
            logger.warning(f"未找到 EXTRACTED 标记，使用首行作为提取结果: {first_line}")
            return first_line

        raise OutputParserException(f"无法从输出中提取查询内容: {text}")

    @property
    def _type(self) -> str:
        return "extracted_query_parser"


class TopicExtractor:
    """
    用于“搜集论文”意图的主题提取器，输出可用于 arXiv 搜索的领域短语。

    示例:
        extractor = TopicExtractor(model="qwen2.5:1.5b")
        topic = extractor.extract("帮我找一些关于计算机视觉中目标检测的最新论文。")
        # 预期返回: "computer vision object detection" 或 "计算机视觉 目标检测"
    """

    def __init__(
        self,
        model: str = "qwen2.5:1.5b",
        temperature: float = 0.0,
        max_tokens: int = 80,
        base_url: str = "http://localhost:11434",
        timeout: int = 30,
        output_language: str = "english",  # 可选 "english" 或 "chinese"
    ):
        """
        初始化主题提取器。

        Args:
            model: Ollama 模型名称。
            temperature: 模型温度，0 表示确定性输出。
            max_tokens: 最大生成 token 数。
            base_url: Ollama 服务地址。
            timeout: 请求超时时间（秒）。
            output_language: 期望输出的语言，'english' 或 'chinese'。
        """
        self.model = model
        self.output_language = output_language
        self.llm = ChatOllama(
            model=model,
            temperature=temperature,
            num_predict=max_tokens,
            base_url=base_url,
            timeout=timeout,
        )
        self.parser = ExtractedQueryOutputParser()
        self.prompt = self._build_few_shot_prompt()

    def _build_few_shot_prompt(self) -> ChatPromptTemplate:
        """构建针对论文搜索主题提取的少样本提示。"""
        # 根据输出语言选择示例
        if self.output_language == "english":
            examples = [
                {
                    "input": "帮我找一些关于计算机视觉中目标检测的最新论文。",
                    "output": "EXTRACTED: computer vision object detection",
                },
                {
                    "input": "我想找图神经网络在推荐系统中的应用的论文。",
                    "output": "EXTRACTED: graph neural networks recommender systems",
                },
                {
                    "input": "最近有没有关于大语言模型推理加速的文章？",
                    "output": "EXTRACTED: large language model inference acceleration",
                },
                {
                    "input": "找一下医学图像分割的论文，最好是U-Net相关的。",
                    "output": "EXTRACTED: medical image segmentation U-Net",
                },
                {
                    "input": "收集一些关于强化学习在机器人控制中的论文。",
                    "output": "EXTRACTED: reinforcement learning robot control",
                },
            ]
        else:
            examples = [
                {
                    "input": "帮我找一些关于计算机视觉中目标检测的最新论文。",
                    "output": "EXTRACTED: 计算机视觉 目标检测",
                },
                {
                    "input": "我想找图神经网络在推荐系统中的应用的论文。",
                    "output": "EXTRACTED: 图神经网络 推荐系统",
                },
                {
                    "input": "最近有没有关于大语言模型推理加速的文章？",
                    "output": "EXTRACTED: 大语言模型 推理加速",
                },
                {
                    "input": "找一下医学图像分割的论文，最好是U-Net相关的。",
                    "output": "EXTRACTED: 医学图像分割 U-Net",
                },
                {
                    "input": "收集一些关于强化学习在机器人控制中的论文。",
                    "output": "EXTRACTED: 强化学习 机器人控制",
                },
            ]

        example_prompt = ChatPromptTemplate.from_messages(
            [("human", "{input}"), ("ai", "{output}")]
        )
        few_shot_prompt = FewShotChatMessagePromptTemplate(
            example_prompt=example_prompt,
            examples=examples,
        )

        lang_hint = "English keywords" if self.output_language == "english" else "Chinese keywords"

        system_message = (
            "你是一个学术检索助手。用户想要搜集某个领域的论文。"
            "请从用户消息中提取出用于搜索论文的**主题/领域短语**。"
            f"输出必须是简洁的{lang_hint}，保留上位词和下位词的组合，删除所有请求性话语（如'帮我找'、'最新'）。"
            "不要回答用户的问题，只提取核心主题短语。"
            "必须严格按以下格式输出，不要添加任何解释、前缀或后缀：\n"
            "EXTRACTED: <主题短语>"
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_message),
                few_shot_prompt,
                ("human", "{input}"),
            ]
        )
        return prompt

    def extract(self, user_input: str) -> str:
        """
        从用户输入中提取用于论文搜索的主题短语。

        Args:
            user_input: 用户原始输入文本。

        Returns:
            纯文本主题短语（英文或中文）。

        Raises:
            ValueError: 如果输入为空。
        """
        if not user_input or not user_input.strip():
            raise ValueError("用户输入不能为空")

        chain = self.prompt | self.llm | self.parser

        try:
            extracted = chain.invoke({"input": user_input.strip()})
            logger.info(f"主题提取成功: '{user_input[:30]}...' -> '{extracted}'")
            return extracted
        except OutputParserException as e:
            logger.error(f"输出解析失败: {e}")
            return self._fallback_extraction(user_input)
        except Exception as e:
            logger.error(f"模型调用异常: {e}")
            return self._fallback_extraction(user_input)

    def _fallback_extraction(self, user_input: str) -> str:
        """当模型输出无法解析时的回退策略。"""
        # 移除常见的请求前缀
        cleaned = re.sub(
            r"(帮我|我想|找一下|收集|有没有|一些|关于|的|最新|论文|文章|资料|搜索|查找|推荐|请|一下)",
            " ",
            user_input,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if len(cleaned) > 100:
            cleaned = cleaned[:100]
        if self.output_language == "english":
            # 简单中译英？不做复杂处理，直接返回清理后的中文，调用方自己处理
            # 但这里我们返回原清洗结果，由上层决定是否翻译
            pass
        logger.warning(f"回退主题提取: {cleaned}")
        return cleaned if cleaned else user_input[:50]


# 异步版本
class AsyncTopicExtractor(TopicExtractor):
    """异步主题提取器。"""

    async def aextract(self, user_input: str) -> str:
        if not user_input or not user_input.strip():
            raise ValueError("用户输入不能为空")

        chain = self.prompt | self.llm | self.parser

        try:
            extracted = await chain.ainvoke({"input": user_input.strip()})
            logger.info(f"异步主题提取成功: '{user_input[:30]}...' -> '{extracted}'")
            return extracted
        except OutputParserException as e:
            logger.error(f"异步输出解析失败: {e}")
            return self._fallback_extraction(user_input)
        except Exception as e:
            logger.error(f"异步模型调用异常: {e}")
            return self._fallback_extraction(user_input)


# 便捷函数
def extract_search_topic(
    user_input: str,
    model: str = "qwen2.5:1.5b",
    output_language: str = "english",
) -> str:
    """
    便捷函数：提取论文搜索主题。

    Args:
        user_input: 用户原始输入。
        model: Ollama 模型名称。
        output_language: 输出语言，'english' 或 'chinese'。

    Returns:
        可用于 arXiv 搜索的主题短语。
    """
    extractor = TopicExtractor(model=model, output_language=output_language)
    return extractor.extract(user_input)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    test_inputs = [
        "帮我找一些关于计算机视觉中目标检测的最新论文。",
        "我想找图神经网络在推荐系统中的应用的论文。",
        "最近有没有关于大语言模型推理加速的文章？",
        "找一下医学图像分割的论文，最好是U-Net相关的。",
        "收集一些关于强化学习在机器人控制中的论文。",
        "查找关于few-shot learning在自然语言处理中的研究。",
    ]

    print("=== 英文输出测试 ===")
    extractor_en = TopicExtractor(model="qwen2.5:1.5b", output_language="english")
    for inp in test_inputs:
        topic = extractor_en.extract(inp)
        print(f"输入: {inp}\n提取: {topic}\n{'-'*40}")

    print("\n=== 中文输出测试 ===")
    extractor_cn = TopicExtractor(model="qwen2.5:1.5b", output_language="chinese")
    for inp in test_inputs:
        topic = extractor_cn.extract(inp)
        print(f"输入: {inp}\n提取: {topic}\n{'-'*40}")