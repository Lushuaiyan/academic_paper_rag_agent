import requests
import re
import json
from typing import Optional

class IntentClassifier:
    """
    基于 Ollama 本地模型的意图识别器
    使用少样本提示（few-shot prompting）返回意图编号
    """

    def __init__(self, model: str = "qwen2.5:1.5b", base_url: str = "http://localhost:11434"):
        """
        初始化分类器

        :param model: Ollama 模型名称
        :param base_url: Ollama 服务地址
        """
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.api_generate = f"{self.base_url}/api/generate"

        # 意图定义
        self.intents = {
            1: "搜集某领域论文",
            2: "查询某论文的内容",
            3: "解读某论文",
            0: "其他或闲聊"
        }

        # 少样本提示模板
        self.few_shot_prompt = """你是一个意图识别助手，请将用户输入分类到以下意图之一，并只回复对应的数字编号，不要解释。

意图编号及说明：
1 - 搜集某领域论文（用户想查找、检索、收集某个研究领域或主题的相关论文）
2 - 查询某论文的内容（用户想了解某篇具体论文的摘要、方法、结论等信息，不要求深度解读）
3 - 解读某论文（用户要求解释、分析、讲解某篇论文的细节、贡献或思想）
0 - 其他或闲聊（与学术论文无关的对话）

示例：
用户：帮我找一些关于强化学习的论文
意图：1

用户：Attention Is All You Need 这篇论文讲了什么？
意图：2

用户：解读一下BERT模型的论文
意图：3

用户：你好啊
意图：0

用户：今天吃什么
意图：0

现在请对以下用户输入进行分类（只回复数字）：
用户：{user_input}
意图："""

    def _extract_number(self, text: str) -> int:
        """
        从模型回复中提取第一个数字作为意图编号
        若未找到有效数字则返回 0（其他意图）
        """
        # 去除空白字符
        text = text.strip()
        # 尝试匹配单独的数字（可能带有正负号，但我们只关心 0-9）
        match = re.search(r'\b([0-9])\b', text)
        if match:
            num = int(match.group(1))
            if num in self.intents:
                return num
        # 若没有匹配或数字超出范围，返回 0
        return 0

    def predict(self, user_input: str, temperature: float = 0.0) -> int:
        """
        对用户输入进行意图识别

        :param user_input: 用户输入的文本
        :param temperature: 模型温度，0 表示确定性输出
        :return: 意图编号 (0, 1, 2, 3)
        """
        # 构建完整提示词
        prompt = self.few_shot_prompt.format(user_input=user_input)

        # 请求 Ollama API
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": 5  # 限制生成长度，只需返回一个数字
            }
        }

        try:
            response = requests.post(self.api_generate, json=payload, timeout=30)
            response.raise_for_status()
            result = response.json()
            generated_text = result.get("response", "").strip()
        except Exception as e:
            print(f"调用 Ollama 失败: {e}")
            return 0

        # 解析数字
        intent_id = self._extract_number(generated_text)
        return intent_id

    def get_intent_name(self, intent_id: int) -> str:
        """根据编号获取意图名称"""
        return self.intents.get(intent_id, "未知意图")


# 使用示例
if __name__ == "__main__":
    # 请确保 Ollama 服务已启动，且已下载 qwen2.5:1.5b 模型
    # 启动命令：ollama serve （默认在后台运行）
    # 下载模型：ollama pull qwen2.5:1.5b

    classifier = IntentClassifier()

    test_inputs = [
        "帮我找一些关于深度学习的论文",
        "Attention Is All You Need 论文的主要内容是什么？",
        "解读一下 ResNet 这篇论文",
        "你好，今天天气怎么样",
        "我想收集 NLP 领域的综述文章"
    ]

    for inp in test_inputs:
        intent_id = classifier.predict(inp)
        intent_name = classifier.get_intent_name(intent_id)
        print(f"输入: {inp}\n识别意图: {intent_id} - {intent_name}\n")