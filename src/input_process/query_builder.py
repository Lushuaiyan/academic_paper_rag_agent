# query_builder.py
"""
arXiv 查询构建模块
将提取的主题短语转换为符合 arXiv API 的查询字符串。
利用 name_to_code.json 映射分类名到分类代码。
"""

import json
import re
import os
from typing import List, Optional, Tuple, Dict, Union

class ArxivQueryBuilder:
    """
    arXiv 查询构建器，将用户主题短语转换为 cat:... AND all:... 格式。
    """

    def __init__(self, mapping_path: str = "./data/name_to_code.json"):
        """
        初始化构建器。

        Args:
            mapping_path: 分类名到代码的 JSON 文件路径。
        """
        self.mapping_path = mapping_path
        self.name_to_codes: Dict[str, List[str]] = {}
        self._load_mapping()

        # 可选的简易中文映射（中文分类名 -> 英文分类名）
        self.chinese_to_english = {
            "计算机视觉": "Computer Vision and Pattern Recognition",
            "目标检测": "Computer Vision and Pattern Recognition",
            "图像分割": "Computer Vision and Pattern Recognition",
            "机器学习": "Machine Learning",
            "深度学习": "Machine Learning",
            "自然语言处理": "Computation and Language",
            "语音识别": "Audio and Speech Processing",
            "强化学习": "Machine Learning",
            "机器人": "Robotics",
            "推荐系统": "Information Retrieval",
            "图神经网络": "Machine Learning",
            "人工智能": "Artificial Intelligence",
            "数据挖掘": "Databases",
            "信息检索": "Information Retrieval",
            "计算机安全": "Cryptography and Security",
            "软件工程": "Software Engineering",
            "操作系统": "Operating Systems",
            "网络": "Networking and Internet Architecture",
            "分布式系统": "Distributed, Parallel, and Cluster Computing",
            "量子计算": "Quantum Physics",  # 近似
            "生物信息学": "Quantitative Methods",
            "医学图像": "Image and Video Processing",
            "信号处理": "Signal Processing",
            "控制理论": "Systems and Control",
            "优化": "Optimization and Control",
        }

    def _load_mapping(self):
        """加载 JSON 映射文件。"""
        if not os.path.exists(self.mapping_path):
            raise FileNotFoundError(f"映射文件不存在: {self.mapping_path}")
        with open(self.mapping_path, 'r', encoding='utf-8') as f:
            self.name_to_codes = json.load(f)

    def _match_category(self, phrase: str) -> Optional[str]:
        """
        在短语中匹配分类名，返回第一个匹配的分类代码（若有多个取第一个）。

        Args:
            phrase: 用户主题短语（英文）。

        Returns:
            分类代码，如 "cs.CV"，若未匹配到则返回 None。
        """
        phrase_lower = phrase.lower()
        best_match = None
        best_length = 0

        for cat_name, codes in self.name_to_codes.items():
            # 将分类名中的连字符和空格规范化
            cat_name_norm = re.sub(r'[-_/]', ' ', cat_name).lower()
            # 若分类名完整出现在短语中
            if cat_name_norm in phrase_lower:
                # 选择最长匹配
                if len(cat_name_norm) > best_length:
                    best_length = len(cat_name_norm)
                    best_match = codes[0]  # 取第一个代码
        return best_match

    def _translate_chinese_to_english_category(self, phrase: str) -> Tuple[str, str]:
        """
        尝试将中文短语中的中文分类关键词替换为英文分类名，并返回英文短语和匹配到的代码。

        Args:
            phrase: 中文短语。

        Returns:
            (英文短语, 匹配的分类代码或 None)
        """
        # 简单替换：找到匹配的中文词，替换为英文分类名
        found_cat_code = None
        translated_phrase = phrase
        for chinese, english in self.chinese_to_english.items():
            if chinese in phrase:
                # 获取对应代码
                codes = self.name_to_codes.get(english, [])
                if codes and not found_cat_code:
                    found_cat_code = codes[0]
                # 将中文词替换为英文，便于后续 all 部分使用英文
                translated_phrase = translated_phrase.replace(chinese, english)
        return translated_phrase, found_cat_code

    def build_query(self, topic_phrase: str, language: str = "english") -> str:
        """
        根据主题短语构建 arXiv 查询字符串。

        Args:
            topic_phrase: 从 TopicExtractor 提取出的短语（英文或中文）。
            language: 短语语言，'english' 或 'chinese'。

        Returns:
            arXiv 查询字符串，例如 "cat:cs.CV AND all:object detection"。
        """
        if not topic_phrase:
            return ""

        # 处理中文输入
        if language == "chinese":
            # 尝试翻译并获取分类代码
            english_phrase, cat_code = self._translate_chinese_to_english_category(topic_phrase)
            # 如果未通过翻译获取到，尝试直接用英文匹配（可能短语中有英文词）
            if not cat_code:
                cat_code = self._match_category(english_phrase)
            # 用于 all 部分：移除分类名，保留关键词
            all_part = self._extract_keywords(english_phrase, cat_code)
        else:
            cat_code = self._match_category(topic_phrase)
            all_part = self._extract_keywords(topic_phrase, cat_code)

        # 构建查询字符串
        parts = []
        if cat_code:
            parts.append(f"cat:{cat_code}")
        if all_part:
            # 清理多余空格，转换为小写（arXiv 不区分大小写）
            all_clean = re.sub(r'\s+', ' ', all_part).strip().lower()
            if all_clean:
                parts.append(f"all:{all_clean}")

        if not parts:
            # 如果什么都没有，就只使用全部短语作为 all
            clean = re.sub(r'\s+', ' ', topic_phrase).strip().lower()
            return f"all:{clean}"

        return " AND ".join(parts)

    def _extract_keywords(self, phrase: str, matched_cat_code: Optional[str]) -> str:
        """
        从短语中提取除分类名以外的关键词部分。

        Args:
            phrase: 英文短语。
            matched_cat_code: 匹配到的分类代码（用于反查分类名并移除）。

        Returns:
            剩余的关键词字符串。
        """
        if not phrase:
            return ""

        # 如果匹配到了分类代码，找到对应的分类名并从短语中移除
        if matched_cat_code:
            for cat_name, codes in self.name_to_codes.items():
                if matched_cat_code in codes:
                    # 移除分类名（忽略大小写）
                    pattern = re.compile(re.escape(cat_name), re.IGNORECASE)
                    phrase = pattern.sub('', phrase)
                    break

        # 移除常见停用词和连接词
        stop_words = {"and", "or", "of", "in", "for", "with", "on", "the", "a", "an"}
        words = phrase.split()
        filtered = [w for w in words if w.lower() not in stop_words]
        return ' '.join(filtered)

    def query_from_topic(self, topic_phrase: str, language: str = "english") -> str:
        """
        便捷方法：等同于 build_query。
        """
        return self.build_query(topic_phrase, language)


# 使用示例
if __name__ == "__main__":
    builder = ArxivQueryBuilder("./data/name_to_code.json")

    test_phrases = [
        ("computer vision object detection", "english"),
        ("graph neural networks recommender systems", "english"),
        ("large language model inference acceleration", "english"),
        ("medical image segmentation U-Net", "english"),
        ("reinforcement learning robot control", "english"),
        ("计算机视觉 目标检测", "chinese"),
        ("图神经网络 推荐系统", "chinese"),
        ("大语言模型 推理加速", "chinese"),
    ]

    for phrase, lang in test_phrases:
        query = builder.build_query(phrase, language=lang)
        print(f"短语: {phrase} ({lang})")
        print(f"查询: {query}\n")