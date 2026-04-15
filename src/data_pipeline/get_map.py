import json

def flatten_category_mapping_correct(input_json_path: str, output_json_path: str = None):
    """
    读取爬虫生成的 JSON，提取所有 subfield 的 subfield_name 和 category_code，
    生成一个 name -> list of codes 的映射表。

    参数:
        input_json_path: 爬虫输出的 JSON 文件路径
        output_json_path: 可选，保存映射表的 JSON 文件路径（不提供则只打印）
    
    返回:
        dict: 映射表 { "subfield_name": ["category_code1", "category_code2", ...] }
    """
    with open(input_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    mapping = {}
    for discipline_item in data:
        for field in discipline_item.get("fields", []):
            for subfield in field.get("subfields", []):
                name = subfield.get("subfield_name")
                code = subfield.get("category_code")
                if name and code:
                    # 使用列表存储所有 code
                    if name not in mapping:
                        mapping[name] = []
                    # 可选：去重（若不需要去重，直接 append）
                    if code not in mapping[name]:  # 去重保留唯一 code
                        mapping[name].append(code)
                    # 若不需要去重，直接使用 mapping[name].append(code)
    
    if output_json_path:
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(mapping, f, ensure_ascii=False)
        print(f"映射表已保存至: {output_json_path}")
    else:
        print(json.dumps(mapping, ensure_ascii=False))
    
    return mapping

if __name__ == "__main__":
    mapping = flatten_category_mapping_correct(
        input_json_path="./data/arxiv_router.json",
        output_json_path="./data/name_to_code.json"
    )
    # 映射表格式示例：
    # { "Astrophysics of Galaxies": ["astro-ph.GA"], "Machine Learning": ["cs.LG", "stat.ML"], ... }