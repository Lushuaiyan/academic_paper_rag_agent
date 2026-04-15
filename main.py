# main.py
import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中（若使用 -m 方式则无需此行）
sys.path.insert(0, str(Path(__file__).parent))

from src.agent.executor import ResearchAgent

def main():
    print("正在初始化科研助手 Agent...")
    agent = ResearchAgent(verbose=True)
    print("初始化完成！输入 'quit' 或 'exit' 退出。")

    while True:
        user_input = input("\n你: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            print("再见！")
            break
        try:
            response = agent.run(user_input)
            print(f"助手: {response}")
        except Exception as e:
            print(f"出错: {e}")

if __name__ == "__main__":
    main()
