# src/agent/session_manager.py
import json
import os
import uuid
from datetime import datetime
from typing import List, Dict, Optional
from pathlib import Path

class SessionManager:
    """管理对话会话的持久化存储"""

    def __init__(self, storage_dir: str = "./conversation_history"):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def _get_session_path(self, session_id: str) -> Path:
        """获取会话文件的完整路径"""
        return self.storage_dir / f"{session_id}.json"

    def create_session(self, title: str = "新对话") -> str:
        """创建一个新会话，返回会话ID"""
        session_id = str(uuid.uuid4())
        session_data = {
            "id": session_id,
            "title": title,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "messages": []  # 每项格式: {"role": "user/assistant", "content": "..."}
        }
        self._save_session(session_id, session_data)
        return session_id

    def get_session(self, session_id: str) -> Optional[Dict]:
        """加载指定会话数据"""
        path = self._get_session_path(session_id)
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_message(self, session_id: str, role: str, content: str):
        """向会话中添加一条消息并保存"""
        session = self.get_session(session_id)
        if session is None:
            raise ValueError(f"会话 {session_id} 不存在")

        session["messages"].append({
            "role": role,
            "content": content
        })
        session["updated_at"] = datetime.now().isoformat()

        # 自动更新标题（取第一条用户消息的前20字）
        if session["title"] == "新对话" and role == "user" and len(session["messages"]) == 1:
            session["title"] = content[:20] + ("..." if len(content) > 20 else "")

        self._save_session(session_id, session)

    def _save_session(self, session_id: str, session_data: Dict):
        """保存会话数据到文件"""
        path = self._get_session_path(session_id)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(session_data, f, ensure_ascii=False, indent=2)

    def list_sessions(self) -> List[Dict]:
        """列出所有会话（按更新时间倒序）"""
        sessions = []
        for file in self.storage_dir.glob("*.json"):
            try:
                with open(file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    sessions.append({
                        "id": data["id"],
                        "title": data["title"],
                        "created_at": data["created_at"],
                        "updated_at": data["updated_at"],
                        "message_count": len(data["messages"])
                    })
            except Exception:
                continue
        sessions.sort(key=lambda x: x["updated_at"], reverse=True)
        return sessions

    def delete_session(self, session_id: str) -> bool:
        """删除指定会话"""
        path = self._get_session_path(session_id)
        if path.exists():
            path.unlink()
            return True
        return False

    def get_history_messages(self, session_id: str) -> List[Dict]:
        """获取会话的对话历史（供Agent使用）"""
        session = self.get_session(session_id)
        if session is None:
            return []
        return session["messages"]