"""凌泽对话历史持久化。

每个会话存为 data/chat/{session_id}.json，结构：
{
  "id": "YYYYMMDD_HHMMSS_ffffff",
  "title": "首问截断",
  "created_at": "ISO 时间",
  "updated_at": "ISO 时间",
  "messages": [{"role": "user"|"assistant", "content": "..."}],
  "rag": {
    "performed": true,
    "sources": [{"id": "0470", "relevance_score": 0.937}, ...],
    "full_text_select": ["0470", ...]
  }
}

关键约定（论文库安全）：
- rag.sources 与 full_text_select 只存文献「四位编号 id」，不存 summary / 全文内容。
- 加载时按 id 从当前索引 records 重建，论文库更新后历史引用自动指向最新内容；
  id 已从库中删除则自动跳过，不会崩。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402


def new_session_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def _user_dir(user: Optional[str]) -> Path:
    return config.CHAT_DIR / user if user else config.CHAT_DIR


def session_path(session_id: str, user: Optional[str] = None) -> Path:
    return _user_dir(user) / (session_id + ".json")


def list_sessions(user: Optional[str] = None) -> List[Dict[str, Any]]:
    """按更新时间倒序返回会话摘要列表。"""
    out: List[Dict[str, Any]] = []
    d = _user_dir(user)
    if not d.exists():
        return out
    for p in d.glob("*.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        msgs = data.get("messages") or []
        out.append({
            "id": data.get("id", p.stem),
            "title": data.get("title") or "（无标题）",
            "updated_at": data.get("updated_at", ""),
            "message_count": len(msgs),
        })
    out.sort(key=lambda s: s.get("updated_at", ""), reverse=True)
    return out


def load_session(session_id: str, user: Optional[str] = None) -> Optional[Dict[str, Any]]:
    p = session_path(session_id, user)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_session(data: Dict[str, Any], user: Optional[str] = None) -> None:
    _user_dir(user).mkdir(parents=True, exist_ok=True)
    d = dict(data)
    now = datetime.now().isoformat(timespec="seconds")
    d.setdefault("created_at", now)
    d["updated_at"] = now
    session_path(d["id"], user).write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def delete_session(session_id: str, user: Optional[str] = None) -> bool:
    p = session_path(session_id, user)
    if p.exists():
        p.unlink()
        return True
    return False
