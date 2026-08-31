"""凌泽多身份模块：身份 / 密钥 / 显示名 / 口令。

数据源 users.json（gitignored，与 keys.json 同性质），结构：
{
  "identities": [
    {"id": "POLARIS_Default", "display": "POLARIS_Default", "public": true,
     "deepseek": "sk-...", "dashscope": "sk-..."},
    {"id": "POLARIS_01", "display": "POLARIS_01", "public": false, "passcode": "POLARIS",
     "deepseek": "sk-...", "dashscope": "sk-..."}
  ]
}
- POLARIS_Default：公用身份，显示名不可改，无口令。
- POLARIS_01..05：私有身份，显示名可改，切换需口令（仅数字字母，默认 POLARIS）。
"""
from __future__ import annotations

import json
import re
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402

DEFAULT_IDENTITY = "POLARIS_Default"
DEFAULT_PASSCODE = "POLARIS"

_lock = threading.Lock()


def load_identities() -> List[Dict[str, Any]]:
    """读 users.json 返回 identities 列表；文件缺失或损坏返回空列表。"""
    p = config.USERS_PATH
    if not p.exists():
        return []
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    if isinstance(data, dict):
        ids = data.get("identities") or []
        return ids if isinstance(ids, list) else []
    return []


def get_identity(identity_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if not identity_id:
        return None
    for i in load_identities():
        if i.get("id") == identity_id:
            return i
    return None


def identity_ids() -> List[str]:
    return [i.get("id") for i in load_identities() if i.get("id")]


def is_public(identity_id: Optional[str]) -> bool:
    i = get_identity(identity_id)
    return bool(i and i.get("public"))


def display_name(identity_id: Optional[str]) -> str:
    i = get_identity(identity_id)
    if not i:
        return identity_id or ""
    return (i.get("display") or "").strip() or (i.get("id") or "")


def check_passcode(identity_id: str, code: Optional[str]) -> bool:
    i = get_identity(identity_id)
    if not i:
        return False
    if i.get("public"):
        return True
    return (i.get("passcode") or DEFAULT_PASSCODE) == (code or "")


def resolve_key(identity_id: Optional[str], provider: str) -> str:
    """返回指定身份的 provider 密钥（deepseek/dashscope）；缺失返回空串。"""
    i = get_identity(identity_id)
    if i:
        return (i.get(provider) or "").strip()
    return ""


def _valid_passcode(code: Optional[str]) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9]+", code or ""))


def _save(identities: List[Dict[str, Any]]) -> None:
    with _lock:
        config.USERS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = config.USERS_PATH.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps({"identities": identities}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(config.USERS_PATH)


def rename_identity(identity_id: str, new_display: str) -> str:
    """改私有身份显示名；成功返回空串，失败返回错误说明。"""
    i = get_identity(identity_id)
    if not i:
        return "身份不存在"
    if i.get("public"):
        return "公共身份的名称不可修改"
    new_display = (new_display or "").strip()
    if not new_display:
        return "显示名不能为空"
    if len(new_display) > 30:
        return "显示名过长（不超过 30 字符）"
    ids = load_identities()
    for it in ids:
        if it.get("id") == identity_id:
            it["display"] = new_display
    _save(ids)
    return ""


def set_passcode(identity_id: str, new_code: str) -> str:
    """改私有身份口令；成功返回空串，失败返回错误说明。"""
    i = get_identity(identity_id)
    if not i:
        return "身份不存在"
    if i.get("public"):
        return "公共身份无口令"
    if not _valid_passcode(new_code):
        return "口令只能由数字和大小写字母组成"
    ids = load_identities()
    for it in ids:
        if it.get("id") == identity_id:
            it["passcode"] = new_code
    _save(ids)
    return ""
