"""
auth.py
=======
登录 / 注册 / 当前用户辅助函数。

设计原则：
  · 接口结构齐全；后期换 bcrypt + JWT 时只需修改函数体，不动调用方。
  · 密码先按明文存储与比对（注释中标记 TODO），避免引入 bcrypt 依赖。
  · 会话状态用 Flask 内置 session（cookie），简单够用。

外部使用：
    from auth import (
        register_user, login_user, logout_user, current_user,
        login_required, role_required,
    )
"""

import sqlite3
from functools import wraps

from flask import session, jsonify, redirect, request

from db_helper import open_db


# ---------------- 数据访问 ----------------

def _row_to_dict(row, cols):
    if row is None:
        return None
    return dict(zip(cols, row))


def _query_user_by_username(username: str):
    cols = ("id", "username", "password", "real_name", "role", "class_id")
    with open_db() as conn:
        cur = conn.execute(
            "SELECT id, username, password, real_name, role, class_id "
            "FROM users WHERE username = ?",
            (username,),
        )
        return _row_to_dict(cur.fetchone(), cols)


def _query_user_by_id(uid: int):
    cols = ("id", "username", "password", "real_name", "role", "class_id")
    with open_db() as conn:
        cur = conn.execute(
            "SELECT id, username, password, real_name, role, class_id "
            "FROM users WHERE id = ?",
            (uid,),
        )
        return _row_to_dict(cur.fetchone(), cols)


# ---------------- 注册 ----------------

def register_user(username: str, password: str, real_name: str, role: str,
                  class_id=None) -> tuple:
    """
    返回 (ok, payload)
        ok=True  -> payload 是新用户 dict
        ok=False -> payload 是错误消息字符串
    """
    if role not in ("teacher", "student"):
        return False, "角色必须是 teacher 或 student"
    if not username or not password:
        return False, "账号和密码不能为空"

    if _query_user_by_username(username):
        return False, "该账号已被注册"

    # 学生必须绑班；老师不在这里绑（建班后再回填）
    if role == "student":
        if not class_id:
            return False, "学生注册必须选择班级"
        with open_db() as conn:
            cur = conn.execute("SELECT id FROM classes WHERE id = ?", (class_id,))
            if not cur.fetchone():
                return False, "选择的班级不存在"

    # TODO 后期改 bcrypt：password = bcrypt.hashpw(password, bcrypt.gensalt())
    try:
        with open_db() as conn:
            conn.execute(
                "INSERT INTO users (username, password, real_name, role, class_id) "
                "VALUES (?, ?, ?, ?, ?)",
                (username, password, real_name or "", role,
                 class_id if role == "student" else None),
            )
            conn.commit()
    except sqlite3.IntegrityError as exc:
        return False, f"注册失败：{exc}"

    user = _query_user_by_username(username)
    user.pop("password", None)
    return True, user


# ---------------- 登录 / 退出 ----------------

def login_user(username: str, password: str) -> tuple:
    user = _query_user_by_username(username)
    if not user:
        return False, "用户不存在"

    # TODO 后期改 bcrypt.checkpw(...)
    if user["password"] != password:
        return False, "密码错误"

    session["user_id"] = user["id"]
    session.permanent = True
    user.pop("password", None)
    return True, user


def logout_user():
    session.pop("user_id", None)


# ---------------- 当前用户 ----------------

def current_user():
    """返回当前登录用户 dict（不含 password），未登录返回 None"""
    uid = session.get("user_id")
    if not uid:
        return None
    user = _query_user_by_id(uid)
    if user:
        user.pop("password", None)
    return user


# ---------------- 装饰器 ----------------

def login_required(view):
    """API 接口用：未登录返回 401 JSON"""
    @wraps(view)
    def wrapper(*args, **kwargs):
        if not current_user():
            return jsonify({"success": False, "error": "未登录", "code": "AUTH_REQUIRED"}), 401
        return view(*args, **kwargs)
    return wrapper


def role_required(*allowed_roles):
    """限制角色访问，例：@role_required('teacher')"""
    def deco(view):
        @wraps(view)
        def wrapper(*args, **kwargs):
            user = current_user()
            if not user:
                return jsonify({"success": False, "error": "未登录", "code": "AUTH_REQUIRED"}), 401
            if user["role"] not in allowed_roles:
                return jsonify({
                    "success": False,
                    "error":   f"仅 {' / '.join(allowed_roles)} 可访问此接口",
                    "code":    "ROLE_FORBIDDEN",
                }), 403
            return view(*args, **kwargs)
        return wrapper
    return deco


def page_login_required(view):
    """页面用：未登录直接 302 到 /login"""
    @wraps(view)
    def wrapper(*args, **kwargs):
        if not current_user():
            return redirect("/login")
        return view(*args, **kwargs)
    return wrapper
