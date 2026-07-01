"""
db_helper.py
============
封装 SQLite 连接的获取，统一打开外键约束、统一 row_factory。
所有业务模块通过 open_db() 拿连接，with-context 自动关闭。
"""

import os
import sqlite3
from contextlib import contextmanager


DB_PATH = os.path.join(os.path.dirname(__file__), "classroom_ai.sqlite")


@contextmanager
def open_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=10)
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
    finally:
        conn.close()


def fetch_one(sql: str, args=()):
    """便捷查询单行 → dict"""
    with open_db() as conn:
        cur = conn.execute(sql, args)
        row = cur.fetchone()
        if row is None:
            return None
        cols = [c[0] for c in cur.description]
        return dict(zip(cols, row))


def fetch_all(sql: str, args=()):
    """便捷查询多行 → list[dict]"""
    with open_db() as conn:
        cur = conn.execute(sql, args)
        rows = cur.fetchall()
        if not rows:
            return []
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in rows]


def execute(sql: str, args=()):
    """执行写操作，返回 lastrowid"""
    with open_db() as conn:
        cur = conn.execute(sql, args)
        conn.commit()
        return cur.lastrowid
