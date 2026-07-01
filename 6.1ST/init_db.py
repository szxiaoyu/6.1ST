"""
init_db.py
==========
初始化 SQLite 数据库结构。

包含 6 张表：
    users                ─ 用户（老师 / 学生）
    classes              ─ 班级（一位老师 1:1 一个班）
    class_videos         ─ 班级私有课例视频；class_id 为 NULL 表示公共默认视频
    sessions             ─ 一次完整的标注会话
    session_annotations  ─ 会话内每片切片的最终标注 + AI 痕迹
    video_detail         ─ 大模型识别结果缓存（跨用户共享，已存在）

启动时自动创建一个默认管理员账号 admin / admin（role=teacher，初始无班级）。

用法：
    python init_db.py
"""

import os
import sqlite3
from datetime import datetime


DB_PATH = os.path.join(os.path.dirname(__file__), "classroom_ai.sqlite")

SCHEMA = [
    # ---------------- 1) 大模型识别缓存（已有，保留） ----------------
    """
    CREATE TABLE IF NOT EXISTS video_detail (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        video_id     TEXT    NOT NULL,
        video_name   TEXT    NOT NULL DEFAULT '',
        video_time   TEXT    NOT NULL,
        video_st     TEXT    NOT NULL,
        video_action TEXT,
        confidence   REAL    DEFAULT 0.0
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_video_detail_video_time "
    "ON video_detail(video_id, video_time);",

    # ---------------- 2) 用户 ----------------
    """
    CREATE TABLE IF NOT EXISTS users (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        username    TEXT    NOT NULL UNIQUE,
        password    TEXT    NOT NULL,                       -- TODO 后期换 bcrypt
        real_name   TEXT    NOT NULL DEFAULT '',
        role        TEXT    NOT NULL CHECK(role IN ('teacher','student')),
        class_id    INTEGER,                                -- 老师建班后回填；学生注册时即填
        created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (class_id) REFERENCES classes(id)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_users_role  ON users(role);",
    "CREATE INDEX IF NOT EXISTS idx_users_class ON users(class_id);",

    # ---------------- 3) 班级 ----------------
    """
    CREATE TABLE IF NOT EXISTS classes (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        name            TEXT    NOT NULL UNIQUE,
        grade           TEXT    NOT NULL DEFAULT '',
        owner_user_id   INTEGER NOT NULL UNIQUE,
        created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (owner_user_id) REFERENCES users(id)
    );
    """,

    # ---------------- 4) 班级视频 ----------------
    """
    CREATE TABLE IF NOT EXISTS class_videos (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        class_id        INTEGER,                            -- NULL = 公共默认视频
        scene_name      TEXT    NOT NULL,
        t_video_path    TEXT    NOT NULL,
        s_video_path    TEXT    NOT NULL,
        uploaded_by     INTEGER,
        created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (class_id)    REFERENCES classes(id),
        FOREIGN KEY (uploaded_by) REFERENCES users(id)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_class_videos_class ON class_videos(class_id);",

    # ---------------- 5) 标注会话 ----------------
    """
    CREATE TABLE IF NOT EXISTS sessions (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id      INTEGER NOT NULL,
        class_id     INTEGER NOT NULL,
        scene        TEXT    NOT NULL,
        mode         TEXT    NOT NULL CHECK(mode IN ('mix','teacher','student')),
        clip_stride  INTEGER NOT NULL,
        status       TEXT    NOT NULL DEFAULT 'completed',  -- draft / completed
        created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id)  REFERENCES users(id),
        FOREIGN KEY (class_id) REFERENCES classes(id)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_sessions_class ON sessions(class_id);",
    "CREATE INDEX IF NOT EXISTS idx_sessions_user  ON sessions(user_id);",

    # ---------------- 6) 会话明细 ----------------
    """
    CREATE TABLE IF NOT EXISTS session_annotations (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id    INTEGER NOT NULL,
        clip_index    INTEGER NOT NULL,
        clip_time     TEXT    NOT NULL,

        -- 用户最终标注
        st_type       TEXT    NOT NULL,                    -- 'T' / 'S'
        action_type   TEXT    NOT NULL,

        -- YOLO 痕迹
        yolo_action   TEXT    DEFAULT '',
        yolo_top      TEXT    DEFAULT '',
        yolo_conf     REAL    DEFAULT 0.0,

        -- 豆包痕迹
        ai_st         TEXT    DEFAULT '',
        ai_action     TEXT    DEFAULT '',
        ai_conf       REAL    DEFAULT 0.0,

        -- 综合 + 是否人工修正
        overall_conf  REAL    DEFAULT 0.0,
        user_edited   INTEGER NOT NULL DEFAULT 0,          -- 0/1

        FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_anno_session ON session_annotations(session_id);",
]


# ---------------- 默认数据 ----------------
def _ensure_admin(conn):
    """如果还没有任何用户，建一个 admin / admin（role=teacher，初始无班级）"""
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM users;")
    if cur.fetchone()[0] > 0:
        return
    cur.execute(
        "INSERT INTO users (username, password, real_name, role, class_id) "
        "VALUES (?, ?, ?, ?, NULL);",
        ("admin", "admin", "管理员", "teacher"),
    )
    conn.commit()
    print("[init_db] 已创建默认管理员：admin / admin（首次登录请去建一个班级）")


def main():
    conn = sqlite3.connect(DB_PATH)
    try:
        # 启用外键约束（SQLite 默认关）
        conn.execute("PRAGMA foreign_keys = ON;")
        cur = conn.cursor()
        for stmt in SCHEMA:
            cur.execute(stmt)
        conn.commit()
        print(f"[init_db] SQLite 数据库已初始化：{DB_PATH}")

        cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
        tables = [r[0] for r in cur.fetchall() if not r[0].startswith("sqlite_")]
        print(f"[init_db] 现有数据表：{', '.join(tables)}")

        _ensure_admin(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
