"""
run.py
======
课堂师生行为分析平台 —— Flask 服务入口。

整体职责：
  1. 提供前端页面：登录/注册/创建班级/课例导入/标注/分析/历史会话
  2. 提供 API：用户认证、班级管理、视频管理、标注会话、单帧识别、CSV 导入
  3. 将 YOLO 与豆包视觉模型粘合在一起，给前端返回综合标注建议

模块依赖：
    detector.py        —— YOLO 单图推理
    vision_helper.py   —— 豆包大模型 + SQLite 缓存
    frame_slicer.py    —— 视频切片（数据准备阶段使用）
    auth.py            —— 注册 / 登录 / 当前用户辅助
    db_helper.py       —— SQLite 连接 + 通用 fetch/execute

启动：python run.py
"""

import glob
import logging
import os
import sqlite3
import uuid
from datetime import timedelta
from werkzeug.utils import secure_filename

from flask import (
    Flask, jsonify, render_template, request,
    redirect, send_from_directory, session,
)
from flask_cors import CORS

from auth import (
    register_user, login_user, logout_user, current_user,
    login_required, role_required, page_login_required,
)
from db_helper import open_db, fetch_all, fetch_one, execute
from detector import FrameDetector
from frame_slicer import extract_clip_frames
from vision_helper import classify_frame


# =============================================================
# 路径与日志
# =============================================================

BASE_DIR          = os.path.dirname(os.path.abspath(__file__))
DEMO_DIR          = os.path.join(BASE_DIR, "static", "demo")
CLASS_VIDEO_DIR   = os.path.join(BASE_DIR, "static", "class_videos")
UPLOAD_DIR        = os.path.join(BASE_DIR, "static", "uploads")
RESULT_DIR        = os.path.join(BASE_DIR, "static", "results")

ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi"}
DEFAULT_SLICE_STRIDES = [6, 12, 18, 24, 30]

logging.basicConfig(
    filename="app.log",
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def _ensure_dirs():
    for d in (DEMO_DIR, CLASS_VIDEO_DIR, UPLOAD_DIR, RESULT_DIR):
        os.makedirs(d, exist_ok=True)


# =============================================================
# 工具函数
# =============================================================

def _list_demo_scenes():
    """扫描 static/demo 目录，返回同时具备 T/S 双视角的场景名"""
    if not os.path.isdir(DEMO_DIR):
        return []
    scenes = []
    for entry in os.listdir(DEMO_DIR):
        scene_dir = os.path.join(DEMO_DIR, entry)
        if not os.path.isdir(scene_dir):
            continue
        t = os.path.join(scene_dir, f"{entry}-T视角.mp4")
        s = os.path.join(scene_dir, f"{entry}-S视角.mp4")
        if os.path.exists(t) and os.path.exists(s):
            scenes.append({
                "scene_name": entry,
                "source":     "default",     # 默认公共视频
                "class_id":   None,
                "t_path":     f"/static/demo/{entry}/{entry}-T视角.mp4",
                "s_path":     f"/static/demo/{entry}/{entry}-S视角.mp4",
            })
    return scenes


def _list_class_videos(class_id: int):
    """从 class_videos 表读出某班级的私有视频"""
    if not class_id:
        return []
    rows = fetch_all(
        "SELECT id, scene_name, t_video_path, s_video_path "
        "FROM class_videos WHERE class_id = ? ORDER BY id DESC",
        (class_id,),
    )
    return [{
        "scene_name": r["scene_name"],
        "source":     "class",
        "class_id":   class_id,
        "t_path":     r["t_video_path"],
        "s_path":     r["s_video_path"],
    } for r in rows]


def _count_slice_images(scene: str, stride: str) -> int:
    """先看 demo 目录，再看 class_videos 切片目录"""
    img_dir = os.path.join(DEMO_DIR, scene, str(stride))
    if os.path.isdir(img_dir):
        return len(glob.glob(os.path.join(img_dir, "*.png")))
    # 班级视频走另一条路径
    img_dir = os.path.join(CLASS_VIDEO_DIR, scene, str(stride))
    if os.path.isdir(img_dir):
        return len(glob.glob(os.path.join(img_dir, "*.png")))
    return 0


# 当前 YOLO 模型只识别 7 类学生行为。
_YOLO_TOP_TO_ST = {
    "hand-raising":           "S",
    "reading":                "S",
    "writing":                "S",
    "sleep":                  "S",
    "using phone":            "S",
    "bowing the head":        "S",
    "leaning over the table": "S",
}


def _models_agree(doubao_st: str, yolo_top: str) -> bool:
    if not doubao_st or not yolo_top:
        return False
    yolo_st = _YOLO_TOP_TO_ST.get(yolo_top)
    return bool(yolo_st) and yolo_st == doubao_st


# =============================================================
# Flask 应用
# =============================================================

def create_app() -> Flask:
    _ensure_dirs()

    app = Flask(__name__, static_folder="static", template_folder="templates")
    app.config["MAX_CONTENT_LENGTH"]   = 500 * 1024 * 1024  # 500MB
    app.config["SECRET_KEY"]           = "lzy-classroom-ai-dev-key"  # TODO 上线换成环境变量
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=7)

    CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=True)

    # 让 Jinja 不和 Vue 的 {{ }} 打架
    app.jinja_env.variable_start_string = "[["
    app.jinja_env.variable_end_string   = "]]"

    detector = FrameDetector()

    # =========================================================
    # 页面路由
    # =========================================================
    @app.route("/")
    def page_root():
        # 未登录 → 登录页；已登录但老师没班级 → 建班；其余进 /video
        u = current_user()
        if not u:
            return redirect("/login")
        if u["role"] == "teacher" and not u.get("class_id"):
            return redirect("/create_class")
        if not u.get("class_id"):
            return redirect("/login")
        return redirect("/video")

    @app.route("/login")
    def page_login():
        return render_template("login.html")

    @app.route("/register")
    def page_register():
        return render_template("register.html")

    @app.route("/create_class")
    @page_login_required
    def page_create_class():
        return render_template("create_class.html")

    @app.route("/video")
    @page_login_required
    def page_video():
        return render_template("video.html")

    @app.route("/detection")
    @page_login_required
    def page_detection():
        u = current_user()
        if u and u["role"] == "student":
            return redirect("/sessions")
        return render_template("detection.html")

    @app.route("/analysis")
    @page_login_required
    def page_analysis():
        return render_template("analysis.html")

    @app.route("/sessions")
    @page_login_required
    def page_sessions():
        return render_template("sessions.html")

    # =========================================================
    # 静态资源（保留兼容旧路径）
    # =========================================================
    @app.route("/static/<path:filename>")
    def serve_static(filename):
        return send_from_directory("static", filename)

    # =========================================================
    # API：认证
    # =========================================================
    @app.route("/api/register", methods=["POST"])
    def api_register():
        body      = request.get_json(silent=True) or {}
        username  = (body.get("username") or "").strip()
        password  = body.get("password") or ""
        real_name = (body.get("real_name") or "").strip()
        role      = body.get("role")
        class_id  = body.get("class_id")

        ok, payload = register_user(username, password, real_name, role, class_id)
        if not ok:
            return jsonify({"success": False, "error": payload}), 400
        return jsonify({"success": True, "user": payload})

    @app.route("/api/login", methods=["POST"])
    def api_login():
        body = request.get_json(silent=True) or {}
        ok, payload = login_user(body.get("username", ""), body.get("password", ""))
        if not ok:
            return jsonify({"success": False, "error": payload}), 401
        return jsonify({"success": True, "user": payload})

    @app.route("/api/logout", methods=["POST"])
    def api_logout():
        logout_user()
        return jsonify({"success": True})

    @app.route("/api/me", methods=["GET"])
    def api_me():
        u = current_user()
        if not u:
            return jsonify({"success": False, "error": "未登录"}), 401
        # 把班级名字也带上，前端 chip 直接用
        if u.get("class_id"):
            cls = fetch_one("SELECT id, name, grade FROM classes WHERE id = ?",
                            (u["class_id"],))
            u["class"] = cls
        return jsonify({"success": True, "user": u})

    # =========================================================
    # API：班级
    # =========================================================
    @app.route("/api/classes", methods=["GET"])
    def api_list_classes():
        """学生注册下拉用：列出全部班级 + 班主任名"""
        rows = fetch_all(
            "SELECT c.id, c.name, c.grade, u.real_name AS teacher_name "
            "FROM classes c JOIN users u ON u.id = c.owner_user_id "
            "ORDER BY c.id ASC"
        )
        return jsonify({"success": True, "classes": rows})

    @app.route("/api/classes", methods=["POST"])
    @role_required("teacher")
    def api_create_class():
        u    = current_user()
        body = request.get_json(silent=True) or {}
        name  = (body.get("name") or "").strip()
        grade = (body.get("grade") or "").strip()
        if not name:
            return jsonify({"success": False, "error": "班级名不能为空"}), 400
        if u.get("class_id"):
            return jsonify({"success": False, "error": "您已有班级，一位老师只能负责一个班级"}), 400

        try:
            cid = execute(
                "INSERT INTO classes (name, grade, owner_user_id) VALUES (?, ?, ?)",
                (name, grade, u["id"]),
            )
        except sqlite3.IntegrityError:
            return jsonify({"success": False, "error": "班级名已被占用"}), 400

        # 回填到老师自己的 class_id
        execute("UPDATE users SET class_id = ? WHERE id = ?", (cid, u["id"]))
        return jsonify({"success": True, "class": {"id": cid, "name": name, "grade": grade}})

    # =========================================================
    # API：班级视频
    # =========================================================
    @app.route("/api/class_videos", methods=["GET"])
    @login_required
    def api_list_videos():
        """默认视频 + 当前用户班级的私有视频"""
        u = current_user()
        videos = _list_demo_scenes()
        if u and u.get("class_id"):
            videos += _list_class_videos(u["class_id"])
        return jsonify({"success": True, "videos": videos})

    @app.route("/api/upload_class_video", methods=["POST"])
    @role_required("teacher")
    def api_upload_class_video():
        u = current_user()
        if not u.get("class_id"):
            return jsonify({"success": False, "error": "您尚未创建班级"}), 400

        scene_name = (request.form.get("scene_name") or "").strip()
        if not scene_name:
            return jsonify({"success": False, "error": "请填写场景名"}), 400

        t_file = request.files.get("t_video")
        s_file = request.files.get("s_video")
        if not t_file or not s_file:
            return jsonify({"success": False, "error": "请同时上传 T 视角和 S 视角视频"}), 400

        for f in (t_file, s_file):
            ext = os.path.splitext(f.filename)[-1].lower()
            if ext not in ALLOWED_VIDEO_EXTS:
                return jsonify({"success": False,
                                "error": f"不支持的格式：{ext}（仅支持 mp4 / mov / avi）"}), 400

        # 落盘到 static/class_videos/<场景名>/
        dest_dir = os.path.join(CLASS_VIDEO_DIR, scene_name)
        os.makedirs(dest_dir, exist_ok=True)
        t_dest = os.path.join(dest_dir, f"{scene_name}-T视角.mp4")
        s_dest = os.path.join(dest_dir, f"{scene_name}-S视角.mp4")
        t_file.save(t_dest)
        s_file.save(s_dest)

        # 切片：5 种粒度同步生成
        try:
            for stride in DEFAULT_SLICE_STRIDES:
                out_dir = os.path.join(dest_dir, str(stride))
                extract_clip_frames(t_dest, out_dir, stride)
        except Exception as exc:
            logging.exception("切片失败")
            return jsonify({"success": False, "error": f"切片失败：{exc}"}), 500

        # 写表
        t_rel = f"/static/class_videos/{scene_name}/{scene_name}-T视角.mp4"
        s_rel = f"/static/class_videos/{scene_name}/{scene_name}-S视角.mp4"
        execute(
            "INSERT INTO class_videos (class_id, scene_name, t_video_path, s_video_path, uploaded_by) "
            "VALUES (?, ?, ?, ?, ?)",
            (u["class_id"], scene_name, t_rel, s_rel, u["id"]),
        )
        return jsonify({"success": True})

    # 兼容前端原 get_scenes：返回班级可见场景名（数组）
    @app.route("/api/get_scenes", methods=["GET"])
    def api_get_scenes():
        u = current_user()
        scenes = _list_demo_scenes()
        if u and u.get("class_id"):
            scenes += _list_class_videos(u["class_id"])
        return jsonify({"success": True,
                        "scenes": [s["scene_name"] for s in scenes]})

    @app.route("/api/get_slice_count", methods=["GET"])
    def api_get_slice_count():
        scene  = request.args.get("scene")
        stride = request.args.get("slice_duration")
        if not scene or not stride:
            return jsonify({"success": False, "msg": "参数缺失", "count": 0})
        return jsonify({"success": True, "count": _count_slice_images(scene, stride)})

    # =========================================================
    # API：单帧识别（YOLO + 豆包，带置信度）
    # =========================================================
    @app.route("/api/ask_model", methods=["POST"])
    def api_ask_model():
        body = request.get_json(silent=True) or {}
        video_id   = body.get("video_id")
        video_time = body.get("video_time")
        image_path = body.get("image_path")
        mode       = body.get("mode", "mix")
        provider   = (body.get("provider") or "doubao").lower()
        if mode not in ("mix", "teacher", "student"):
            mode = "mix"
        if provider not in ("doubao", "glm"):
            provider = "doubao"
        if not all([video_id, video_time, image_path]):
            return jsonify({"success": False, "msg": "参数缺失"})

        # 统一走绝对路径，避免不同模块解析相对路径的差异
        abs_image_path = os.path.join(BASE_DIR, image_path.lstrip("/"))

        ai_result  = {}
        doubao_err = None       # 字段名兼容前端，含义为"大模型错误"
        yolo_err   = None
        yolo_pack  = None

        try:
            ai_result = classify_frame(video_id, video_time, abs_image_path,
                                       mode=mode, provider=provider) or {}
        except Exception as exc:
            doubao_err = str(exc)
            logging.warning(f"大模型调用失败 ({provider}): {exc}")

        try:
            yolo_pack = detector.summarize_image(abs_image_path)
        except Exception as exc:
            yolo_err = str(exc)
            logging.warning(f"YOLO 调用失败：{exc}")

        if yolo_pack:
            ai_result["yolo_action"] = yolo_pack.get("summary") or "未检测到特定行为"
            ai_result["yolo_top"]    = yolo_pack.get("top", "")
            ai_result["yolo_conf"]   = yolo_pack.get("top_conf", 0.0)
            ai_result["yolo_status"] = yolo_pack.get("status", "")
        else:
            ai_result["yolo_action"] = "YOLO 异常"
            ai_result["yolo_conf"]   = 0.0
            ai_result["yolo_status"] = "异常"

        doubao_conf = float(ai_result.get("confidence") or 0.0)
        yolo_conf   = float(ai_result.get("yolo_conf")  or 0.0)
        if doubao_conf and yolo_conf:
            agree = _models_agree(ai_result.get("video_st"), ai_result.get("yolo_top"))
            overall = (0.6 * doubao_conf + 0.4 * yolo_conf) if agree \
                      else (min(doubao_conf, yolo_conf) * 0.6)
        else:
            overall = doubao_conf or yolo_conf or 0.0
        ai_result["overall_conf"] = round(overall, 3)

        any_ok = bool(ai_result.get("video_st") or yolo_pack)
        return jsonify({
            "success":    any_ok,
            "data":       ai_result,
            "doubao_err": doubao_err,
            "yolo_err":   yolo_err,
        })

    # =========================================================
    # API：标注会话
    # =========================================================
    @app.route("/api/sessions", methods=["GET"])
    @login_required
    def api_list_sessions():
        """列出当前班级的所有会话（含创建者真名）"""
        u = current_user()
        if not u.get("class_id"):
            return jsonify({"success": True, "sessions": []})

        rows = fetch_all(
            "SELECT s.id, s.scene, s.mode, s.clip_stride, s.status, s.created_at, "
            "       u.real_name AS author_name, "
            "       (SELECT COUNT(*) FROM session_annotations WHERE session_id = s.id) AS clip_count "
            "FROM sessions s JOIN users u ON u.id = s.user_id "
            "WHERE s.class_id = ? "
            "ORDER BY s.id DESC",
            (u["class_id"],),
        )
        return jsonify({"success": True, "sessions": rows})

    @app.route("/api/sessions/<int:sid>", methods=["GET"])
    @login_required
    def api_session_detail(sid):
        """返回某会话的元数据 + 全部标注，供分析页加载"""
        u = current_user()
        sess = fetch_one("SELECT * FROM sessions WHERE id = ?", (sid,))
        if not sess:
            return jsonify({"success": False, "error": "会话不存在"}), 404
        # 学生只能看本班；老师也只看本班
        if sess["class_id"] != u.get("class_id"):
            return jsonify({"success": False, "error": "无权访问"}), 403

        annos = fetch_all(
            "SELECT * FROM session_annotations WHERE session_id = ? ORDER BY clip_index ASC",
            (sid,),
        )
        return jsonify({"success": True, "session": sess, "annotations": annos})

    @app.route("/api/sessions", methods=["POST"])
    @role_required("teacher")
    def api_create_session():
        """提交一次完整的标注：创建 sessions 行 + 批量插入 annotations"""
        u    = current_user()
        body = request.get_json(silent=True) or {}
        if not u.get("class_id"):
            return jsonify({"success": False, "error": "您尚未绑定班级"}), 400

        scene = body.get("scene") or ""
        mode  = body.get("mode") or "mix"
        if mode not in ("mix", "teacher", "student"):
            mode = "mix"
        clip_stride = int(body.get("clip_stride") or 6)
        annotations = body.get("annotations") or []
        if not annotations:
            return jsonify({"success": False, "error": "标注为空"}), 400

        sid = execute(
            "INSERT INTO sessions (user_id, class_id, scene, mode, clip_stride, status) "
            "VALUES (?, ?, ?, ?, ?, 'completed')",
            (u["id"], u["class_id"], scene, mode, clip_stride),
        )

        # 批量插入
        with open_db() as conn:
            conn.executemany(
                "INSERT INTO session_annotations "
                "(session_id, clip_index, clip_time, st_type, action_type, "
                " yolo_action, yolo_top, yolo_conf, "
                " ai_st, ai_action, ai_conf, "
                " overall_conf, user_edited) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        sid,
                        int(a.get("clip_index") or 0),
                        a.get("clip_time") or "",
                        a.get("st_type") or "",
                        a.get("action_type") or "",
                        a.get("yolo_action") or "",
                        a.get("yolo_top") or "",
                        float(a.get("yolo_conf") or 0.0),
                        a.get("ai_st") or "",
                        a.get("ai_action") or "",
                        float(a.get("ai_conf") or 0.0),
                        float(a.get("overall_conf") or 0.0),
                        1 if a.get("user_edited") else 0,
                    )
                    for a in annotations
                ],
            )
            conn.commit()

        return jsonify({"success": True, "session_id": sid})

    # =========================================================
    # API：CSV 导入（保留旧路径）
    # =========================================================
    @app.route("/api/import_data", methods=["POST"])
    @login_required
    def api_import_data():
        import pandas as pd

        if "file" not in request.files:
            return jsonify({"error": "没有文件上传"}), 400
        upload = request.files["file"]
        if upload.filename == "":
            return jsonify({"error": "没有选择文件"}), 400
        if not upload.filename.lower().endswith(".csv"):
            return jsonify({"error": "请上传 CSV 文件"}), 400

        df = None
        for enc in ("utf-8-sig", "gbk", "latin1"):
            try:
                upload.seek(0)
                df = pd.read_csv(upload, encoding=enc)
                break
            except Exception:
                continue
        if df is None:
            return jsonify({"error": "CSV 编码无法识别，请另存为 UTF-8 编码后重试"}), 400

        df = df.fillna('')  # NaN 不是合法 JSON，统一替换为空字符串

        return jsonify({
            "success": True,
            "analysis": {
                "data":    df.to_dict("records"),
                "columns": [{"prop": c, "label": c, "width": None} for c in df.columns],
            },
        })

    # =========================================================
    # 错误兜底
    # =========================================================
    @app.errorhandler(404)
    def err_404(_):
        return jsonify({"error": "请求的资源不存在"}), 404

    @app.errorhandler(500)
    def err_500(_):
        return jsonify({"error": "服务器内部错误"}), 500

    return app


# =============================================================
# 入口
# =============================================================

if __name__ == "__main__":
    app = create_app()
    host = os.environ.get("FLASK_RUN_HOST", "0.0.0.0")
    port = int(os.environ.get("FLASK_RUN_PORT", 10001))
    print(f"[run] 服务启动：http://{host}:{port}")
    app.run(host=host, port=port, debug=False, use_reloader=False)
