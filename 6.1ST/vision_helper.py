"""
vision_helper.py
================
统一封装多家视觉大模型，目前支持：
    · 豆包（火山引擎 Ark）        provider = "doubao"   默认
    · 智谱 GLM-4V                 provider = "glm"

调用关系：
    run.py  ->  classify_frame(..., provider="doubao"/"glm")
              ->  _query_cache    (命中则直接返回；缓存键含 provider)
              ->  _ask_doubao / _ask_glm
              ->  _save_cache

每次大模型调用费时且收费，缓存层用于把同一张帧的判定固化到数据库。
本地开发零配置：SQLite 文件随项目同目录生成，不需要单独的数据库服务。
"""

import base64
import json
import os
import sqlite3
import sys
import threading

import httpx

# ---- 火山引擎 SDK 来自项目内置目录，加入 sys.path 后才能 import ----
_SDK_PATH = os.path.join(os.path.dirname(__file__), "volcengine-python-sdk-master")
if _SDK_PATH not in sys.path:
    sys.path.append(_SDK_PATH)

from volcenginesdkarkruntime import Ark  # noqa: E402


# =============================================================
# 配置
# =============================================================

# 缓存数据库（SQLite），文件随项目走，不需要额外安装服务
DB_PATH = os.path.join(os.path.dirname(__file__), "classroom_ai.sqlite")

# ---- 豆包（火山引擎 Ark）----
ARK_API_KEY  = os.environ.get("ARK_API_KEY", "")
ARK_MODEL_ID = os.environ.get("ARK_MODEL_ID", "doubao-1.5-vision-pro-250328")

# ---- 智谱 GLM-4V ----
GLM_API_KEY  = os.environ.get("GLM_API_KEY", "")
GLM_MODEL_ID = os.environ.get("GLM_MODEL_ID", "glm-4.6v")
GLM_ENDPOINT = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

# 默认 provider；前端没传时用这个
DEFAULT_PROVIDER = "doubao"
SUPPORTED_PROVIDERS = ("doubao", "glm")

# 三种分析模式对应不同的 prompt
#   每个行为都给出"看到什么算这一类"的视觉特征，帮助模型区分
#   示例 JSON 故意用不常见的类别（演示 / 朗读），避免模型默认输出"讲授/听讲"
#   遇到无法判断时显式让模型选"其他"，而不是兜底到最常见类
_ACTION_VISUAL_HINTS_TEACHER = (
    "判定线索（必须依据画面证据，不要默认）：\n"
    "- 教师讲授：教师面向学生，主要在说话讲解，没有明显写板书或演示动作。\n"
    "- 教师板书：教师背对/侧对学生，手持粉笔或白板笔在黑板/白板上书写或正在写下文字符号。\n"
    "- 教师演示：教师手持教具/书本/实验器材/PPT 翻页器，正在展示或操作某个物件，常面向学生。\n"
    "- 教师提问：教师抬手指向某位学生、或做询问手势、或弯腰倾听学生回答。\n"
    "- 教师点名：教师手拿点名册/平板/学生名单，目光下移逐个查看，或正在叫名字。\n"
    "- 其他：画面中没有教师，或教师在巡视、走动、整理东西，无法归入以上五类。\n"
)

_ACTION_VISUAL_HINTS_STUDENT = (
    "判定线索（必须依据画面证据，不要默认）：\n"
    "- 学生听讲：多数学生正坐，目光朝向讲台/教师，无举手、无明显交谈、无低头书写动作。\n"
    "- 学生举手：画面中至少有一位学生高举手臂，掌心张开或半握。\n"
    "- 学生讨论：学生面向相邻同桌或转头交谈，嘴部张开/有交流姿态，常有手势配合。\n"
    "- 学生朗读：学生站立或集体张嘴看着课本/屏幕，像在齐读或个体朗读。\n"
    "- 学生练习：学生低头看本子/书本，手持笔在书写或做题、做笔记。\n"
    "- 其他：画面以教师为主体看不到学生、或学生在交接作业/走动等无法归入以上五类的状态。\n"
)

PROMPT_MIX = (
    "你正在分析一张课堂截图，需要判断画面中**最主要的人物**是教师还是学生，并给出具体行为类型。\n"
    "教师类（video_st=\"T\"）：教师讲授 / 教师板书 / 教师演示 / 教师提问 / 教师点名。\n"
    "学生类（video_st=\"S\"）：学生听讲 / 学生举手 / 学生讨论 / 学生朗读 / 学生练习 / 其他。\n\n"
    + _ACTION_VISUAL_HINTS_TEACHER
    + _ACTION_VISUAL_HINTS_STUDENT
    + "\n规则：\n"
    "1. 先看画面主体是教师还是学生群体，确定 video_st。\n"
    "2. 再按上述线索从对应类别里挑最贴合的一种，不要默认填\"讲授\"或\"听讲\"。\n"
    "3. 画面证据不足时填 video_action=\"其他\"，宁可\"其他\"也不要瞎猜。\n"
    "4. 输出**纯 JSON**，不要解释、不要 markdown 代码块。\n\n"
    '示例格式（只是格式示例，不是默认答案）：{"video_st":"T","video_action":"教师演示"}'
)

PROMPT_TEACHER = (
    "你正在分析一张课堂截图，**只关注教师行为**，从下列五类里挑当前画面里教师最主要在做的一件事：\n"
    "教师讲授 / 教师板书 / 教师演示 / 教师提问 / 教师点名。\n\n"
    + _ACTION_VISUAL_HINTS_TEACHER
    + "\n规则：\n"
    "1. 必须基于画面线索（教师手中的物体、姿态、朝向）判断，不要默认填\"教师讲授\"。\n"
    "2. 画面看不到教师、或教师姿态不属于以上五类，video_action 填\"其他\"。\n"
    "3. 输出**纯 JSON**，不要解释、不要 markdown 代码块。\n\n"
    '示例格式（只是格式示例，不是默认答案）：{"video_st":"T","video_action":"教师板书"}'
)

PROMPT_STUDENT = (
    "你正在分析一张课堂截图，**只关注学生行为**，从下列五类里挑当前画面里学生群体最主要在做的一件事：\n"
    "学生听讲 / 学生举手 / 学生讨论 / 学生朗读 / 学生练习。\n\n"
    + _ACTION_VISUAL_HINTS_STUDENT
    + "\n规则：\n"
    "1. 必须基于画面线索（学生手部、目光朝向、是否有举手/交谈/书写动作）判断，不要默认填\"学生听讲\"。\n"
    "2. 多数学生在做的那一件事才算主要行为；只有一两个学生举手、其余正坐 → 仍算\"听讲\"。\n"
    "3. 画面看不到学生群体、或姿态不属于以上五类，video_action 填\"其他\"。\n"
    "4. 输出**纯 JSON**，不要解释、不要 markdown 代码块。\n\n"
    '示例格式（只是格式示例，不是默认答案）：{"video_st":"S","video_action":"学生练习"}'
)

PROMPT_BY_MODE = {
    "mix":     PROMPT_MIX,
    "teacher": PROMPT_TEACHER,
    "student": PROMPT_STUDENT,
}

# 支持的图片扩展名 → MIME 子类型
_EXT_TO_MIME = {
    ".png":  "png",
    ".jpg":  "jpeg",
    ".jpeg": "jpeg",
    ".webp": "webp",
}

# Ark 客户端单例：避免每次调用都构造一次
_ark_client = Ark(api_key=ARK_API_KEY) if ARK_API_KEY else None

# 写库锁（SQLite 单文件，多线程下加锁更稳）
_db_lock = threading.Lock()


# =============================================================
# 数据库（缓存层）
# =============================================================

# video_detail 表用于按 (video_id, video_time) 缓存模型识别结果。
# 第一次连接时自动建表，使得用户不需要手动运行 init_db.py 也能跑通。
_INIT_SQL = """
CREATE TABLE IF NOT EXISTS video_detail (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id     TEXT    NOT NULL,
    video_name   TEXT    NOT NULL DEFAULT '',
    video_time   TEXT    NOT NULL,
    video_st     TEXT    NOT NULL,
    video_action TEXT,
    confidence   REAL    DEFAULT 0.0
);
"""

# 旧库可能没有 confidence 列，做一次 ALTER 迁移（已存在则忽略）。
_MIGRATE_SQL = "ALTER TABLE video_detail ADD COLUMN confidence REAL DEFAULT 0.0;"

_INIT_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_video_detail_video_time "
    "ON video_detail(video_id, video_time);"
)


def _open_conn() -> sqlite3.Connection:
    """打开数据库并确保表存在；多线程安全"""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=10)
    with _db_lock:
        conn.execute(_INIT_SQL)
        conn.execute(_INIT_INDEX)
        # 旧表迁移：忽略「列已存在」错误
        try:
            conn.execute(_MIGRATE_SQL)
        except sqlite3.OperationalError:
            pass
        conn.commit()
    return conn


def _query_cache(video_id: str, video_time: str):
    """查询是否已经识别过这一帧"""
    conn = _open_conn()
    try:
        cur = conn.execute(
            "SELECT video_st, video_action, confidence FROM video_detail "
            "WHERE video_id = ? AND video_time = ? LIMIT 1",
            (video_id, video_time),
        )
        row = cur.fetchone()
    finally:
        conn.close()

    if not row:
        return None
    return {
        "video_st":     row[0],
        "video_action": row[1],
        "confidence":   row[2] or 0.0,
    }


def _save_cache(video_id: str, video_time: str, st_label: str,
                action_name: str, confidence: float = 0.0):
    """将本次识别结果写回缓存表"""
    conn = _open_conn()
    try:
        with _db_lock:
            conn.execute(
                "INSERT INTO video_detail "
                "(video_id, video_name, video_time, video_st, video_action, confidence) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (video_id, "", video_time, st_label, action_name, float(confidence)),
            )
            conn.commit()
    finally:
        conn.close()


# =============================================================
# 大模型调用
# =============================================================

def _encode_image_b64(image_path: str) -> str:
    with open(image_path, "rb") as fp:
        return base64.b64encode(fp.read()).decode("utf-8")


def _detect_image_format(image_path: str) -> str:
    ext = os.path.splitext(image_path)[-1].lower()
    if ext not in _EXT_TO_MIME:
        raise ValueError(f"暂不支持的图片格式：{ext}")
    return _EXT_TO_MIME[ext]


def _parse_model_text(raw_text: str) -> dict:
    """两家模型都要求严格 JSON 输出，但偶尔会用 ```json 包裹，统一剥离再 json.loads"""
    text = (raw_text or "").strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return json.loads(text.strip())


def _logprobs_to_confidence(logprobs_content) -> float:
    """从 OpenAI 兼容的 logprobs.content 几何平均出一个 [0,1] 的置信度"""
    if not logprobs_content:
        return 0.85
    from math import exp
    kept = []
    for it in logprobs_content:
        if isinstance(it, dict):
            tok = (it.get("token") or "").strip()
            lp  = it.get("logprob", -0.5)
        else:
            tok = (getattr(it, "token", "") or "").strip()
            lp  = getattr(it, "logprob", -0.5)
        if tok in ("", "{", "}", ":", ",", '"', "[", "]"):
            continue
        kept.append(lp)
    if not kept:
        return 0.85
    avg = sum(kept) / len(kept)
    return max(0.0, min(1.0, exp(avg)))


def _ask_doubao(image_path: str, mode: str = "mix") -> tuple:
    """
    直接对一张图调用豆包视觉模型。
    返回 (parsed_dict, confidence)，confidence ∈ [0,1]。

    confidence 的计算：
      - 优先用接口返回的 logprobs（OpenAI 兼容字段）做几何平均；
      - 拿不到 logprobs 时给保守基线 0.85（响应是合法 JSON 已能说明模型给出明确判断）。
    """
    img_format = _detect_image_format(image_path)
    img_b64    = _encode_image_b64(image_path)
    prompt     = PROMPT_BY_MODE.get(mode, PROMPT_MIX)

    # 尝试开 logprobs；老网关不支持时也不会抛异常，只是返回里没有这字段
    create_kwargs = dict(
        model=ARK_MODEL_ID,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/{img_format};base64,{img_b64}"}},
                {"type": "text", "text": prompt},
            ],
        }],
    )
    if not _ark_client:
        raise RuntimeError("ARK_API_KEY 未配置，请在 .env 文件中设置")
    try:
        rsp = _ark_client.chat.completions.create(**create_kwargs, logprobs=True)
    except TypeError:
        rsp = _ark_client.chat.completions.create(**create_kwargs)

    choice = rsp.choices[0]
    raw    = choice.message.content
    text   = raw if isinstance(raw, str) else raw[0].get("text", "")

    parsed = _parse_model_text(text)

    # 从 logprobs 提取置信度（几何平均）
    lp_obj   = getattr(choice, "logprobs", None)
    lp_items = getattr(lp_obj, "content", None) if lp_obj else None
    confidence = _logprobs_to_confidence(lp_items)
    return parsed, confidence


def _ask_glm(image_path: str, mode: str = "mix") -> tuple:
    """
    调用智谱 GLM-4V 视觉模型。走原生 HTTP（不依赖 zhipuai SDK）。
    返回 (parsed_dict, confidence)，confidence ∈ [0,1]。
    """
    img_format = _detect_image_format(image_path)
    img_b64    = _encode_image_b64(image_path)
    prompt     = PROMPT_BY_MODE.get(mode, PROMPT_MIX)

    body = {
        "model": GLM_MODEL_ID,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/{img_format};base64,{img_b64}"}},
                {"type": "text", "text": prompt},
            ],
        }],
        "logprobs": True,
    }
    headers = {
        "Authorization": f"Bearer {GLM_API_KEY}",
        "Content-Type":  "application/json",
    }

    rsp = httpx.post(GLM_ENDPOINT, json=body, headers=headers, timeout=60)
    if rsp.status_code >= 400:
        # 把服务端报错塞进异常，便于上层日志
        raise RuntimeError(f"GLM HTTP {rsp.status_code}: {rsp.text}")

    data = rsp.json()
    choice = (data.get("choices") or [{}])[0]
    text   = (choice.get("message") or {}).get("content") or ""
    parsed = _parse_model_text(text)

    # GLM 的 logprobs 结构兼容 OpenAI 格式
    lp_items = ((choice.get("logprobs") or {}).get("content")) or []
    confidence = _logprobs_to_confidence(lp_items)
    return parsed, confidence


# =============================================================
# 对外暴露的入口
# =============================================================

def classify_frame(video_id: str, video_time: str, image_path: str,
                   mode: str = "mix", provider: str = DEFAULT_PROVIDER) -> dict:
    """
    对单帧画面进行 S/T 行为分类。

    参数 mode 取值：
        "mix"     — 综合视角（默认）
        "teacher" — 教师为主视角
        "student" — 学生为主视角

    参数 provider 取值：
        "doubao" — 火山豆包视觉（默认）
        "glm"    — 智谱 GLM-4V

    缓存键含 mode 和 provider，三视角 × 两模型互不污染。
    返回示例:
        {"video_st": "T", "video_action": "教师板书", "confidence": 0.91}
    """
    if provider not in SUPPORTED_PROVIDERS:
        provider = DEFAULT_PROVIDER

    cache_time = f"{video_time}|{mode}|{provider}"  # 复合 key
    cached = _query_cache(video_id, cache_time)
    if cached:
        print(f"[vision] 命中缓存 {video_id} @ {video_time} "
              f"({mode}/{provider}) conf={cached.get('confidence', 0):.2f}")
        return cached

    if provider == "glm":
        parsed, conf = _ask_glm(image_path, mode=mode)
    else:
        parsed, conf = _ask_doubao(image_path, mode=mode)

    st_label    = parsed.get("video_st", "")
    action_name = parsed.get("video_action", "")

    _save_cache(video_id, cache_time, st_label, action_name, confidence=conf)
    print(f"[vision] 大模型新写入 {video_id} @ {video_time} "
          f"({mode}/{provider}) -> {parsed} conf={conf:.2f}")
    return {**parsed, "confidence": conf}


# 兼容旧接口名
ask_model = classify_frame


if __name__ == "__main__":
    # 简单本地自测：两个 provider 各跑一遍
    for prov in ("doubao", "glm"):
        try:
            r = classify_frame(
                video_id="9999",
                video_time="00:06",
                image_path="static/demo/小学语文/6/00-06.png",
                mode="mix",
                provider=prov,
            )
            print(f"[{prov}] 自测结果：", r)
        except Exception as exc:
            print(f"[{prov}] 自测失败：", exc)
