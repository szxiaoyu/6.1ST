"""
detector.py
===========
封装基于 YOLOv8 的课堂行为单帧检测能力。

设计要点：
  · 模型懒加载：第一次调用时才加载权重，避免 Web 服务空跑也吃显存。
  · 单图接口：summarize_image(...) 直接吃图像路径，吐回行为汇总字符串。
  · 模型路径放在常量中，便于换权重。
"""

import os
from typing import Optional

import cv2
from ultralytics import YOLO


_BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
WEIGHT_PATH  = os.path.join(_BASE_DIR, "weights", "yolov8s", "weights", "best.pt")
CONF_THRESH  = 0.5


class FrameDetector:
    """
    一个轻量级的 YOLO 单图推理封装。
    不维护任何视频 / 线程状态，所有调用是无副作用的。
    """

    def __init__(self, weight_path: str = WEIGHT_PATH, conf: float = CONF_THRESH):
        self._weight_path = weight_path
        self._conf        = conf
        self._model: Optional[YOLO] = None

    # ----------- 模型 -----------
    def is_ready(self) -> bool:
        return self._model is not None

    def warmup(self) -> bool:
        """显式预加载模型；返回是否加载成功"""
        if self._model is not None:
            return True
        if not os.path.exists(self._weight_path):
            print(f"[detector] 权重文件不存在：{self._weight_path}")
            return False
        try:
            self._model = YOLO(self._weight_path)
            print(f"[detector] 已加载权重：{self._weight_path}")
            return True
        except Exception as exc:
            print(f"[detector] 加载失败：{exc}")
            return False

    # ----------- 推理 -----------
    def summarize_image(self, image_abs_path: str) -> dict:
        """
        对一张图片做检测，输出结构：
            {
                "summary":  "教师讲话、学生听讲(3人)",
                "top":      "学生听讲",   # 出现最多的那类
                "top_conf": 0.78,         # 该类的平均置信度
                "all":      {label: {"count": int, "avg_conf": float}, ...}
                "status":   "ok" / "未就绪" / "无图" / "未检测" / "异常",
            }
        """
        empty = {"summary": "", "top": "", "top_conf": 0.0, "all": {}, "status": ""}

        if not self.is_ready() and not self.warmup():
            return {**empty, "summary": "模型未就绪", "status": "未就绪"}

        if not os.path.exists(image_abs_path):
            return {**empty, "summary": "图片不存在", "status": "无图"}

        frame = cv2.imread(image_abs_path)
        if frame is None:
            return {**empty, "summary": "图片读取失败", "status": "无图"}

        try:
            results = self._model(frame, conf=self._conf)
        except Exception as exc:
            print(f"[detector] 推理异常：{exc}")
            return {**empty, "summary": "推理异常", "status": "异常"}

        # 类别 -> {count, sum_conf}
        bucket: dict = {}
        for r in results:
            for box in r.boxes:
                cls_idx = int(box.cls[0])
                label   = self._model.names[cls_idx]
                conf    = float(box.conf[0])
                slot    = bucket.setdefault(label, {"count": 0, "sum_conf": 0.0})
                slot["count"]    += 1
                slot["sum_conf"] += conf

        if not bucket:
            return {**empty, "summary": "未检测到特定行为", "status": "未检测"}

        # 每类平均置信度
        all_stats = {
            label: {
                "count":    s["count"],
                "avg_conf": round(s["sum_conf"] / s["count"], 3),
            }
            for label, s in bucket.items()
        }

        # 出现最多的那类作为代表（同票时取置信度高的）
        top_label, top_stat = max(
            all_stats.items(),
            key=lambda kv: (kv[1]["count"], kv[1]["avg_conf"]),
        )

        chunks = [
            f"{label}({stat['count']}人)" if stat["count"] > 1 else label
            for label, stat in all_stats.items()
        ]

        return {
            "summary":  "、".join(chunks),
            "top":      top_label,
            "top_conf": top_stat["avg_conf"],
            "all":      all_stats,
            "status":   "ok",
        }
