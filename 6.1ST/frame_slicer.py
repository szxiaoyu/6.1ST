"""
frame_slicer.py
===============
按固定间隔从课例视频中抽帧并保存为 PNG。

核心函数：
    extract_clip_frames(video_path, output_dir, stride_sec)

批处理工具：
    batch_dump_teacher_views()
        遍历 static/demo/<场景>/<场景>-T视角.mp4，按 6/12/18/24/30 秒
        分别生成对应粒度的截图，落盘到 static/demo/<场景>/<秒数>/。
"""

import os

from PIL import Image
from moviepy import VideoFileClip


DEMO_ROOT     = "./static/demo"
DEFAULT_STRIDES = [6, 12, 18, 24, 30]


def _ensure_dir(path: str) -> None:
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


def _frame_filename(start_sec: int) -> str:
    """按分钟-秒格式生成文件名，如 03-06.png"""
    mm = f"{start_sec // 60:02d}"
    ss = f"{start_sec %  60:02d}"
    return f"{mm}-{ss}.png"


def extract_clip_frames(video_path: str, output_dir: str, stride_sec: int) -> int:
    """
    按 stride_sec 间隔从视频中截取一帧并保存为 PNG。

    参数：
        video_path  视频路径
        output_dir  输出目录（不存在自动创建）
        stride_sec  抽帧间隔（秒）

    返回：本次实际写入的截图数。
    """
    _ensure_dir(output_dir)

    clip = VideoFileClip(video_path)
    try:
        total_sec = int(clip.duration)
        written   = 0

        for offset in range(0, total_sec, stride_sec):
            target = os.path.join(output_dir, _frame_filename(offset))
            if os.path.exists(target):
                continue

            frame_arr = clip.get_frame(offset)
            Image.fromarray(frame_arr).save(target)
            written += 1
            print(f"[slicer] 写入 {target}")
    finally:
        clip.close()

    return written


def batch_dump_teacher_views() -> None:
    """
    遍历 demo 目录，对每个场景的 T 视角视频按多种粒度批量截图。
    用于后端冷启动数据准备，不参与服务运行时调用。
    """
    if not os.path.isdir(DEMO_ROOT):
        print(f"[slicer] 演示目录不存在：{DEMO_ROOT}")
        return

    for scene in os.listdir(DEMO_ROOT):
        scene_dir = os.path.join(DEMO_ROOT, scene)
        if not os.path.isdir(scene_dir):
            continue

        teacher_video = os.path.join(scene_dir, f"{scene}-T视角.mp4")
        if not os.path.exists(teacher_video):
            print(f"[slicer] 跳过：{teacher_video} 不存在")
            continue

        for stride in DEFAULT_STRIDES:
            out_dir = os.path.join(scene_dir, str(stride))
            extract_clip_frames(teacher_video, out_dir, stride)


# 旧名保留为别名，避免外部脚本断链
save_video_slices = extract_clip_frames


if __name__ == "__main__":
    batch_dump_teacher_views()
