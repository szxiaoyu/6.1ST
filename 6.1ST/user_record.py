import os
from moviepy import VideoFileClip
from PIL import Image

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def save_video_slices(video_path, output_dir, slice_size):
    ensure_dir(output_dir)
    clip = VideoFileClip(video_path)
    duration = int(clip.duration)
    for start in range(0, duration, slice_size):
        m = str(start // 60).zfill(2)
        s = str(start % 60).zfill(2)
        filename = f"{m}-{s}.png"
        out_path = os.path.join(output_dir, filename)
        if os.path.exists(out_path):
            print(f"{out_path} 已存在，跳过")
            continue
        frame = clip.get_frame(start)
        img = Image.fromarray(frame)
        img.save(out_path)
        print(f"保存截图: {out_path}")
    clip.close()

def batch_generate_teacher_slices():
    demo_root = './static/demo'
    slice_sizes = [6, 12, 18, 24, 30]
    for scene in os.listdir(demo_root):
        scene_path = os.path.join(demo_root, scene)
        if not os.path.isdir(scene_path):
            continue
        t_video = os.path.join(scene_path, f"{scene}-T视角.mp4")
        if not os.path.exists(t_video):
            print(f"{t_video} 不存在，跳过")
            continue
        for slice_size in slice_sizes:
            t_output_dir = os.path.join(scene_path, str(slice_size))
            save_video_slices(t_video, t_output_dir, slice_size)

if __name__ == '__main__':
    batch_generate_teacher_slices()
