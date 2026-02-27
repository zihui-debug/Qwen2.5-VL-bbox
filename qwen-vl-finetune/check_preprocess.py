
import torch
import numpy as np
from transformers import AutoProcessor

p = AutoProcessor.from_pretrained("/mnt/data/home/zhengshurong/model/Qwen2.5-VL-7B-Instruct")
video_proc = getattr(p, 'video_processor', p.image_processor)

# Mock video: (T, H, W, C)
video = np.random.randint(0, 255, (16, 224, 224, 3), dtype=np.uint8)
fps = 2.0

try:
    out = video_proc.preprocess(
        videos=video,
        video_metadata=[{"fps": fps, "total_num_frames": 16}],
        return_tensors="pt",
    )
    print("Preprocess success")
except Exception as e:
    print(f"Preprocess failed: {e}")
