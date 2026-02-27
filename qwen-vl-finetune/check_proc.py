
from transformers import AutoProcessor
p = AutoProcessor.from_pretrained("/mnt/data/home/zhengshurong/model/Qwen2.5-VL-7B-Instruct")
print(f"Image Processor type: {type(p.image_processor)}")
print(f"Image Processor size: {p.image_processor.size}")

video_proc = getattr(p, 'video_processor', p.image_processor)
print(f"Video Processor type: {type(video_proc)}")
if hasattr(video_proc, 'size'):
    print(f"Video Processor size type: {type(video_proc.size)}")
    print(f"Video Processor size: {video_proc.size}")
else:
    print("Video processor has no size attribute")
