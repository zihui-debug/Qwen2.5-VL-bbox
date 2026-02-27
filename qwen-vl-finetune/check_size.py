
from transformers import Qwen2VLImageProcessor
p = Qwen2VLImageProcessor.from_pretrained("/mnt/data/home/zhengshurong/model/Qwen2.5-VL-7B-Instruct")
print(f"Type: {type(p.size)}")
print(f"Value: {p.size}")
