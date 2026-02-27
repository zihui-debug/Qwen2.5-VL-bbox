
import copy
from transformers import AutoProcessor

p = AutoProcessor.from_pretrained("/mnt/data/home/zhengshurong/model/Qwen2.5-VL-7B-Instruct")
image_proc = p.image_processor
print(f"Original type: {type(image_proc)}")

try:
    p_copy = copy.deepcopy(image_proc)
    print("Deepcopy success")
except Exception as e:
    print(f"Deepcopy failed: {e}")
    import traceback
    traceback.print_exc()
