from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLConfig
try:
    config = Qwen2_5_VLConfig.from_pretrained("/mnt/data/home/zhengshurong/model/Qwen2.5-VL-7B-Instruct")
except:
    config = Qwen2_5_VLConfig()

model = Qwen2_5_VLForConditionalGeneration(config)
print(f"Has visual? {hasattr(model, 'visual')}")
print(f"Has model.visual? {hasattr(model.model, 'visual')}")
