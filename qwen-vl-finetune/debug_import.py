
import sys
import os
# 添加项目路径
sys.path.append("/mnt/data/home/zhengshurong/project/Qwen2.5-VL/qwen-vl-finetune")

try:
    import qwenvl.data.data_qwen
    print(f"data_qwen file: {qwenvl.data.data_qwen.__file__}")

    from qwenvl.data.data_qwen import Qwen2_5_VL_Dataset
    import inspect
    print("Source of video_decord:")
    print(inspect.getsource(Qwen2_5_VL_Dataset.video_decord))
except Exception as e:
    print(f"Error: {e}")

print("-" * 20)

try:
    import qwenvl.data.data_qwen_packed
    print(f"data_qwen_packed file: {qwenvl.data.data_qwen_packed.__file__}")
    
    from qwenvl.data.data_qwen_packed import Qwen2_5_VL_Packed_Dataset
    print("Source of video_decord (Packed):")
    print(inspect.getsource(Qwen2_5_VL_Packed_Dataset.video_decord))
except Exception as e:
    print(f"Error (Packed): {e}")
