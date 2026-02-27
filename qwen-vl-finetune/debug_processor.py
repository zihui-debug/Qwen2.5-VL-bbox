
import os
import torch
import copy
from transformers import Qwen2VLImageProcessor

# Mock data args
class DataArgs:
    def __init__(self):
        self.video_max_frame_pixels = 1000
        self.video_min_frame_pixels = 200
        self.image_processor = Qwen2VLImageProcessor()

data_args = DataArgs()

def process_video_frames(video, frame_idx, video_length):
    fps = len(frame_idx) / video_length
    print(f"Original processor size type: {type(data_args.image_processor.size)}")
    print(f"Original processor size: {data_args.image_processor.size}")
    
    processor = copy.deepcopy(
        getattr(data_args, 'video_processor', data_args.image_processor)
    )
    processor.max_pixels = data_args.video_max_frame_pixels
    processor.min_pixels = data_args.video_min_frame_pixels
    
    print(f"Processor size type: {type(processor.size)}")
    print(f"Processor size: {processor.size}")

    try:
        processor.size["longest_edge"] = processor.max_pixels
        processor.size["shortest_edge"] = processor.min_pixels
        print("Set size successfully")
    except Exception as e:
        print(f"Error setting size: {e}")

# Test
video = torch.randn(10, 3, 224, 224)
frame_idx = range(10)
video_length = 5.0

try:
    process_video_frames(video, frame_idx, video_length)
except Exception as e:
    print(f"Top level error: {e}")
