import os
import copy
import json
import random
import logging
import re
import time
import math
import itertools
import ast
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List, Tuple
from io import BytesIO
import base64
from collections.abc import Sequence

import signal
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from decord import VideoReader
from torchcodec.decoders import VideoDecoder


class VideoDecodeTimeout(Exception):
    """Raised when video decoding exceeds the time limit."""
    pass


def _video_decode_timeout_handler(signum, frame):
    raise VideoDecodeTimeout("Video decoding timed out")


# Global blacklist of video files that have failed to decode.
# Shared across all dataset instances in the same worker process.
# This prevents wasting time retrying known-bad files.
_failed_video_blacklist = set()
import transformers
from torch.utils.data import ConcatDataset
import torchvision
from torchvision import io

import sys, os
sys.path.append('/softhome/zhengshurong/data/project/Qwen2.5-VL/qwen-vl-finetune')
# from . import data_list
# from .rope2d import get_rope_index_25, get_rope_index_2
from qwenvl.data import data_list
from qwenvl.data.rope2d import get_rope_index_25, get_rope_index_2, get_rope_index_3

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = 151655
VIDEO_TOKEN_INDEX = 151656
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_VIDEO_TOKEN = "<video>"

local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def read_jsonl(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f]


def preprocess_qwen_2_visual(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    system_prompt: str = None,
    grid_thw_image: List = [],
    grid_thw_video: List = [],
) -> Dict:
    roles = {"human": "user", "gpt": "assistant"}
    system_message = "You are a helpful assistant."
    if system_prompt:
        system_message = system_prompt

    tokenizer = copy.deepcopy(tokenizer)
    chat_template = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    tokenizer.chat_template = chat_template

    visual_replicate_index_image = 0
    visual_replicate_index_video = 0
    input_ids, targets = [], []

    for i, source in enumerate(sources):
        try:
            if roles[source[0]["from"]] != roles["human"]:
                source = source[1:]
        except:
            try:
                if source[0]["role"] != "user":
                    source = source[1:]
            except:
                print(sources)

        input_id, target = [], []

        input_id += tokenizer.apply_chat_template(
            [{"role": "system", "content": system_message}]
        )
        target += [IGNORE_INDEX] * len(input_id)

        for conv in source:
            try:
                role = conv["role"]
                content = conv["content"]
            except:
                role = conv["from"]
                content = conv["value"]

            role = roles.get(role, role)
            if role == "user":
                if "<image>" in content:
                    parts = content.split("<image>")
                    new_parts = []
                    for i in range(len(parts) - 1):
                        new_parts.append(parts[i])
                        replacement = (
                            "<|vision_start|>"
                            + f"<|image_pad|>"
                            * grid_thw_image[visual_replicate_index_image]
                            + "<|vision_end|>"
                        )
                        new_parts.append(replacement)
                        visual_replicate_index_image += 1
                    new_parts.append(parts[-1])
                    content = "".join(new_parts)

                if "<video>" in content:
                    parts = content.split("<video>")
                    new_parts = []
                    for i in range(len(parts) - 1):
                        new_parts.append(parts[i])
                        replacement = (
                            "<|vision_start|>"
                            + f"<|video_pad|>"
                            * grid_thw_video[visual_replicate_index_video]
                            + "<|vision_end|>"
                        )
                        new_parts.append(replacement)
                        visual_replicate_index_video += 1
                    new_parts.append(parts[-1])
                    content = "".join(new_parts)

            conv = [{"role": role, "content": content}]
            encode_id = tokenizer.apply_chat_template(conv)
            input_id += encode_id
            if role in ["user", "system"]:
                target += [IGNORE_INDEX] * len(encode_id)
            else:
                target_mask = encode_id.copy()
                target_mask[:3] = [IGNORE_INDEX] * 3
                target += target_mask

        assert len(input_id) == len(target), f"{len(input_id)} != {len(target)}"
        input_ids.append(input_id)
        targets.append(target)

    input_ids = torch.tensor(input_ids, dtype=torch.long)
    targets = torch.tensor(targets, dtype=torch.long)

    return dict(
        input_ids=input_ids,
        labels=targets,
    )


import logging
logger = logging.getLogger(__name__)

IMAGE_FACTOR = 28
MIN_PIXELS = 4 * 28 * 28
# MAX_PIXELS = 16384 * 28 * 28
MAX_RATIO = 200

VIDEO_MIN_PIXELS = 128 * 28 * 28
VIDEO_MAX_PIXELS = 768 * 28 * 28
FRAME_FACTOR = 2
FPS = 2.0
FPS_MIN_FRAMES = 4
FPS_MAX_FRAMES = 768

# Set the maximum number of video token inputs.
# Here, 128K represents the maximum number of input tokens for the VLLM model.
# Remember to adjust it according to your own configuration.
VIDEO_TOTAL_PIXELS = int(float(os.environ.get('VIDEO_MAX_PIXELS', 128000 * 28 * 28 * 0.9)))
logger.info(f"set VIDEO_TOTAL_PIXELS: {VIDEO_TOTAL_PIXELS}")


MIN_PIXELS = 4 * 28 * 28
MAX_PIXELS = 576 * 28 * 28
IMAGE_FACTOR = 28
MAX_RATIO = 200

def round_by_factor(number: int, factor: int) -> int:
    """Returns the closest integer to 'number' that is divisible by 'factor'."""
    return round(number / factor) * factor

def ceil_by_factor(number: int, factor: int) -> int:
    """Returns the smallest integer greater than or equal to 'number' that is divisible by 'factor'."""
    return math.ceil(number / factor) * factor

def floor_by_factor(number: int, factor: int) -> int:
    """Returns the largest integer less than or equal to 'number' that is divisible by 'factor'."""
    return math.floor(number / factor) * factor

def smart_resize(
    height: int, width: int, factor: int = IMAGE_FACTOR, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS
) -> tuple[int, int]:
    """
    Rescales the image so that the following conditions are met:

    1. Both dimensions (height and width) are divisible by 'factor'.

    2. The total number of pixels is within the range ['min_pixels', 'max_pixels'].

    3. The aspect ratio of the image is maintained as closely as possible.
    """
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(
            f"absolute aspect ratio must be smaller than {MAX_RATIO}, got {max(height, width) / min(height, width)}"
        )
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, floor_by_factor(height / beta, factor))
        w_bar = max(factor, floor_by_factor(width / beta, factor))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar

class LazySupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, tokenizer: transformers.PreTrainedTokenizer, data_args):
        super(LazySupervisedDataset, self).__init__()

        # 设置随机种子，考虑分布式训练情况
        import torch.distributed as dist
        seed = getattr(data_args, 'seed', 42)  # 从 data_args 获取 seed，默认 42
        if dist.is_initialized():
            # 分布式训练时，每个进程使用不同但确定的种子
            seed = seed + dist.get_rank()
        random.seed(seed)

        dataset = data_args.dataset_use.split(",")
        dataset_list = data_list(dataset)
        rank0_print(f"Loading datasets: {dataset_list}")
        self.video_max_total_pixels = getattr(
            data_args, "video_max_total_pixels", 1664 * 28 * 28
        )
        self.video_min_total_pixels = getattr(
            data_args, "video_min_total_pixels", 256 * 28 * 28
        )
        self.model_type = data_args.model_type
        if data_args.model_type == "qwen3vl":
            self.get_rope_index = get_rope_index_3
        elif data_args.model_type == "qwen2.5vl":
            self.get_rope_index = get_rope_index_25
        else:
            self.get_rope_index = get_rope_index_2

        list_data_dict = []

        for data in dataset_list:
            file_format = data["annotation_path"].split(".")[-1]
            if file_format == "jsonl":
                annotations = read_jsonl(data["annotation_path"])
            else:
                annotations = json.load(open(data["annotation_path"], "r"))
            sampling_rate = data.get("sampling_rate", 1.0)
            if sampling_rate < 1.0:
                annotations = random.sample(
                    annotations, int(len(annotations) * sampling_rate)
                )
                print(f"sampling {len(annotations)} examples from dataset {data}")
            else:
                rank0_print(f"dataset name: {data}")
            for ann in annotations:
                ann["data_path"] = data["data_path"]
            list_data_dict += annotations

        rank0_print(f"Total training samples: {len(list_data_dict)}")

        # random.shuffle(list_data_dict)  # Randomly shuffle the data for training

        rank0_print("Formatting inputs...Skip in lazy mode")
        self.tokenizer = tokenizer
        self.list_data_dict = list_data_dict
        self.data_args = data_args
        self.data_args.image_processor.max_pixels = data_args.max_pixels
        self.data_args.image_processor.min_pixels = data_args.min_pixels
        self.data_args.image_processor.size["longest_edge"] = data_args.max_pixels
        self.data_args.image_processor.size["shortest_edge"] = data_args.min_pixels
        # Cache of a known-good sample; used as last-resort fallback when all
        # retries are exhausted or the time budget is exceeded.
        self._fallback_sample = None

    def __len__(self):
        return len(self.list_data_dict)

    @property
    def lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            img_tokens = 128 if "image" in sample else 0
            length_list.append(
                sum(len(conv["value"].split()) for conv in sample["conversations"])
                + img_tokens
            )
        return length_list

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            cur_len = sum(
                len(conv["value"].split()) for conv in sample["conversations"]
            )
            cur_len = (
                cur_len if ("image" in sample) or ("video" in sample) else -cur_len
            )
            length_list.append(cur_len)
        return length_list

    @property
    def pre_calculated_length(self):
        if "num_tokens" in self.list_data_dict[0]:
            length_list = [sample["num_tokens"] for sample in self.list_data_dict]
            return np.array(length_list)
        else:
            print("No pre-calculated length available.")
            return np.array([1] * len(self.list_data_dict))

    def process_image_unified(self, image_file):
        processor = copy.deepcopy(
            getattr(self.data_args, 'video_processor', self.data_args.image_processor)
        )
        image = Image.open(image_file).convert("RGB")
        # zsr modify: resize，不然图像太小会报错??
        ori_width, ori_height = image.size
        if ori_width < 28 or ori_height<28:
            resized_height, resized_width = smart_resize(
                ori_height,
                ori_width,
                factor=28,
            )
            image = image.resize((resized_width, resized_height))

        visual_processed = processor.preprocess(image, return_tensors="pt")
        image_tensor = visual_processed["pixel_values"]
        if isinstance(image_tensor, List):
            image_tensor = image_tensor[0]
        grid_thw = visual_processed["image_grid_thw"][0]
        return image_tensor, grid_thw

    def process_video(self, video_file, timeout_seconds=60):
        # Check blacklist first to avoid wasting time on known-bad files
        if video_file in _failed_video_blacklist:
            raise RuntimeError(f"Video file is blacklisted (previously failed): {video_file}")
        # Set a timeout to prevent hanging on corrupted videos
        old_handler = signal.signal(signal.SIGALRM, _video_decode_timeout_handler)
        try:
            return self._process_video_inner(video_file, timeout_seconds)
        except Exception:
            _failed_video_blacklist.add(video_file)
            raise
        finally:
            signal.alarm(0)  # Cancel any pending alarm
            signal.signal(signal.SIGALRM, old_handler)  # Restore original handler

    def _process_video_inner(self, video_file, timeout_seconds):
        decord_attempts = 0
        max_decord_attempts = 3
        while decord_attempts < max_decord_attempts:
            try:
                signal.alarm(timeout_seconds)
                decord_video = self.video_decord(video_file)
                signal.alarm(0)
                return decord_video
            except VideoDecodeTimeout:
                print(f"Decord attempt {decord_attempts + 1} timed out ({timeout_seconds}s): {video_file}")
                decord_attempts += 1
            except Exception as e:
                print(f"Decord attempt {decord_attempts + 1} failed: {e}")
                decord_attempts += 1

        try:
            signal.alarm(timeout_seconds)
            torchcodec_video = self.video_torchcodec(video_file)
            signal.alarm(0)
            return torchcodec_video
        except VideoDecodeTimeout:
            print(f"torchcodec attempt timed out ({timeout_seconds}s): {video_file}")
            raise RuntimeError(f"All video decode attempts failed (timeout): {video_file}")
        except Exception as e:
            print(f"torchcodec attempt failed: {e}")
            raise RuntimeError(f"All video decode attempts failed: {video_file}")

    def video_decord(self, video_file):
        if not os.path.exists(video_file):
            print(f"File not exist: {video_file}")
        vr = VideoReader(video_file, num_threads=4)
        total_frames = len(vr)
        avg_fps = vr.get_avg_fps()
        video_length = total_frames / avg_fps
        interval = getattr(self.data_args, "base_interval", 4)

        num_frames_to_sample = round(video_length / interval)
        video_min_frames = getattr(self.data_args, "video_min_frames", 4)
        video_max_frames = getattr(self.data_args, "video_max_frames", 8)

        target_frames = min(
            max(num_frames_to_sample, video_min_frames), video_max_frames
        )
        frame_idx = np.linspace(0, total_frames - 1, target_frames, dtype=int)
        frame_idx = np.unique(frame_idx)
        video = vr.get_batch(frame_idx).asnumpy()
        return self.process_video_frames(video, frame_idx, video_length)

    def video_torchcodec(self, video_file):
        device = "cpu"  # or e.g. "cuda"
        decoder = VideoDecoder(video_file, device=device)
        total_frames = decoder.metadata.num_frames
        avg_fps = decoder.metadata.average_fps
        video_length = total_frames / avg_fps
        interval = getattr(self.data_args, "base_interval", 4)

        num_frames_to_sample = round(video_length / interval)
        video_min_frames = getattr(self.data_args, "video_min_frames", 4)
        video_max_frames = getattr(self.data_args, "video_max_frames", 8)

        target_frames = min(
            max(num_frames_to_sample, video_min_frames), video_max_frames
        )
        frame_idx = np.linspace(0, total_frames - 1, target_frames, dtype=int)
        frame_idx = np.unique(frame_idx)
        frame_batch = decoder.get_frames_at(indices=frame_idx.tolist())
        video = frame_batch.data.cpu().numpy()
        return self.process_video_frames(video, frame_idx, video_length)

    def process_video_frames(self, video, frame_idx, video_length):
        fps = len(frame_idx) / video_length
        processor = copy.deepcopy(
            getattr(self.data_args, 'video_processor', self.data_args.image_processor)
        )
        processor.max_pixels = self.data_args.video_max_frame_pixels
        processor.min_pixels = self.data_args.video_min_frame_pixels
        processor.size["longest_edge"] = processor.max_pixels
        processor.size["shortest_edge"] = processor.min_pixels
        video_processed = processor.preprocess(
            videos=video,
            video_metadata=[{"fps": fps, "total_num_frames": len(video)}],
            return_tensors="pt",
        )
        video_tensor = video_processed["pixel_values_videos"]
        grid_thw = video_processed["video_grid_thw"][0]
        second_per_grid_ts = [
            self.data_args.image_processor.temporal_patch_size / fps
        ] * len(grid_thw)
        return video_tensor, grid_thw, second_per_grid_ts

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        num_base_retries = 3
        num_neighbor_retries = 3
        num_random_retries = 3
        max_total_seconds = 300  # Total time budget (must be < NCCL timeout of 600s)
        dataset_len = len(self.list_data_dict)
        start_time = time.time()

        # Stage 1: try the current sample
        for attempt_idx in range(num_base_retries):
            if time.time() - start_time > max_total_seconds:
                print(f"[WARNING] Time budget ({max_total_seconds}s) exceeded for sample {i}, skipping to random fallback.")
                break
            try:
                sample = self._get_item(i)
                self._fallback_sample = sample  # cache a known-good sample
                return sample
            except Exception as e:
                print(f"[Try #{attempt_idx}] Failed to fetch sample {i}. Exception:", e)
                time.sleep(0.1)

        print(f"[WARNING] Sample {i} failed after {num_base_retries} retries, skipping.")

        # Stage 2: try nearby samples (i+1, i+2, ...) to maintain traversal order
        for offset in range(1, num_neighbor_retries + 1):
            if time.time() - start_time > max_total_seconds:
                print(f"[WARNING] Time budget ({max_total_seconds}s) exceeded, skipping to random fallback.")
                break
            neighbor_index = (i + offset) % dataset_len
            try:
                sample = self._get_item(neighbor_index)
                self._fallback_sample = sample
                return sample
            except Exception as e:
                print(f"[Try neighbor i+{offset}] Failed to fetch sample {neighbor_index}. Exception:", e)

        # Stage 3: random fallback to avoid crashing training
        for attempt_idx in range(num_random_retries):
            if time.time() - start_time > max_total_seconds:
                print(f"[WARNING] Time budget ({max_total_seconds}s) exceeded during random fallback.")
                break
            try:
                random_index = random.randint(0, dataset_len - 1)
                sample = self._get_item(random_index)
                self._fallback_sample = sample
                return sample
            except Exception as e:
                print(f"[Try random #{attempt_idx}] Failed to fetch sample {random_index}. Exception:", e)

        # Stage 4: last resort - time-limited random sampling, then cached fallback.
        # Previously this was an unbounded `while True` which could block longer than
        # the NCCL collective timeout (600 s) and cause a distributed SIGABRT crash.
        print(f"[WARNING] All retries exhausted for sample {i}. Trying random samples to keep training alive.")
        stage4_deadline = start_time + max_total_seconds
        while time.time() < stage4_deadline:
            try:
                random_index = random.randint(0, dataset_len - 1)
                sample = self._get_item(random_index)
                self._fallback_sample = sample
                return sample
            except Exception:
                continue

        # Time budget fully exhausted - return the cached fallback sample to keep
        # the dataloader worker alive and avoid an NCCL collective timeout.
        if self._fallback_sample is not None:
            print(f"[WARNING] Time budget exhausted for sample {i}. Returning cached fallback sample.")
            return self._fallback_sample

        raise RuntimeError(
            f"[FATAL] Cannot load any valid sample for index {i} within {max_total_seconds}s. "
            f"Dataset may be severely corrupted."
        )

    def _get_item(self, i) -> Dict[str, torch.Tensor]:
        sources = self.list_data_dict[i]
        if isinstance(i, int):
            sources = [sources]
        assert len(sources) == 1, "Don't know why it is wrapped to a list"  # FIXME

        # define some variables
        grid_thw_merged = None
        video_grid_thw_merged = None
        grid_thw = None
        video_grid_thw = None
        second_per_grid_ts = None

        if "image" in sources[0] or "images" in sources[0]:
            image_folder = self.list_data_dict[i]["data_path"]
            image_file = self.list_data_dict[i].get("image") if "image" in self.list_data_dict[i] else self.list_data_dict[i]["images"]
            if isinstance(image_file, List):
                if len(image_file) > 1:
                    image_file = [
                        os.path.join(image_folder, file) for file in image_file
                    ]
                    results = [self.process_image_unified(file) for file in image_file]
                    image, grid_thw = zip(*results)
                else:
                    image_file = image_file[0]
                    image_file = os.path.join(image_folder, image_file)
                    image, grid_thw = self.process_image_unified(image_file)
                    image = [image]
            else:
                image_file = os.path.join(image_folder, image_file)
                image, grid_thw = self.process_image_unified(image_file)
                image = [image]
            grid_thw_merged = copy.deepcopy(grid_thw)
            if not isinstance(grid_thw, Sequence):
                grid_thw_merged = [grid_thw_merged]
                grid_thw = [grid_thw]
            grid_thw_merged = [
                merged_thw.prod() // self.data_args.image_processor.merge_size**2
                for merged_thw in grid_thw_merged
            ]
        if "video" in sources[0]:
            video_file = self.list_data_dict[i]["video"]
            video_folder = self.list_data_dict[i]["data_path"]
            if isinstance(video_file, List):
                if len(video_file) > 1:
                    video_file = [
                        os.path.join(video_folder, file) for file in video_file
                    ]
                    results = [self.process_video(file) for file in video_file]
                    video, video_grid_thw, second_per_grid_ts = zip(*results)
                else:
                    video_file = video_file[0]
                    video_file = os.path.join(video_folder, video_file)
                    video, video_grid_thw, second_per_grid_ts = self.process_video(
                        video_file
                    )
                    video = [video]
            else:
                video_file = os.path.join(video_folder, video_file)
                video, video_grid_thw, second_per_grid_ts = self.process_video(
                    video_file
                )
                video = [video]
            video_grid_thw_merged = copy.deepcopy(video_grid_thw)
            if not isinstance(video_grid_thw, Sequence):
                video_grid_thw_merged = [video_grid_thw_merged]
                video_grid_thw = [video_grid_thw]
            video_grid_thw_merged = [
                merged_thw.prod() // self.data_args.image_processor.merge_size**2
                for merged_thw in video_grid_thw_merged
            ]
        try:
            chat_sources = copy.deepcopy([e["conversations"] for e in sources])
        except:
            chat_sources = copy.deepcopy([e["messages"] for e in sources])
        system_prompt = sources[0].get('system_prompt', sources[0].get('system', None))
        data_dict = preprocess_qwen_2_visual(
            chat_sources,
            self.tokenizer,
            system_prompt=system_prompt,
            grid_thw_image=grid_thw_merged if grid_thw_merged else None,
            grid_thw_video=video_grid_thw_merged if video_grid_thw_merged else None,
        )
        position_ids, _ = self.get_rope_index(
            self.data_args.image_processor.merge_size,
            data_dict["input_ids"],
            image_grid_thw=torch.stack(grid_thw, dim=0) if grid_thw else None,
            video_grid_thw=(
                torch.stack(video_grid_thw, dim=0) if video_grid_thw else None
            ),
            second_per_grid_ts=second_per_grid_ts if second_per_grid_ts else None,
        )
        if "image" not in sources[0] and "images" not in sources[0] and "video" not in sources[0]:
            grid_thw_merged = None
            sources = copy.deepcopy([e["conversations"] for e in sources])
            data_dict = preprocess_qwen_2_visual(
                sources, self.tokenizer, grid_thw=grid_thw_merged
            )
            position_ids = (
                torch.arange(0, data_dict["input_ids"].size(1))
                .view(1, -1)
                .unsqueeze(0)
                .expand(3, -1, -1)
            )

        data_dict["position_ids"] = position_ids
        data_dict["attention_mask"] = [data_dict["input_ids"][0].size(0)]

        if "image" in self.list_data_dict[i] or "images" in self.list_data_dict[i]:
            data_dict["pixel_values"] = torch.cat(image, dim=0)
            data_dict["image_grid_thw"] = torch.cat(
                [thw.unsqueeze(0) for thw in grid_thw], dim=0
            )
        # debug
        # if data_dict["pixel_values"].shape[0] != 4 * (data_dict["input_ids"][0] == 151655).sum().item():
        #     print(self.list_data_dict[i])
        #     print(self.tokenizer.decode(data_dict["input_ids"][0]))

        # video exist in the data
        elif "video" in self.list_data_dict[i]:
            data_dict["pixel_values_videos"] = torch.cat(video, dim=0)
            data_dict["video_grid_thw"] = torch.cat(
                [thw.unsqueeze(0) for thw in video_grid_thw], dim=0
            )

        return data_dict


class VideoSupervisedDataset(Dataset):
    # TODO 支持像推理时一样能在conversation中指定video采样帧数和分辨率等参数
    """Dataset for 在每条message里分别指定采样参数的 video supervised fine-tuning."""

    def __init__(self, tokenizer: transformers.PreTrainedTokenizer, data_args):
        super(VideoSupervisedDataset, self).__init__()

        # 设置随机种子，考虑分布式训练情况
        import torch.distributed as dist
        seed = getattr(data_args, 'seed', 42)  # 从 data_args 获取 seed，默认 42
        if dist.is_initialized():
            # 分布式训练时，每个进程使用不同但确定的种子
            seed = seed + dist.get_rank()
        random.seed(seed)

        dataset = data_args.dataset_use.split(",")
        dataset_list = data_list(dataset)
        rank0_print(f"Loading datasets: {dataset_list}")
        self.video_max_total_pixels = getattr(
            data_args, "video_max_total_pixels", 1664 * 28 * 28
        )
        self.video_min_total_pixels = getattr(
            data_args, "video_min_total_pixels", 256 * 28 * 28
        )
        self.model_type = data_args.model_type
        if data_args.model_type == "qwen3vl":
            self.get_rope_index = get_rope_index_3
        elif data_args.model_type == "qwen2.5vl":
            self.get_rope_index = get_rope_index_25
        else:
            self.get_rope_index = get_rope_index_2

        list_data_dict = []

        for data in dataset_list:
            file_format = data["annotation_path"].split(".")[-1]
            if file_format == "jsonl":
                annotations = read_jsonl(data["annotation_path"])
            else:
                annotations = json.load(open(data["annotation_path"], "r"))
            sampling_rate = data.get("sampling_rate", 1.0)
            if sampling_rate < 1.0:
                annotations = random.sample(
                    annotations, int(len(annotations) * sampling_rate)
                )
                print(f"sampling {len(annotations)} examples from dataset {data}")
            else:
                rank0_print(f"dataset name: {data}")
            for ann in annotations:
                ann["data_path"] = data["data_path"]
            list_data_dict += annotations

        rank0_print(f"Total training samples: {len(list_data_dict)}")

        # random.shuffle(list_data_dict)  # Randomly shuffle the data for training

        rank0_print("Formatting inputs...Video specific sampling mode")
        self.tokenizer = tokenizer
        self.list_data_dict = list_data_dict
        self.data_args = data_args
        self.data_args.image_processor.max_pixels = data_args.max_pixels
        self.data_args.image_processor.min_pixels = data_args.min_pixels
        self.data_args.image_processor.size["longest_edge"] = data_args.max_pixels
        self.data_args.image_processor.size["shortest_edge"] = data_args.min_pixels
        self._fallback_sample = None

    def __len__(self):
        return len(self.list_data_dict)

    @property
    def lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            img_tokens = 128 if "image" in sample else 0
            length_list.append(
                sum(len(conv["value"].split()) for conv in sample["conversations"])
                + img_tokens
            )
        return length_list

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            cur_len = sum(
                len(conv["value"].split()) for conv in sample["conversations"]
            )
            cur_len = (
                cur_len if ("image" in sample) or ("video" in sample) else -cur_len
            )
            length_list.append(cur_len)
        return length_list

    @property
    def pre_calculated_length(self):
        if "num_tokens" in self.list_data_dict[0]:
            length_list = [sample["num_tokens"] for sample in self.list_data_dict]
            return np.array(length_list)
        else:
            print("No pre-calculated length available.")
            return np.array([1] * len(self.list_data_dict))

    def process_video(self, video_info, timeout_seconds=60):
        video_file = video_info if isinstance(video_info, str) else video_info.get("video", str(video_info))
        # Check blacklist first to avoid wasting time on known-bad files
        if video_file in _failed_video_blacklist:
            raise RuntimeError(f"Video file is blacklisted (previously failed): {video_file}")
        old_handler = signal.signal(signal.SIGALRM, _video_decode_timeout_handler)
        try:
            return self._process_video_inner(video_info, timeout_seconds)
        except Exception:
            _failed_video_blacklist.add(video_file)
            raise
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

    def _process_video_inner(self, video_info, timeout_seconds):
        video_file = video_info if isinstance(video_info, str) else video_info.get("video", str(video_info))
        decord_attempts = 0
        max_decord_attempts = 1
        while decord_attempts < max_decord_attempts:
            try:
                signal.alarm(timeout_seconds)
                decord_video = self.video_decord(video_info)
                signal.alarm(0)
                return decord_video
            except VideoDecodeTimeout:
                print(f"Decord attempt {decord_attempts + 1} timed out ({timeout_seconds}s): {video_file}")
                decord_attempts += 1
            except Exception as e:
                print(f"Decord attempt {decord_attempts + 1} failed: {e}")
                decord_attempts += 1

        try:
            signal.alarm(timeout_seconds)
            torchcodec_video = self.video_torchcodec(video_info)
            signal.alarm(0)
            return torchcodec_video
        except VideoDecodeTimeout:
            print(f"torchcodec attempt timed out ({timeout_seconds}s): {video_file}")
        except Exception as e:
            print(f"torchcodec attempt failed: {e}")

        try:
            signal.alarm(timeout_seconds)
            torchvision_video = self.video_torchvision(video_info)
            signal.alarm(0)
            return torchvision_video
        except VideoDecodeTimeout:
            print(f"torchvision attempt timed out ({timeout_seconds}s): {video_file}")
            raise RuntimeError(f"All video decode attempts failed (timeout): {video_file}")
        except Exception as e:
            print(f"torchvision attempt failed: {e}")
            raise RuntimeError(f"All video decode attempts failed: {video_file}")

    def calculate_video_frame_range(
        self,
        ele: dict,
        total_frames: int,
        video_fps: float,
    ) -> tuple[int, int, int]:
        """
        Calculate the start and end frame indices based on the given time range.

        Args:
            ele (dict): A dictionary containing optional 'video_start' and 'video_end' keys (in seconds).
            total_frames (int): Total number of frames in the video.
            video_fps (float): Frames per second of the video.

        Returns:
            tuple: A tuple containing (start_frame, end_frame, frame_count).

        Raises:
            ValueError: If input parameters are invalid or the time range is inconsistent.
        """
        # Validate essential parameters
        if video_fps <= 0:
            raise ValueError("video_fps must be a positive number")
        if total_frames <= 0:
            raise ValueError("total_frames must be a positive integer")

        # Get start and end time in seconds
        video_start = ele.get("video_start", None)
        video_end = ele.get("video_end", None)
        if video_start is None and video_end is None:
            return 0, total_frames - 1, total_frames

        max_duration = total_frames / video_fps
        # Process start frame
        if video_start is not None:
            video_start_clamped = max(0.0, min(video_start, max_duration))
            start_frame = math.ceil(video_start_clamped * video_fps)
        else:
            start_frame = 0
        # Process end frame
        if video_end is not None:
            video_end_clamped = max(0.0, min(video_end, max_duration))
            end_frame = math.floor(video_end_clamped * video_fps)
            end_frame = min(end_frame, total_frames - 1)
        else:
            end_frame = total_frames - 1

        # Validate frame order
        # if start_frame >= end_frame:
        #     raise ValueError(
        #         f"Invalid time range: Start frame {start_frame} (at {video_start_clamped if video_start is not None else 0}s) "
        #         f"exceeds end frame {end_frame} (at {video_end_clamped if video_end is not None else max_duration}s). "
        #         f"Video duration: {max_duration:.2f}s ({total_frames} frames @ {video_fps}fps)"
        #     )
        if start_frame == end_frame or start_frame == end_frame + 1:
            if end_frame < total_frames - 2:
                end_frame += 2
            elif start_frame > 0:
                start_frame -= 2
        if start_frame > end_frame:
            raise ValueError(
                f"Invalid time range: Start frame {start_frame} (at {video_start_clamped if video_start is not None else 0}s) "
                f"exceeds end frame {end_frame} (at {video_end_clamped if video_end is not None else max_duration}s). "
                f"Video duration: {max_duration:.2f}s ({total_frames} frames @ {video_fps}fps)"
            )

        # logger.info(f"calculate video frame range: {start_frame=}, {end_frame=}, {total_frames=} from {video_start=}, {video_end=}, {video_fps=:.3f}")
        return start_frame, end_frame, end_frame - start_frame + 1
    

    def smart_nframes(
        self,
        ele: dict,
        total_frames: int,
        video_fps: int | float,
    ) -> int:
        """calculate the number of frames for video used for model inputs.

        Args:
            ele (dict): a dict contains the configuration of video.
                support either `fps` or `nframes`:
                    - nframes: the number of frames to extract for model inputs.
                    - fps: the fps to extract frames for model inputs.
                        - min_frames: the minimum number of frames of the video, only used when fps is provided.
                        - max_frames: the maximum number of frames of the video, only used when fps is provided.
            total_frames (int): the original total number of frames of the video.
            video_fps (int | float): the original fps of the video.

        Raises:
            ValueError: nframes should in interval [FRAME_FACTOR, total_frames].

        Returns:
            int: the number of frames for video used for model inputs.
        """
        assert not ("fps" in ele and "nframes" in ele), "Only accept either `fps` or `nframes`"
        if "nframes" in ele:
            nframes = round_by_factor(ele["nframes"], FRAME_FACTOR)
        else:
            fps = ele.get("fps", FPS)
            min_frames = ceil_by_factor(ele.get("min_frames", FPS_MIN_FRAMES), FRAME_FACTOR)
            max_frames = floor_by_factor(ele.get("max_frames", min(FPS_MAX_FRAMES, total_frames)), FRAME_FACTOR)
            nframes = total_frames / video_fps * fps
            if nframes > total_frames:
                logger.warning(f"smart_nframes: nframes[{nframes}] > total_frames[{total_frames}]")
            nframes = min(min(max(nframes, min_frames), max_frames), total_frames)
            nframes = floor_by_factor(nframes, FRAME_FACTOR)
        nframes = min(nframes, total_frames)
        if not (FRAME_FACTOR <= nframes and nframes <= total_frames):
            raise ValueError(f"nframes should in interval [{FRAME_FACTOR}, {total_frames}], but got {nframes}.")
        return nframes

    def video_decord(self, video_info):
        video_file = video_info['video']
        if not os.path.exists(video_file):
            print(f"File not exist: {video_file}")
        vr = VideoReader(video_file, num_threads=4)
        total_frames = len(vr)
        avg_fps = vr.get_avg_fps()

        start_frame, end_frame, total_frames = self.calculate_video_frame_range(
            video_info,
            total_frames,
            avg_fps,
        )
        video_length = total_frames / avg_fps

        nframes = self.smart_nframes(video_info, total_frames=total_frames, video_fps=avg_fps)
        frame_idx = np.linspace(start_frame, end_frame, nframes, dtype=int)
        frame_idx = np.unique(frame_idx)
        video = vr.get_batch(frame_idx).asnumpy()

        return self.process_video_frames(video_info, video, frame_idx, video_length)

    def video_torchcodec(self, video_info):
        device = "cpu"  # or e.g. "cuda"
        video_file = video_info['video']
        decoder = VideoDecoder(video_file, device=device)
        total_frames = decoder.metadata.num_frames
        avg_fps = decoder.metadata.average_fps

        start_frame, end_frame, total_frames = self.calculate_video_frame_range(
            video_info,
            total_frames,
            avg_fps,
        )
        video_length = total_frames / avg_fps

        nframes = self.smart_nframes(video_info, total_frames=total_frames, video_fps=avg_fps)
        frame_idx = np.linspace(start_frame, end_frame, nframes, dtype=int)
        frame_idx = np.unique(frame_idx)

        frame_batch = decoder.get_frames_at(indices=frame_idx.tolist())
        video = frame_batch.data.cpu().permute(0, 2, 3, 1).numpy()
        return self.process_video_frames(video_info, video, frame_idx, video_length)

    def video_torchvision(self, video_info):
        video_file = video_info["video"]
        if not os.path.exists(video_file):
            print(f"File not exist: {video_file}")

        # 读取视频 (T, H, W, C) 默认格式
        video, audio, info = io.read_video(
            video_file,
            start_pts=video_info.get("video_start", 0.0),
            end_pts=video_info.get("video_end", None),
            pts_unit="sec",
            output_format="THWC",   # 和 decord 的输出更一致
        )

        total_frames, avg_fps = video.size(0), info["video_fps"]
        video_length = total_frames / avg_fps

        # 采样帧数
        nframes = self.smart_nframes(video_info, total_frames=total_frames, video_fps=avg_fps)
        frame_idx = np.linspace(0, total_frames-1, nframes, dtype=int)
        frame_idx = np.unique(frame_idx)

        # 按 index 取帧
        video = video[frame_idx]  # (T, H, W, C) tensor
        video = video.numpy()     # 转成 numpy，和 decord 结果保持一致

        return self.process_video_frames(video_info, video, frame_idx, video_length)

    def process_video_frames(self, video_info, video, frame_idx, video_length):
        fps = len(frame_idx) / video_length
        processor = copy.deepcopy(
            getattr(self.data_args, 'video_processor', self.data_args.image_processor)
        )
        processor.max_pixels = video_info.get("max_pixels", self.data_args.video_max_frame_pixels)
        processor.min_pixels = video_info.get("min_pixels", self.data_args.video_min_frame_pixels)
        processor.size["longest_edge"] = processor.max_pixels
        processor.size["shortest_edge"] = processor.min_pixels
        video_processed = processor.preprocess(
            videos=video,
            video_metadata=[{"fps": fps, "total_num_frames": len(video)}],
            return_tensors="pt",
        )
        video_tensor = video_processed["pixel_values_videos"]
        grid_thw = video_processed["video_grid_thw"][0]
        # zsr modified: 应该是len(video_processed["video_grid_thw"])
        # second_per_grid_ts = [
        #     self.data_args.image_processor.temporal_patch_size / fps
        # ] * len(grid_thw)
        second_per_grid_ts = [
            self.data_args.image_processor.temporal_patch_size / fps
        ] * len(video_processed["video_grid_thw"])
        second_per_grid_ts = torch.tensor(second_per_grid_ts)
        return video_tensor, grid_thw, second_per_grid_ts

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        num_base_retries = 3
        num_neighbor_retries = 3
        num_random_retries = 3
        max_total_seconds = 300  # Total time budget (must be < NCCL timeout of 600s)
        dataset_len = len(self.list_data_dict)
        start_time = time.time()

        # Stage 1: try the current sample
        for attempt_idx in range(num_base_retries):
            if time.time() - start_time > max_total_seconds:
                print(f"[WARNING] Time budget ({max_total_seconds}s) exceeded for sample {i}, skipping to random fallback.")
                break
            try:
                sample = self._get_item(i)
                self._fallback_sample = sample  # cache a known-good sample
                return sample
            except Exception as e:
                print(f"[Try #{attempt_idx}] Failed to fetch sample {i}. Exception:", e)
                time.sleep(0.1)

        print(f"[WARNING] Sample {i} failed after {num_base_retries} retries, skipping.")

        # Stage 2: try nearby samples (i+1, i+2, ...) to maintain traversal order
        for offset in range(1, num_neighbor_retries + 1):
            if time.time() - start_time > max_total_seconds:
                print(f"[WARNING] Time budget ({max_total_seconds}s) exceeded, skipping to random fallback.")
                break
            neighbor_index = (i + offset) % dataset_len
            try:
                sample = self._get_item(neighbor_index)
                self._fallback_sample = sample
                return sample
            except Exception as e:
                print(f"[Try neighbor i+{offset}] Failed to fetch sample {neighbor_index}. Exception:", e)

        # Stage 3: random fallback to avoid crashing training
        for attempt_idx in range(num_random_retries):
            if time.time() - start_time > max_total_seconds:
                print(f"[WARNING] Time budget ({max_total_seconds}s) exceeded during random fallback.")
                break
            try:
                random_index = random.randint(0, dataset_len - 1)
                sample = self._get_item(random_index)
                self._fallback_sample = sample
                return sample
            except Exception as e:
                print(f"[Try random #{attempt_idx}] Failed to fetch sample {random_index}. Exception:", e)

        # Stage 4: last resort - time-limited random sampling, then cached fallback.
        # Previously this was an unbounded `while True` which could block longer than
        # the NCCL collective timeout (600 s) and cause a distributed SIGABRT crash.
        print(f"[WARNING] All retries exhausted for sample {i}. Trying random samples to keep training alive.")
        stage4_deadline = start_time + max_total_seconds
        while time.time() < stage4_deadline:
            try:
                random_index = random.randint(0, dataset_len - 1)
                sample = self._get_item(random_index)
                self._fallback_sample = sample
                return sample
            except Exception:
                continue

        # Time budget fully exhausted - return the cached fallback sample to keep
        # the dataloader worker alive and avoid an NCCL collective timeout.
        if self._fallback_sample is not None:
            print(f"[WARNING] Time budget exhausted for sample {i}. Returning cached fallback sample.")
            return self._fallback_sample

        raise RuntimeError(
            f"[FATAL] Cannot load any valid sample for index {i} within {max_total_seconds}s. "
            f"Dataset may be severely corrupted."
        )

    def _get_item(self, i) -> Dict[str, torch.Tensor]:
        sources = self.list_data_dict[i]
        if isinstance(i, int):
            sources = [sources]
        assert len(sources) == 1, "Don't know why it is wrapped to a list"  # FIXME

        # define some variables
        grid_thw_merged = None
        video_grid_thw_merged = None
        grid_thw = None
        video_grid_thw = None
        second_per_grid_ts = None

        if "image" in sources[0] or "images" in sources[0]:
            image_folder = self.list_data_dict[i]["data_path"]
            image_file = self.list_data_dict[i].get("image") if "image" in self.list_data_dict[i] else self.list_data_dict[i]["images"]
            if isinstance(image_file, List):
                if len(image_file) > 1:
                    image_file = [
                        os.path.join(image_folder, file) for file in image_file
                    ]
                    results = [self.process_image_unified(file) for file in image_file]
                    image, grid_thw = zip(*results)
                else:
                    image_file = image_file[0]
                    image_file = os.path.join(image_folder, image_file)
                    image, grid_thw = self.process_image_unified(image_file)
                    image = [image]
            else:
                image_file = os.path.join(image_folder, image_file)
                image, grid_thw = self.process_image_unified(image_file)
                image = [image]
            grid_thw_merged = copy.deepcopy(grid_thw)
            if not isinstance(grid_thw, Sequence):
                grid_thw_merged = [grid_thw_merged]
                grid_thw = [grid_thw]
            grid_thw_merged = [
                merged_thw.prod() // self.data_args.image_processor.merge_size**2
                for merged_thw in grid_thw_merged
            ]
        if "video" in sources[0]:
            video_folder = self.list_data_dict[i]["data_path"]
            video_infos = []
            for conv in self.list_data_dict[i]["conversations"]:
                if 'video' in conv:
                    video_info = conv['video']
                    if isinstance(video_info, list):
                        for vi in video_info:
                            vi['video']  = os.path.join(video_folder, vi['video'])
                        video_infos.extend(video_info)
                    else:
                        video_info['video'] = os.path.join(video_folder, video_info['video'])
                        video_infos.append(video_info)
            results = [self.process_video(video_info) for video_info in video_infos]
            video, video_grid_thw, second_per_grid_ts = zip(*results)
            video_grid_thw_merged = copy.deepcopy(video_grid_thw)
            if not isinstance(video_grid_thw, Sequence):
                video_grid_thw_merged = [video_grid_thw_merged]
                video_grid_thw = [video_grid_thw]
            video_grid_thw_merged = [
                merged_thw.prod() // self.data_args.image_processor.merge_size**2
                for merged_thw in video_grid_thw_merged
            ]
        chat_sources = copy.deepcopy([e["conversations"] for e in sources])
        system_prompt = sources[0].get('system_prompt', None)
        data_dict = preprocess_qwen_2_visual(
            chat_sources,
            self.tokenizer,
            system_prompt=system_prompt,
            grid_thw_image=grid_thw_merged if grid_thw_merged else None,
            grid_thw_video=video_grid_thw_merged if video_grid_thw_merged else None,
        )
        position_ids, _ = self.get_rope_index(
            self.data_args.image_processor.merge_size,
            data_dict["input_ids"],
            image_grid_thw=torch.stack(grid_thw, dim=0) if grid_thw else None,
            video_grid_thw=(
                torch.stack(video_grid_thw, dim=0) if video_grid_thw else None
            ),
            second_per_grid_ts=second_per_grid_ts if second_per_grid_ts else None,
        )
        if "image" not in sources[0] and "images" not in sources[0] and "video" not in sources[0]:
            grid_thw_merged = None
            sources = copy.deepcopy([e["conversations"] for e in sources])
            data_dict = preprocess_qwen_2_visual(
                sources, self.tokenizer, grid_thw=grid_thw_merged
            )
            position_ids = (
                torch.arange(0, data_dict["input_ids"].size(1))
                .view(1, -1)
                .unsqueeze(0)
                .expand(3, -1, -1)
            )

        data_dict["position_ids"] = position_ids
        data_dict["attention_mask"] = [data_dict["input_ids"][0].size(0)]

        if "image" in self.list_data_dict[i] or "images" in self.list_data_dict[i]:
            data_dict["pixel_values"] = torch.cat(image, dim=0)
            data_dict["image_grid_thw"] = torch.cat(
                [thw.unsqueeze(0) for thw in grid_thw], dim=0
            )
        # debug
        # if data_dict["pixel_values"].shape[0] != 4 * (data_dict["input_ids"][0] == 151655).sum().item():
        #     print(self.list_data_dict[i])
        #     print(self.tokenizer.decode(data_dict["input_ids"][0]))

        # video exist in the data
        elif "video" in self.list_data_dict[i]:
            data_dict["pixel_values_videos"] = torch.cat(video, dim=0)
            data_dict["video_grid_thw"] = torch.cat(
                [thw.unsqueeze(0) for thw in video_grid_thw], dim=0
            )

        return data_dict


def convert_normalized_coords_to_absolute(text: str, resized_height: int, resized_width: int) -> str:
    """
    Convert normalized coordinates in text to absolute pixel coordinates.

    Pattern: <obj>object_name</obj><box>[x1,y1,x2,y2]</box>at<t>time_in_seconds</t>

    The normalized coordinates [x1,y1,x2,y2] are in range [0,1] and will be converted
    to absolute pixel coordinates based on resized_width and resized_height.

    Args:
        text: The text containing normalized coordinates
        resized_height: The height of the resized video frame
        resized_width: The width of the resized video frame

    Returns:
        Text with coordinates converted to absolute pixel values
    """
    # Pattern to match <box>[x1,y1,x2,y2]</box>
    box_pattern = r'<box>\[([0-9.]+),\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)\]</box>'

    def replace_coords(match):
        x1, y1, x2, y2 = map(float, match.groups())
        # Convert normalized coords to absolute pixel coords
        abs_x1 = int(round(x1 * resized_width))
        abs_y1 = int(round(y1 * resized_height))
        abs_x2 = int(round(x2 * resized_width))
        abs_y2 = int(round(y2 * resized_height))
        return f'<box>[{abs_x1},{abs_y1},{abs_x2},{abs_y2}]</box>'

    return re.sub(box_pattern, replace_coords, text)


class VideoSupervisedDataset_AbsoluteCoord(Dataset):
    """
    Dataset for video supervised fine-tuning with absolute coordinate conversion.

    This class extends VideoSupervisedDataset functionality to convert normalized
    coordinates (<obj>object</obj><box>[x1,y1,x2,y2]</box>at<t>time</t>) in gpt
    responses to absolute pixel coordinates based on the resized video dimensions.

    The conversion uses smart_resize logic to determine the actual frame dimensions
    after preprocessing, then scales the normalized [0,1] coordinates to pixel values.
    """

    def __init__(self, tokenizer: transformers.PreTrainedTokenizer, data_args):
        super(VideoSupervisedDataset_AbsoluteCoord, self).__init__()

        # 设置随机种子，考虑分布式训练情况
        import torch.distributed as dist
        seed = getattr(data_args, 'seed', 42)
        if dist.is_initialized():
            seed = seed + dist.get_rank()
        random.seed(seed)

        dataset = data_args.dataset_use.split(",")
        dataset_list = data_list(dataset)
        rank0_print(f"Loading datasets: {dataset_list}")
        self.video_max_total_pixels = getattr(
            data_args, "video_max_total_pixels", 1664 * 28 * 28
        )
        self.video_min_total_pixels = getattr(
            data_args, "video_min_total_pixels", 256 * 28 * 28
        )
        self.model_type = data_args.model_type
        if data_args.model_type == "qwen3vl":
            self.get_rope_index = get_rope_index_3
        elif data_args.model_type == "qwen2.5vl":
            self.get_rope_index = get_rope_index_25
        else:
            self.get_rope_index = get_rope_index_2

        list_data_dict = []

        for data in dataset_list:
            file_format = data["annotation_path"].split(".")[-1]
            if file_format == "jsonl":
                annotations = read_jsonl(data["annotation_path"])
            else:
                annotations = json.load(open(data["annotation_path"], "r"))
            sampling_rate = data.get("sampling_rate", 1.0)
            if sampling_rate < 1.0:
                annotations = random.sample(
                    annotations, int(len(annotations) * sampling_rate)
                )
                print(f"sampling {len(annotations)} examples from dataset {data}")
            else:
                rank0_print(f"dataset name: {data}")
            for ann in annotations:
                ann["data_path"] = data["data_path"]
            list_data_dict += annotations

        rank0_print(f"Total training samples: {len(list_data_dict)}")

        rank0_print("Formatting inputs...Video specific sampling mode with absolute coords")
        self.tokenizer = tokenizer
        self.list_data_dict = list_data_dict
        self.data_args = data_args
        self.data_args.image_processor.max_pixels = data_args.max_pixels
        self.data_args.image_processor.min_pixels = data_args.min_pixels
        self.data_args.image_processor.size["longest_edge"] = data_args.max_pixels
        self.data_args.image_processor.size["shortest_edge"] = data_args.min_pixels
        self._fallback_sample = None

    def __len__(self):
        return len(self.list_data_dict)

    @property
    def lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            img_tokens = 128 if "image" in sample else 0
            length_list.append(
                sum(len(conv["value"].split()) for conv in sample["conversations"])
                + img_tokens
            )
        return length_list

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            cur_len = sum(
                len(conv["value"].split()) for conv in sample["conversations"]
            )
            cur_len = (
                cur_len if ("image" in sample) or ("video" in sample) else -cur_len
            )
            length_list.append(cur_len)
        return length_list

    @property
    def pre_calculated_length(self):
        if "num_tokens" in self.list_data_dict[0]:
            length_list = [sample["num_tokens"] for sample in self.list_data_dict]
            return np.array(length_list)
        else:
            print("No pre-calculated length available.")
            return np.array([1] * len(self.list_data_dict))

    def get_video_resized_dimensions(self, video_file: str, video_info: dict) -> Tuple[int, int]:
        """
        Get the resized dimensions of a video frame after smart_resize.

        Args:
            video_file: Path to the video file
            video_info: Dict containing video parameters (max_pixels, min_pixels, etc.)

        Returns:
            Tuple of (resized_height, resized_width)
        """
        # Get original video dimensions
        try:
            vr = VideoReader(video_file, num_threads=1)
            # Get first frame to determine dimensions
            frame = vr[0].asnumpy()
            ori_height, ori_width = frame.shape[:2]
        except Exception as e:
            try:
                decoder = VideoDecoder(video_file, device="cpu")
                frame = decoder.get_frames_at(indices=[0]).data[0]
                # frame shape is (C, H, W)
                ori_height, ori_width = frame.shape[1], frame.shape[2]
            except Exception as e2:
                print(f"Failed to get video dimensions: {e}, {e2}")
                # Return default dimensions
                return 224, 224

        # Get max/min pixels from video_info or use defaults
        max_pixels = video_info.get("max_pixels", self.data_args.video_max_frame_pixels)
        min_pixels = video_info.get("min_pixels", self.data_args.video_min_frame_pixels)

        # Apply smart_resize logic
        resized_height, resized_width = smart_resize(
            ori_height, ori_width,
            factor=IMAGE_FACTOR,
            min_pixels=min_pixels,
            max_pixels=max_pixels
        )

        return resized_height, resized_width

    def process_video(self, video_info, timeout_seconds=60):
        """Process video and return tensor, grid_thw, second_per_grid_ts, and resized dimensions."""
        video_file = video_info if isinstance(video_info, str) else video_info.get("video", str(video_info))
        # Check blacklist first to avoid wasting time on known-bad files
        if video_file in _failed_video_blacklist:
            raise RuntimeError(f"Video file is blacklisted (previously failed): {video_file}")
        old_handler = signal.signal(signal.SIGALRM, _video_decode_timeout_handler)
        try:
            return self._process_video_inner(video_info, timeout_seconds)
        except Exception:
            _failed_video_blacklist.add(video_file)
            raise
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

    def _process_video_inner(self, video_info, timeout_seconds):
        video_file = video_info if isinstance(video_info, str) else video_info.get("video", str(video_info))
        decord_attempts = 0
        max_decord_attempts = 1
        while decord_attempts < max_decord_attempts:
            try:
                signal.alarm(timeout_seconds)
                decord_video = self.video_decord(video_info)
                signal.alarm(0)
                return decord_video
            except VideoDecodeTimeout:
                print(f"Decord attempt {decord_attempts + 1} timed out ({timeout_seconds}s): {video_file}")
                decord_attempts += 1
            except Exception as e:
                print(f"Decord attempt {decord_attempts + 1} failed: {e}")
                decord_attempts += 1

        try:
            signal.alarm(timeout_seconds)
            torchcodec_video = self.video_torchcodec(video_info)
            signal.alarm(0)
            return torchcodec_video
        except VideoDecodeTimeout:
            print(f"torchcodec attempt timed out ({timeout_seconds}s): {video_file}")
        except Exception as e:
            print(f"torchcodec attempt failed: {e}")

        try:
            signal.alarm(timeout_seconds)
            torchvision_video = self.video_torchvision(video_info)
            signal.alarm(0)
            return torchvision_video
        except VideoDecodeTimeout:
            print(f"torchvision attempt timed out ({timeout_seconds}s): {video_file}")
            raise RuntimeError(f"All video decode attempts failed (timeout): {video_file}")
        except Exception as e:
            print(f"torchvision attempt failed: {e}")
            raise RuntimeError(f"All video decode attempts failed: {video_file}")

    def calculate_video_frame_range(
        self,
        ele: dict,
        total_frames: int,
        video_fps: float,
    ) -> tuple[int, int, int]:
        """Calculate the start and end frame indices based on the given time range."""
        if video_fps <= 0:
            raise ValueError("video_fps must be a positive number")
        if total_frames <= 0:
            raise ValueError("total_frames must be a positive integer")

        video_start = ele.get("video_start", None)
        video_end = ele.get("video_end", None)
        if video_start is None and video_end is None:
            return 0, total_frames - 1, total_frames

        max_duration = total_frames / video_fps
        if video_start is not None:
            video_start_clamped = max(0.0, min(video_start, max_duration))
            start_frame = math.ceil(video_start_clamped * video_fps)
        else:
            start_frame = 0
        if video_end is not None:
            video_end_clamped = max(0.0, min(video_end, max_duration))
            end_frame = math.floor(video_end_clamped * video_fps)
            end_frame = min(end_frame, total_frames - 1)
        else:
            end_frame = total_frames - 1

        if start_frame == end_frame or start_frame == end_frame + 1:
            if end_frame < total_frames - 2:
                end_frame += 2
            elif start_frame > 0:
                start_frame -= 2
        if start_frame > end_frame:
            raise ValueError(
                f"Invalid time range: Start frame {start_frame} exceeds end frame {end_frame}."
            )

        return start_frame, end_frame, end_frame - start_frame + 1

    def smart_nframes(
        self,
        ele: dict,
        total_frames: int,
        video_fps: int | float,
    ) -> int:
        """Calculate the number of frames for video used for model inputs."""
        assert not ("fps" in ele and "nframes" in ele), "Only accept either `fps` or `nframes`"
        if "nframes" in ele:
            nframes = round_by_factor(ele["nframes"], FRAME_FACTOR)
        else:
            fps = ele.get("fps", FPS)
            min_frames = ceil_by_factor(ele.get("min_frames", FPS_MIN_FRAMES), FRAME_FACTOR)
            max_frames = floor_by_factor(ele.get("max_frames", min(FPS_MAX_FRAMES, total_frames)), FRAME_FACTOR)
            nframes = total_frames / video_fps * fps
            if nframes > total_frames:
                logger.warning(f"smart_nframes: nframes[{nframes}] > total_frames[{total_frames}]")
            nframes = min(min(max(nframes, min_frames), max_frames), total_frames)
            nframes = floor_by_factor(nframes, FRAME_FACTOR)
        nframes = min(nframes, total_frames)
        if not (FRAME_FACTOR <= nframes and nframes <= total_frames):
            raise ValueError(f"nframes should in interval [{FRAME_FACTOR}, {total_frames}], but got {nframes}.")
        return nframes

    def video_decord(self, video_info):
        video_file = video_info['video']
        if not os.path.exists(video_file):
            print(f"File not exist: {video_file}")
        vr = VideoReader(video_file, num_threads=4)
        total_frames = len(vr)
        avg_fps = vr.get_avg_fps()

        # Get original dimensions from first frame
        frame = vr[0].asnumpy()
        ori_height, ori_width = frame.shape[:2]

        start_frame, end_frame, total_frames = self.calculate_video_frame_range(
            video_info, total_frames, avg_fps,
        )
        video_length = total_frames / avg_fps

        nframes = self.smart_nframes(video_info, total_frames=total_frames, video_fps=avg_fps)
        frame_idx = np.linspace(start_frame, end_frame, nframes, dtype=int)
        frame_idx = np.unique(frame_idx)
        video = vr.get_batch(frame_idx).asnumpy()

        return self.process_video_frames(video_info, video, frame_idx, video_length, ori_height, ori_width)

    def video_torchcodec(self, video_info):
        device = "cpu"
        video_file = video_info['video']
        decoder = VideoDecoder(video_file, device=device)
        total_frames = decoder.metadata.num_frames
        avg_fps = decoder.metadata.average_fps

        # Get original dimensions from first frame
        frame = decoder.get_frames_at(indices=[0]).data[0]
        ori_height, ori_width = frame.shape[1], frame.shape[2]

        start_frame, end_frame, total_frames = self.calculate_video_frame_range(
            video_info, total_frames, avg_fps,
        )
        video_length = total_frames / avg_fps

        nframes = self.smart_nframes(video_info, total_frames=total_frames, video_fps=avg_fps)
        frame_idx = np.linspace(start_frame, end_frame, nframes, dtype=int)
        frame_idx = np.unique(frame_idx)

        frame_batch = decoder.get_frames_at(indices=frame_idx.tolist())
        video = frame_batch.data.cpu().permute(0, 2, 3, 1).numpy()
        return self.process_video_frames(video_info, video, frame_idx, video_length, ori_height, ori_width)

    def video_torchvision(self, video_info):
        video_file = video_info["video"]
        if not os.path.exists(video_file):
            print(f"File not exist: {video_file}")

        video, audio, info = io.read_video(
            video_file,
            start_pts=video_info.get("video_start", 0.0),
            end_pts=video_info.get("video_end", None),
            pts_unit="sec",
            output_format="THWC",
        )

        total_frames, avg_fps = video.size(0), info["video_fps"]
        ori_height, ori_width = video.shape[1], video.shape[2]
        video_length = total_frames / avg_fps

        nframes = self.smart_nframes(video_info, total_frames=total_frames, video_fps=avg_fps)
        frame_idx = np.linspace(0, total_frames-1, nframes, dtype=int)
        frame_idx = np.unique(frame_idx)

        video = video[frame_idx]
        video = video.numpy()

        return self.process_video_frames(video_info, video, frame_idx, video_length, ori_height, ori_width)

    def process_video_frames(self, video_info, video, frame_idx, video_length, ori_height, ori_width):
        """
        Process video frames and return tensor, grid_thw, second_per_grid_ts, and resized dimensions.

        Returns:
            Tuple of (video_tensor, grid_thw, second_per_grid_ts, resized_height, resized_width)
        """
        fps = len(frame_idx) / video_length
        processor = copy.deepcopy(
            getattr(self.data_args, 'video_processor', self.data_args.image_processor)
        )
        max_pixels = video_info.get("max_pixels", self.data_args.video_max_frame_pixels)
        min_pixels = video_info.get("min_pixels", self.data_args.video_min_frame_pixels)
        processor.max_pixels = max_pixels
        processor.min_pixels = min_pixels
        processor.size["longest_edge"] = processor.max_pixels
        processor.size["shortest_edge"] = processor.min_pixels

        # Calculate resized dimensions using smart_resize
        resized_height, resized_width = smart_resize(
            ori_height, ori_width,
            factor=IMAGE_FACTOR,
            min_pixels=min_pixels,
            max_pixels=max_pixels
        )

        video_processed = processor.preprocess(
            videos=video,
            video_metadata=[{"fps": fps, "total_num_frames": len(video)}],
            return_tensors="pt",
        )
        video_tensor = video_processed["pixel_values_videos"]
        grid_thw = video_processed["video_grid_thw"][0]
        second_per_grid_ts = [
            self.data_args.image_processor.temporal_patch_size / fps
        ] * len(video_processed["video_grid_thw"])
        second_per_grid_ts = torch.tensor(second_per_grid_ts)

        return video_tensor, grid_thw, second_per_grid_ts, resized_height, resized_width

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        num_base_retries = 3
        num_neighbor_retries = 3
        num_random_retries = 3
        max_total_seconds = 300  # Total time budget (must be < NCCL timeout of 600s)
        dataset_len = len(self.list_data_dict)
        start_time = time.time()

        # Stage 1: try the current sample
        for attempt_idx in range(num_base_retries):
            if time.time() - start_time > max_total_seconds:
                print(f"[WARNING] Time budget ({max_total_seconds}s) exceeded for sample {i}, skipping to random fallback.")
                break
            try:
                sample = self._get_item(i)
                self._fallback_sample = sample  # cache a known-good sample
                return sample
            except Exception as e:
                print(f"[Try #{attempt_idx}] Failed to fetch sample {i}. Exception:", e)
                time.sleep(0.1)

        print(f"[WARNING] Sample {i} failed after {num_base_retries} retries, skipping.")

        # Stage 2: try nearby samples (i+1, i+2, ...) to maintain traversal order
        for offset in range(1, num_neighbor_retries + 1):
            if time.time() - start_time > max_total_seconds:
                print(f"[WARNING] Time budget ({max_total_seconds}s) exceeded, skipping to random fallback.")
                break
            neighbor_index = (i + offset) % dataset_len
            try:
                sample = self._get_item(neighbor_index)
                self._fallback_sample = sample
                return sample
            except Exception as e:
                print(f"[Try neighbor i+{offset}] Failed to fetch sample {neighbor_index}. Exception:", e)

        # Stage 3: random fallback to avoid crashing training
        for attempt_idx in range(num_random_retries):
            if time.time() - start_time > max_total_seconds:
                print(f"[WARNING] Time budget ({max_total_seconds}s) exceeded during random fallback.")
                break
            try:
                random_index = random.randint(0, dataset_len - 1)
                sample = self._get_item(random_index)
                self._fallback_sample = sample
                return sample
            except Exception as e:
                print(f"[Try random #{attempt_idx}] Failed to fetch sample {random_index}. Exception:", e)

        # Stage 4: last resort - time-limited random sampling, then cached fallback.
        # Previously this was an unbounded `while True` which could block longer than
        # the NCCL collective timeout (600 s) and cause a distributed SIGABRT crash.
        print(f"[WARNING] All retries exhausted for sample {i}. Trying random samples to keep training alive.")
        stage4_deadline = start_time + max_total_seconds
        while time.time() < stage4_deadline:
            try:
                random_index = random.randint(0, dataset_len - 1)
                sample = self._get_item(random_index)
                self._fallback_sample = sample
                return sample
            except Exception:
                continue

        # Time budget fully exhausted - return the cached fallback sample to keep
        # the dataloader worker alive and avoid an NCCL collective timeout.
        if self._fallback_sample is not None:
            print(f"[WARNING] Time budget exhausted for sample {i}. Returning cached fallback sample.")
            return self._fallback_sample

        raise RuntimeError(
            f"[FATAL] Cannot load any valid sample for index {i} within {max_total_seconds}s. "
            f"Dataset may be severely corrupted."
        )

    def _get_item(self, i) -> Dict[str, torch.Tensor]:
        sources = self.list_data_dict[i]
        if isinstance(i, int):
            sources = [sources]
        assert len(sources) == 1, "Don't know why it is wrapped to a list"

        # Define variables
        grid_thw_merged = None
        video_grid_thw_merged = None
        grid_thw = None
        video_grid_thw = None
        second_per_grid_ts = None

        if "video" in sources[0]:
            video_folder = self.list_data_dict[i]["data_path"]
            video_infos = []
            video_resized_dims = []  # Store (height, width) for each video

            # Collect video infos from conversations (use deep copy to avoid modifying original)
            for conv in self.list_data_dict[i]["conversations"]:
                if 'video' in conv:
                    video_info = copy.deepcopy(conv['video'])
                    if isinstance(video_info, list):
                        for vi in video_info:
                            vi['video'] = os.path.join(video_folder, vi['video'])
                        video_infos.extend(video_info)
                    else:
                        video_info['video'] = os.path.join(video_folder, video_info['video'])
                        video_infos.append(video_info)

            # Process videos and collect resized dimensions
            results = []
            for video_info in video_infos:
                result = self.process_video(video_info)
                results.append(result)
                # result is (video_tensor, grid_thw, second_per_grid_ts, resized_h, resized_w)
                video_resized_dims.append((result[3], result[4]))

            video, video_grid_thw, second_per_grid_ts, _, _ = zip(*results)
            video_grid_thw_merged = copy.deepcopy(video_grid_thw)
            if not isinstance(video_grid_thw, Sequence):
                video_grid_thw_merged = [video_grid_thw_merged]
                video_grid_thw = [video_grid_thw]
            video_grid_thw_merged = [
                merged_thw.prod() // self.data_args.image_processor.merge_size**2
                for merged_thw in video_grid_thw_merged
            ]

            # Convert coordinates in gpt responses based on corresponding video dimensions
            # Build mapping: for each conversation with video, track which video index it corresponds to
            # Use deep copy to avoid modifying original data
            conversations = copy.deepcopy(self.list_data_dict[i]["conversations"])
            video_idx = 0

            for conv_idx, conv in enumerate(conversations):
                if conv.get('from') == 'human' and 'video' in conv:
                    # Count how many videos in this human turn
                    video_info_in_conv = conv['video']
                    if isinstance(video_info_in_conv, list):
                        num_videos_in_turn = len(video_info_in_conv)
                    else:
                        num_videos_in_turn = 1

                    # Find the next gpt response
                    if conv_idx + 1 < len(conversations):
                        next_conv = conversations[conv_idx + 1]
                        if next_conv.get('from') == 'gpt':
                            # Get the resized dimensions for the videos in the previous human turn
                            # If multiple videos, use the first one's dimensions for coordinate conversion
                            # (This is a simplification - in practice you might want more sophisticated matching)
                            if video_idx < len(video_resized_dims):
                                resized_h, resized_w = video_resized_dims[video_idx]
                                # Convert coordinates in the gpt response
                                original_value = next_conv['value']
                                converted_value = convert_normalized_coords_to_absolute(
                                    original_value, resized_h, resized_w
                                )
                                conversations[conv_idx + 1]['value'] = converted_value

                    video_idx += num_videos_in_turn

            # Use converted conversations for this sample (don't modify original data)
            sources_with_converted_coords = copy.deepcopy(sources)
            sources_with_converted_coords[0]["conversations"] = conversations

        # Use converted sources if video exists, otherwise use original sources
        if "video" in sources[0]:
            chat_sources = copy.deepcopy([e["conversations"] for e in sources_with_converted_coords])
        else:
            chat_sources = copy.deepcopy([e["conversations"] for e in sources])
        system_prompt = sources[0].get('system_prompt', None)
        data_dict = preprocess_qwen_2_visual(
            chat_sources,
            self.tokenizer,
            system_prompt=system_prompt,
            grid_thw_image=grid_thw_merged if grid_thw_merged else None,
            grid_thw_video=video_grid_thw_merged if video_grid_thw_merged else None,
        )
        position_ids, _ = self.get_rope_index(
            self.data_args.image_processor.merge_size,
            data_dict["input_ids"],
            image_grid_thw=torch.stack(grid_thw, dim=0) if grid_thw else None,
            video_grid_thw=(
                torch.stack(video_grid_thw, dim=0) if video_grid_thw else None
            ),
            second_per_grid_ts=second_per_grid_ts if second_per_grid_ts else None,
        )
        if "image" not in sources[0] and "images" not in sources[0] and "video" not in sources[0]:
            grid_thw_merged = None
            sources = copy.deepcopy([e["conversations"] for e in sources])
            data_dict = preprocess_qwen_2_visual(
                sources, self.tokenizer, grid_thw=grid_thw_merged
            )
            position_ids = (
                torch.arange(0, data_dict["input_ids"].size(1))
                .view(1, -1)
                .unsqueeze(0)
                .expand(3, -1, -1)
            )

        data_dict["position_ids"] = position_ids
        data_dict["attention_mask"] = [data_dict["input_ids"][0].size(0)]

        if "video" in self.list_data_dict[i]:
            data_dict["pixel_values_videos"] = torch.cat(video, dim=0)
            data_dict["video_grid_thw"] = torch.cat(
                [thw.unsqueeze(0) for thw in video_grid_thw], dim=0
            )

        return data_dict


def pad_and_cat(tensor_list):
    max_length = max(tensor.shape[2] for tensor in tensor_list)

    padded_tensors = []
    for tensor in tensor_list:
        pad_length = max_length - tensor.shape[2]
        padded_tensor = torch.nn.functional.pad(tensor, (0, pad_length), "constant", 1)
        padded_tensors.append(padded_tensor)

    stacked_tensor = torch.cat(padded_tensors, dim=1)

    return stacked_tensor


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels, position_ids = tuple(
            [instance[key] for instance in instances]
            for key in ("input_ids", "labels", "position_ids")
        )
        input_ids = [ids.squeeze(0) for ids in input_ids]
        labels = [ids.squeeze(0) for ids in labels]
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=IGNORE_INDEX
        )
        position_ids = pad_and_cat(position_ids)
        input_ids = input_ids[:, : self.tokenizer.model_max_length]
        labels = labels[:, : self.tokenizer.model_max_length]
        position_ids = position_ids[:, :, : self.tokenizer.model_max_length]
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )
        images = list(
            instance["pixel_values"]
            for instance in instances
            if "pixel_values" in instance
        )
        videos = list(
            instance["pixel_values_videos"]
            for instance in instances
            if "pixel_values_videos" in instance
        )
        if len(images) != 0:
            concat_images = torch.cat([image for image in images], dim=0)
            grid_thw = [
                instance["image_grid_thw"]
                for instance in instances
                if "image_grid_thw" in instance
            ]
            grid_thw = torch.cat(grid_thw, dim=0)
        else:
            concat_images = None
            grid_thw = None

        if len(videos) != 0:
            concat_videos = torch.cat([video for video in videos], dim=0)
            video_grid_thw = [
                instance["video_grid_thw"]
                for instance in instances
                if "video_grid_thw" in instance
            ]
            video_grid_thw = torch.cat(video_grid_thw, dim=0)
        else:
            concat_videos = None
            video_grid_thw = None

        batch["pixel_values"] = concat_images
        batch["image_grid_thw"] = grid_thw
        batch["pixel_values_videos"] = concat_videos
        batch["video_grid_thw"] = video_grid_thw
        batch["position_ids"] = position_ids
        return batch


@dataclass
class FlattenedDataCollatorForSupervisedDataset(DataCollatorForSupervisedDataset):
    """Collate examples into packed sequence with multi-modal support."""

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels, position_ids, attention_mask = tuple(
            [instance[key] for instance in instances]
            for key in ("input_ids", "labels", "position_ids", "attention_mask")
        )
        attention_mask = list(
            itertools.chain(
                *(
                    instance["attention_mask"]
                    for instance in instances
                    if "attention_mask" in instance
                )
            )
        )
        seq_lens = torch.tensor([0] + attention_mask, dtype=torch.int32)
        cumsum_seq_lens = torch.cumsum(seq_lens, dim=0, dtype=torch.int32)
        input_ids = torch.cat(input_ids, dim=1)
        labels = torch.cat(labels, dim=1)
        position_ids = torch.cat(position_ids, dim=2)

        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=cumsum_seq_lens,
            position_ids=position_ids,
        )
        images = list(
            instance["pixel_values"]
            for instance in instances
            if "pixel_values" in instance
        )
        videos = list(
            instance["pixel_values_videos"]
            for instance in instances
            if "pixel_values_videos" in instance
        )
        if len(images) != 0:
            concat_images = torch.cat([image for image in images], dim=0)
            grid_thw = [
                instance["image_grid_thw"]
                for instance in instances
                if "image_grid_thw" in instance
            ]
            grid_thw = torch.cat(grid_thw, dim=0)
        else:
            concat_images = None
            grid_thw = None

        if len(videos) != 0:
            concat_videos = torch.cat([video for video in videos], dim=0)
            video_grid_thw = [
                instance["video_grid_thw"]
                for instance in instances
                if "video_grid_thw" in instance
            ]
            video_grid_thw = torch.cat(video_grid_thw, dim=0)
        else:
            concat_videos = None
            video_grid_thw = None

        batch["pixel_values"] = concat_images
        batch["image_grid_thw"] = grid_thw
        batch["pixel_values_videos"] = concat_videos
        batch["video_grid_thw"] = video_grid_thw

        return batch


# def make_supervised_data_module(
#     tokenizer: transformers.PreTrainedTokenizer, data_args
# ) -> Dict:
#     """Make dataset and collator for supervised fine-tuning."""
#     train_dataset = LazySupervisedDataset(tokenizer=tokenizer, data_args=data_args)
#     if data_args.data_flatten:
#         data_collator = FlattenedDataCollatorForSupervisedDataset(tokenizer=tokenizer)
#         return dict(
#             train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator
#         )
#     data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
#     return dict(
#         train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator
#     )

def make_supervised_data_module(
    tokenizer: transformers.PreTrainedTokenizer, data_args
) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""

    data_map = {
        "LAZY": LazySupervisedDataset,
        "Video_Tool": VideoSupervisedDataset,
        "Video_Tool_AbsCoord": VideoSupervisedDataset_AbsoluteCoord
    }
    
    # data_list 是包含各个数据集配置信息的字典列表
    dataset_use_dict = {}
    datasets = []
    for i, dataset_info in enumerate(data_list(data_args.dataset_use.split(","))):
        dataset_type = dataset_info.get("data_type", "LAZY")
        if dataset_type not in dataset_use_dict:
            dataset_use_dict[dataset_type] = []
        dataset_use_dict[dataset_type].append(data_args.dataset_use.split(",")[i])
    for dataset_type, dataset_use in dataset_use_dict.items():
        dataset_use = ','.join(dataset_use)
        _data_args = copy.deepcopy(data_args)
        _data_args.dataset_use = dataset_use
        dataset = data_map[dataset_type](tokenizer=tokenizer, data_args=_data_args) # 根据 data_type 找到对应 Dataset 类
        datasets.append(dataset)
    
    if len(datasets) == 1:
        train_dataset = datasets[0]
    else:
        train_dataset = ConcatDataset(datasets)
    
    # 选择 collator
    if data_args.data_flatten:
        data_collator = FlattenedDataCollatorForSupervisedDataset(tokenizer=tokenizer)
    else:
        data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    
    return dict(
        train_dataset=train_dataset,
        eval_dataset=None,
        data_collator=data_collator,
    )


if __name__ == "__main__":
    pass
    # test
    from qwenvl.train.argument import (
        ModelArguments,
        DataArguments,
        TrainingArguments,
    )
    from collections import Counter
    from transformers import AutoTokenizer, AutoProcessor, Qwen2VLImageProcessor, Trainer

    data_args = DataArguments()
    data_args.dataset_use = 'self_holmes_multiturn'
    data_args.model_type = "qwen2.5vl"
    data_args.image_processor = Qwen2VLImageProcessor.from_pretrained(
            '/softhome/zhengshurong/data/hf_cache/Qwen/Qwen2.5-VL-7B-Instruct',
        )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        '/softhome/zhengshurong/data/hf_cache/Qwen/Qwen2.5-VL-7B-Instruct',
        model_max_length=8192,
        padding_side="right",
        use_fast=False,
    )
    train_datamodule = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
    train_dataset = train_datamodule['train_dataset']
    lengths = []
    # print(train_dataset[1327])
    for i in range(len(train_dataset)):
        item = train_dataset[i]
        # 假设 item["input_ids"] 是个 list/tuple，取第一个 tensor
        lengths.append(item["input_ids"][0].size(0))

        # 统计分布
        length_counter = Counter(lengths)

        # 打印一些统计量
        print(f"总样本数: {len(lengths)}")
        print(f"平均长度: {sum(lengths)/len(lengths):.2f}")
        print(f"最大长度: {max(lengths)}")
        print(f"最小长度: {min(lengths)}")
