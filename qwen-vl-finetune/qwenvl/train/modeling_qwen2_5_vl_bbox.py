from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
from transformers import Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLCausalLMOutputWithPast
from transformers.processing_utils import Unpack
from transformers.utils import (
    ModelOutput,
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    logging,
    replace_return_docstrings,
)
from torch.nn import CrossEntropyLoss

logger = logging.get_logger(__name__)

class Qwen2_5_VLForBBoxGeneration(Qwen2_5_VLForConditionalGeneration):
    def __init__(self, config):
        super().__init__(config)
        # Assuming we want to predict coordinates in range [0, 1000)
        # Soft-argmax requires a distribution over these bins.
        self.bbox_bins = 1000
        self.bbox_head = nn.Sequential(
            nn.Linear(config.text_config.hidden_size, config.text_config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.text_config.hidden_size, self.bbox_bins)
        )
        # Initialize weights
        for m in self.bbox_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=getattr(config, 'initializer_range', 0.02))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # We will set the token IDs for x1, y1, x2, y2 later after tokenizer is loaded
        # or we can pass them in config if we added them to config.
        # For now, we will look them up dynamically or expect them to be passed in kwargs?
        # Better to store them in the model instance.
        self.bbox_token_ids = None

        # Loss configuration (can be overridden after model creation via data_args)
        # bbox_loss_weight: multiplier for bbox loss (e.g. 0.01 to match CE loss scale)
        # bbox_normalize_coords: if True, normalize coords [0,999] -> [0,1] before loss
        self.bbox_loss_weight = 1.0
        self.bbox_normalize_coords = False

    @property
    def visual(self):
        return self.model.visual

    def set_bbox_token_ids(self, token_ids):
        # token_ids: list of 4 integers [x1_id, y1_id, x2_id, y2_id]
        self.bbox_token_ids = token_ids

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor = None,
        position_ids: torch.LongTensor = None,
        past_key_values: List[torch.FloatTensor] = None,
        inputs_embeds: torch.FloatTensor = None,
        labels: torch.LongTensor = None,
        use_cache: bool = None,
        output_attentions: bool = None,
        output_hidden_states: bool = None,
        pixel_values: torch.Tensor = None,
        pixel_values_videos: torch.FloatTensor = None,
        image_grid_thw: torch.LongTensor = None,
        video_grid_thw: torch.LongTensor = None,
        rope_deltas: torch.LongTensor = None,
        bbox_labels: torch.FloatTensor = None,
        **kwargs,
    ):

        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        if bbox_labels is not None:
            output_hidden_states = True

        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            rope_deltas=rope_deltas,
            **kwargs,
        )

        loss = outputs.loss

        if bbox_labels is not None:
            # bbox_labels: (batch_size, seq_len) - containing coordinate values, or -100 for non-bbox tokens
            # We assume bbox_labels has valid values (>=0) where we want to apply soft-argmax loss

            # outputs.hidden_states is a tuple of (batch_size, seq_len, hidden_size)
            # We take the last layer's hidden state
            hidden_states = outputs.hidden_states[-1]

            # Pass through MLP
            # Use the hidden state corresponding to the token that *predicts* the coordinate?
            # If the input is <x1>, the output hidden state at that position is used to predict the value.
            # So alignment is correct: hidden_states[i] corresponds to input_ids[i].

            # Apply bbox head
            # (batch_size, seq_len, hidden_size) -> (batch_size, seq_len, hidden_size) -> (batch_size, seq_len, num_bins)
            bbox_features = self.bbox_head[0](hidden_states)
            bbox_features = self.bbox_head[1](bbox_features)
            bbox_logits = self.bbox_head[2](bbox_features)

            # Soft-argmax
            probs = torch.softmax(bbox_logits, dim=-1)
            # bins = [0, 1, ..., 999]
            bins = torch.arange(bbox_logits.size(-1), device=probs.device, dtype=probs.dtype)

            # coords_pred = sum(probs * bins)
            # (batch_size, seq_len, num_bins) * (num_bins) -> sum -> (batch_size, seq_len)
            coords_pred = torch.sum(probs * bins, dim=-1)

            # Mask for valid bbox labels
            # Assuming bbox_labels use -100 for ignore
            mask = bbox_labels != -100

            if mask.any():
                targets = bbox_labels[mask].float()
                preds = coords_pred[mask]

                # Optionally normalize coords [0,999] -> [0,1] to reduce loss scale
                # Controlled by self.bbox_normalize_coords (set from --bbox_normalize_coords)
                if self.bbox_normalize_coords:
                    targets = targets / (self.bbox_bins - 1)
                    preds = preds / (self.bbox_bins - 1)

                # Use SmoothL1Loss for regression
                bbox_loss = torch.nn.functional.smooth_l1_loss(preds, targets, reduction='mean')

                # Apply weight to balance with CE loss
                # Controlled by self.bbox_loss_weight (set from --bbox_loss_weight)
                bbox_loss = self.bbox_loss_weight * bbox_loss

                # Add to total loss
                if loss is None:
                    loss = bbox_loss
                else:
                    loss = loss + bbox_loss

            outputs.loss = loss

        return outputs
