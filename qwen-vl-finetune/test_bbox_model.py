import sys
print("Starting script...", flush=True)
import torch
import os
try:
    from transformers import Qwen2_5_VLConfig, Qwen2Config, Qwen2_5_VLForConditionalGeneration
    # from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLCausalLMOutputWithPast
    from qwenvl.train.modeling_qwen2_5_vl_bbox import Qwen2_5_VLForBBoxGeneration
    from unittest.mock import MagicMock
    from dataclasses import dataclass
except ImportError as e:
    print(f"ImportError: {e}")
    sys.exit(1)

print("Imports successful.", flush=True)

@dataclass
class Qwen2_5_VLCausalLMOutputWithPast:
    loss: object = None
    logits: object = None
    past_key_values: object = None
    hidden_states: object = None
    attentions: object = None

# Mock parent forward
def mock_forward(self, input_ids=None, output_hidden_states=None, **kwargs):
    # Return dummy output
    batch_size, seq_len = input_ids.shape
    # config.hidden_size might be text_config.hidden_size
    hidden_size = getattr(self.config, "hidden_size", getattr(self.config.text_config, "hidden_size", 128))
    
    # Create dummy hidden states
    # Tuple of hidden states (one per layer). We need the last one.
    # Shape: (batch_size, seq_len, hidden_size)
    hidden_states = (torch.randn(batch_size, seq_len, hidden_size),)
    
    return Qwen2_5_VLCausalLMOutputWithPast(
        loss=None,
        logits=torch.randn(batch_size, seq_len, getattr(self.config, "vocab_size", 1000)),
        past_key_values=None,
        hidden_states=hidden_states if output_hidden_states else None,
        attentions=None
    )

Qwen2_5_VLForConditionalGeneration.forward = mock_forward

# Mock config
try:
    # Use defaults first
    config = Qwen2_5_VLConfig()
    
    # Downsize for test
    config.hidden_size = 128
    config.num_hidden_layers = 2
    config.num_attention_heads = 4
    config.intermediate_size = 256
    config.vocab_size = 1000
    
    # Set rope_scaling to avoid mrope_section error
    config.rope_scaling = {"type": "default", "mrope_section": [16, 24, 24], "rope_type": "default"}
    # Force set rope_parameters if it exists or create it
    if not hasattr(config, 'rope_parameters'):
        config.rope_parameters = {}
    config.rope_parameters["mrope_section"] = [16, 24, 24]
    
    if hasattr(config, 'text_config'):
        config.text_config.hidden_size = 128
        config.text_config.num_hidden_layers = 2
        config.text_config.num_attention_heads = 4
        config.text_config.intermediate_size = 256
        config.text_config.vocab_size = 1000
        
    if hasattr(config, 'vision_config'):
        config.vision_config.hidden_size = 128
        config.vision_config.depth = 2
        config.vision_config.num_heads = 4
        config.vision_config.intermediate_size = 256
    
    print("Config created.", flush=True)

    # Initialize model
    model = Qwen2_5_VLForBBoxGeneration(config)
    print("Model initialized successfully.", flush=True)

    # Mock input
    input_ids = torch.randint(0, 1000, (1, 10))
    bbox_labels = torch.full((1, 10), -100, dtype=torch.float)
    bbox_labels[0, 5] = 500.0 # Valid label at index 5

    # Forward pass
    outputs = model(input_ids=input_ids, bbox_labels=bbox_labels)
    print("Forward pass successful.", flush=True)
    print(f"Loss: {outputs.loss}", flush=True)

    # Check if bbox_head parameters are trainable
    for n, p in model.bbox_head.named_parameters():
        print(f"{n}: requires_grad={p.requires_grad}", flush=True)

except Exception as e:
    print(f"Error: {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)
