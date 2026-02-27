import torch
import sys
import os
import re
# Add project path
sys.path.append('/mnt/data/home/zhengshurong/project/Qwen2.5-VL/qwen-vl-finetune')

from qwenvl.data.data_qwen import process_bbox_in_text, create_bbox_labels

# Mock tokenizer
class MockTokenizer:
    def __init__(self):
        self.vocab = {
            "<|x1|>": 1001,
            "<|y1|>": 1002,
            "<|x2|>": 1003,
            "<|y2|>": 1004,
            "<box>": 1005,
            "</box>": 1006,
            "<obj>": 1007,
            "</obj>": 1008
        }
    
    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token, 0)
        
    def encode(self, text):
        # Simple mock encoding
        # In reality, tokenizer splits by tokens.
        # Here we just map known tokens or dummy.
        ids = []
        # Split by known tokens
        pattern = r"(<\|x1\|>|<\|y1\|>|<\|x2\|>|<\|y2\|>|<box>|</box>|<obj>|</obj>)"
        parts = re.split(pattern, text)
        for p in parts:
            if p in self.vocab:
                ids.append(self.vocab[p])
            elif p.strip():
                # Dummy tokens for text
                ids.extend([1] * len(p.strip()))
        return ids

tokenizer = MockTokenizer()

# Test cases
chat_sources = [
    [
        {"role": "user", "content": "Detect objects."},
        {"role": "assistant", "content": "<obj>cat</obj><box>100, 200, 300, 400</box>"}
    ],
    [
        {"role": "user", "content": "Detect objects."},
        {"role": "assistant", "content": "<obj>dog</obj><box>  50, 60, 70, 80 </box>"}
    ]
]

print("Original sources:")
for s in chat_sources:
    print(s[1]['content'])

# Run processing
new_sources, bbox_values_list = process_bbox_in_text(chat_sources)

print("\nProcessed sources:")
for s in new_sources:
    print(s[1]['content'])

print("\nExtracted bbox values:")
print(bbox_values_list)

# Verify format
expected_content = "<obj>cat</obj><box><|x1|><|y1|><|x2|><|y2|></box>"
if new_sources[0][1]['content'] == expected_content:
    print("\nFormat check PASSED: Content replaced correctly.")
else:
    print(f"\nFormat check FAILED: Expected {expected_content}, got {new_sources[0][1]['content']}")

# Verify values
if bbox_values_list[0] == [100, 200, 300, 400]:
    print("Value check PASSED: Values extracted correctly.")
else:
    print(f"Value check FAILED: Expected [100, 200, 300, 400], got {bbox_values_list[0]}")

# Test label creation
# Create mock input_ids for the first sample
# Text: "<obj>cat</obj><box><|x1|><|y1|><|x2|><|y2|></box>"
# Mock IDs: [1007, 1, 1, 1, 1008, 1005, 1001, 1002, 1003, 1004, 1006]
input_ids_list = [1007, 1, 1, 1, 1008, 1005, 1001, 1002, 1003, 1004, 1006]
input_ids = torch.tensor([input_ids_list])

bbox_labels = create_bbox_labels(input_ids, [bbox_values_list[0]], tokenizer)

print("\nBBox Labels:")
print(bbox_labels)

# Verify labels
# Indices of x1, y1, x2, y2 are 6, 7, 8, 9
# Values should be 100, 200, 300, 400 at these indices
passed = True
expected_indices = [6, 7, 8, 9]
expected_vals = [100, 200, 300, 400]

for idx, val in zip(expected_indices, expected_vals):
    if bbox_labels[0, idx] != val:
        passed = False
        print(f"Label check FAILED at index {idx}: Expected {val}, got {bbox_labels[0, idx]}")

if passed:
    print("Label check PASSED.")
