#!/usr/bin/env python3
"""
Simple Evaluation Script - Checks checkpoint format first
"""

import os
import json
import torch
from pathlib import Path
from datetime import datetime

print("="*80)
print("CHECKPOINT INSPECTION & EVALUATION")
print("="*80)

# Your checkpoint path
CHECKPOINT_DIR = "/mnt/markwen/medico_quick_run/v2-20251224-060223/checkpoint-125"

print(f"\nInspecting: {CHECKPOINT_DIR}")
print("-" * 80)

# List all files in checkpoint
checkpoint_path = Path(CHECKPOINT_DIR)
if checkpoint_path.exists():
    files = list(checkpoint_path.glob("*"))
    print("Files in checkpoint:")
    for f in files:
        print(f"  - {f.name} ({f.stat().st_size / 1024 / 1024:.1f} MB)")
    
    # Check for adapter config (indicates LoRA/PEFT was used)
    adapter_config = checkpoint_path / "adapter_config.json"
    if adapter_config.exists():
        print("\n✓ Found adapter_config.json - This is a PEFT checkpoint")
        with open(adapter_config) as f:
            config = json.load(f)
            print(f"  Adapter type: {config.get('peft_type', 'unknown')}")
    
    # Check for regular PyTorch checkpoint
    pytorch_model = checkpoint_path / "pytorch_model.bin"
    if pytorch_model.exists():
        print("\n✓ Found pytorch_model.bin - This is a full model checkpoint")
    
    # Check for safetensors
    safetensors = list(checkpoint_path.glob("*.safetensors"))
    if safetensors:
        print(f"\n✓ Found {len(safetensors)} safetensors file(s)")
else:
    print(f"❌ Checkpoint directory not found!")
    exit(1)

print("\n" + "="*80)
print("RECOMMENDED NEXT STEP:")
print("="*80)

if adapter_config.exists():
    print("""
This is a PEFT/LoRA checkpoint. Use this approach:

from peft import PeftModel
from transformers import AutoModelForVision2Seq, AutoProcessor

# Load base model
base_model = AutoModelForVision2Seq.from_pretrained("google/paligemma-3b-pt-224")
# Load PEFT adapter
model = PeftModel.from_pretrained(base_model, "{}")
""".format(CHECKPOINT_DIR))
elif pytorch_model.exists():
    print("""
This is a full model checkpoint. Use this approach:

from transformers import AutoModelForVision2Seq

model = AutoModelForVision2Seq.from_pretrained("{}")
""".format(CHECKPOINT_DIR))
else:
    print("""
Unclear checkpoint format. Try:

from transformers import AutoModelForVision2Seq

model = AutoModelForVision2Seq.from_pretrained("{}")
""".format(CHECKPOINT_DIR))

print("\n" + "="*80)
print("Quick test - can we load the checkpoint?")
print("-" * 80)

try:
    from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
    
    print("Attempting to load checkpoint...")
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        CHECKPOINT_DIR,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    print("✅ SUCCESS! Checkpoint loaded directly!")
    print(f"   Model type: {type(model).__name__}")
    
except Exception as e:
    print(f"❌ Direct loading failed: {e}")
    print("\nTrying PEFT approach...")
    
    try:
        from peft import PeftModel
        from transformers import PaliGemmaForConditionalGeneration
        
        print("Loading base model...")
        base_model = PaliGemmaForConditionalGeneration.from_pretrained(
            "google/paligemma-3b-pt-224",
            torch_dtype=torch.float16,
            device_map="auto",
        )
        
        print("Loading PEFT adapter...")
        model = PeftModel.from_pretrained(base_model, CHECKPOINT_DIR)
        print("✅ SUCCESS! PEFT checkpoint loaded!")
        
    except Exception as e2:
        print(f"❌ PEFT loading also failed: {e2}")
        print("\n⚠ Manual intervention needed - see error messages above")
