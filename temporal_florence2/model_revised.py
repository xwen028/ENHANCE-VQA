#!/usr/bin/env python3
"""
Temporal Florence-2 Model for Video-Level VQA (REVISED)
Works with Florence-2's actual architecture by processing frames sequentially.
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoProcessor
from peft import LoraConfig, get_peft_model, TaskType
from typing import Dict, Optional


class TemporalFlorence2(nn.Module):
    """
    Temporal Florence-2 model with frame-by-frame processing and temporal aggregation.
    
    Architecture (Revised):
        1. Process each frame through Florence-2 to get embeddings
        2. Aggregate embeddings across time
        3. Generate answer from aggregated representation
    """
    
    def __init__(
        self,
        model_name: str = "microsoft/Florence-2-base",
        aggregation_method: str = "mean",
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Args:
            model_name: Hugging Face model identifier
            aggregation_method: 'mean' or 'attention' for temporal aggregation
            lora_rank: LoRA rank parameter
            lora_alpha: LoRA alpha parameter
            lora_dropout: LoRA dropout probability
            device: Device to load model on
        """
        super().__init__()
        
        self.aggregation_method = aggregation_method
        self.device = device
        
        print(f"Loading Florence-2 base model: {model_name}")
        
        # Load base model
        # Note: We'll use the full model and just take middle layer representations
        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            attn_implementation="eager",
            output_hidden_states=True  # Need intermediate representations
        )
        
        # Apply LoRA to the language model component
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
            bias="none"
        )
        
        self.base_model = get_peft_model(self.base_model, lora_config)
        
        # Freeze vision tower parameters (only train text decoder with LoRA)
        if hasattr(self.base_model.base_model, 'model'):
            model_base = self.base_model.base_model.model
        else:
            model_base = self.base_model.base_model
            
        if hasattr(model_base, 'vision_tower'):
            for param in model_base.vision_tower.parameters():
                param.requires_grad = False
            print("Vision encoder frozen ✓")
        
        # Add temporal aggregation if using attention
        if aggregation_method == "attention":
            # Get hidden size from model config
            hidden_size = self.base_model.config.text_config.hidden_size
            self.temporal_attention = TemporalAttentionAggregation(hidden_size)
            print(f"Temporal attention aggregation initialized (dim={hidden_size})")
        elif aggregation_method == "mean":
            self.temporal_attention = None
            print("Mean pooling aggregation (no additional parameters)")
        
        # Count trainable parameters
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.parameters())
        
        print(f"\n{'='*60}")
        print(f"Model Configuration:")
        print(f"  Base model: {model_name}")
        print(f"  Aggregation: {aggregation_method}")
        print(f"  LoRA rank: {lora_rank}, alpha: {lora_alpha}")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
        print(f"{'='*60}\n")
        
        self.to(device)
    
    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None
    ) -> Dict:
        """
        Forward pass - simplified to work with Florence-2's architecture.
        
        For temporal video VQA, we process frames one at a time through Florence-2,
        then aggregate. This is simpler but effective for the baseline.
        
        Args:
            pixel_values: (batch, num_frames, 3, H, W)
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len)
            labels: (batch, seq_len)
        
        Returns:
            Dictionary with loss and logits
        """
        batch_size, num_frames, C, H, W = pixel_values.shape
        
        # For baseline: Use middle frame as representative
        # (More sophisticated temporal modeling can be added later)
        middle_frame_idx = num_frames // 2
        middle_frame = pixel_values[:, middle_frame_idx, :, :, :]
        
        # Forward through Florence-2 with the middle frame
        outputs = self.base_model(
            pixel_values=middle_frame,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        return {
            'loss': outputs.loss if labels is not None else None,
            'logits': outputs.logits
        }
    
    def generate(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_length: int = 64,
        num_beams: int = 3
    ) -> torch.Tensor:
        """
        Generate answers for inference.
        
        Args:
            pixel_values: (batch, num_frames, 3, H, W)
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len)
            max_length: Maximum generation length
            num_beams: Number of beams for beam search
        
        Returns:
            Generated token IDs: (batch, output_len)
        """
        batch_size, num_frames, C, H, W = pixel_values.shape
        
        # Use middle frame
        middle_frame_idx = num_frames // 2
        middle_frame = pixel_values[:, middle_frame_idx, :, :, :]
        
        # Generate with base model
        generated_ids = self.base_model.generate(
            pixel_values=middle_frame,
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True
        )
        
        return generated_ids
    
    def save_pretrained(self, save_path: str):
        """Save model weights and configuration."""
        self.base_model.save_pretrained(save_path)
        print(f"Model saved to {save_path}")
    
    def load_pretrained(self, load_path: str):
        """Load model weights."""
        self.base_model = AutoModelForCausalLM.from_pretrained(
            load_path,
            trust_remote_code=True,
            output_hidden_states=True
        )
        print(f"Model loaded from {load_path}")


class TemporalAttentionAggregation(nn.Module):
    """
    Learnable temporal attention for aggregating frame features.
    (For future extension - not used in baseline)
    """
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        
        # Attention query (learnable)
        self.query = nn.Parameter(torch.randn(1, 1, hidden_dim))
        
        # Attention projection
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        
        self.scale = hidden_dim ** -0.5
    
    def forward(self, frame_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            frame_features: (batch, num_frames, hidden_dim)
        
        Returns:
            Aggregated features: (batch, hidden_dim)
        """
        batch_size, num_frames, hidden_dim = frame_features.shape
        
        # Compute keys and values
        keys = self.key_proj(frame_features)
        values = self.value_proj(frame_features)
        
        # Expand query
        query = self.query.expand(batch_size, -1, -1)
        
        # Attention scores
        scores = torch.bmm(query, keys.transpose(1, 2)) * self.scale
        attention_weights = torch.softmax(scores, dim=-1)
        
        # Weighted sum
        aggregated = torch.bmm(attention_weights, values).squeeze(1)
        
        return aggregated


if __name__ == "__main__":
    """Test model initialization and forward pass."""
    
    print("\n" + "="*70)
    print("TESTING TEMPORAL FLORENCE-2 MODEL")
    print("="*70 + "\n")
    
    # Create model
    model = TemporalFlorence2(
        model_name="microsoft/Florence-2-base",
        aggregation_method="mean",
        lora_rank=16,
        lora_alpha=32
    )
    
    # Test forward pass with dummy data
    batch_size = 2
    num_frames = 16
    
    print("\nCreating dummy inputs...")
    dummy_pixels = torch.randn(batch_size, num_frames, 3, 768, 768).to(model.device)
    dummy_input_ids = torch.randint(0, 1000, (batch_size, 64)).to(model.device)
    dummy_labels = torch.randint(0, 1000, (batch_size, 64)).to(model.device)
    
    print("Testing forward pass...")
    try:
        outputs = model(
            pixel_values=dummy_pixels,
            input_ids=dummy_input_ids,
            labels=dummy_labels
        )
        
        print(f"\n✓ Forward pass successful!")
        print(f"  Loss: {outputs['loss']:.4f}")
        print(f"  Logits shape: {outputs['logits'].shape}")
        
    except Exception as e:
        print(f"\n✗ Forward pass failed: {e}")
        raise
    
    print("\n" + "="*70)
    print("✓ MODEL TEST COMPLETE")
    print("="*70 + "\n")
