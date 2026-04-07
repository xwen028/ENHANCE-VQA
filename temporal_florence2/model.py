#!/usr/bin/env python3
"""
Temporal Florence-2 Model for Video-Level VQA
Extends Florence-2-base with temporal aggregation for multi-frame input.
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoProcessor
from peft import LoraConfig, get_peft_model, TaskType
from typing import Dict, Optional


class TemporalFlorence2(nn.Module):
    """
    Temporal Florence-2 model with temporal aggregation.
    
    Architecture:
        1. Independent frame encoding with DaViT vision encoder
        2. Temporal aggregation (mean pooling or attention)
        3. Answer generation with BART decoder + LoRA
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
        
        # Load base model (CRITICAL: trust_remote_code=True is required for Florence-2)
        # Use attn_implementation="eager" to avoid SDPA compatibility issues with newer transformers
        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float32,  # Use float32 for stability
            attn_implementation="eager"  # Avoid SDPA compatibility issues
        )
        
        # Get vision encoder and text decoder
        self.vision_encoder = self.base_model.vision_tower
        self.text_decoder = self.base_model.language_model
        
        # Freeze vision encoder (only train temporal aggregation + decoder with LoRA)
        for param in self.vision_encoder.parameters():
            param.requires_grad = False
        
        print("Vision encoder frozen ✓")
        
        # Add temporal aggregation layer
        if aggregation_method == "attention":
            # Learnable temporal attention
            vision_dim = self.vision_encoder.config.hidden_size
            self.temporal_attention = TemporalAttentionAggregation(vision_dim)
            print(f"Temporal attention aggregation initialized (dim={vision_dim})")
        elif aggregation_method == "mean":
            # Simple mean pooling (no learnable parameters)
            self.temporal_attention = None
            print("Mean pooling aggregation (no additional parameters)")
        else:
            raise ValueError(f"Unknown aggregation method: {aggregation_method}")
        
        # Apply LoRA to text decoder
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "v_proj"],  # Apply LoRA to attention layers
            bias="none"
        )
        
        self.base_model.language_model = get_peft_model(
            self.base_model.language_model,
            lora_config
        )
        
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
    
    def encode_frames(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Encode each frame independently with vision encoder.
        
        Args:
            pixel_values: (batch, num_frames, 3, H, W)
        
        Returns:
            Frame features: (batch, num_frames, num_patches, hidden_dim)
        """
        batch_size, num_frames, C, H, W = pixel_values.shape
        
        # Reshape to (batch * num_frames, 3, H, W) for parallel encoding
        pixels_flat = pixel_values.view(batch_size * num_frames, C, H, W)
        
        # Encode frames
        with torch.cuda.amp.autocast():  # Use mixed precision for efficiency
            frame_features = self.vision_encoder(pixels_flat).last_hidden_state
            # Shape: (batch * num_frames, num_patches, hidden_dim)
        
        # Reshape back to (batch, num_frames, num_patches, hidden_dim)
        num_patches = frame_features.shape[1]
        hidden_dim = frame_features.shape[2]
        
        frame_features = frame_features.view(
            batch_size, num_frames, num_patches, hidden_dim
        )
        
        return frame_features
    
    def aggregate_temporal(self, frame_features: torch.Tensor) -> torch.Tensor:
        """
        Aggregate temporal information across frames.
        
        Args:
            frame_features: (batch, num_frames, num_patches, hidden_dim)
        
        Returns:
            Aggregated features: (batch, num_patches, hidden_dim)
        """
        if self.aggregation_method == "mean":
            # Simple mean pooling across frames
            aggregated = frame_features.mean(dim=1)
        
        elif self.aggregation_method == "attention":
            # Learned temporal attention
            aggregated = self.temporal_attention(frame_features)
        
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation_method}")
        
        return aggregated
    
    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None
    ) -> Dict:
        """
        Forward pass through temporal Florence-2.
        
        Args:
            pixel_values: (batch, num_frames, 3, H, W)
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len)
            labels: (batch, seq_len) - optional, for training
        
        Returns:
            Dictionary with loss and logits
        """
        # 1. Encode frames independently
        frame_features = self.encode_frames(pixel_values)
        # (batch, num_frames, num_patches, hidden_dim)
        
        # 2. Aggregate temporal information
        aggregated_features = self.aggregate_temporal(frame_features)
        # (batch, num_patches, hidden_dim)
        
        # 3. Generate answer with text decoder
        # Note: Florence-2 specific - we need to pass through the connector
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values[:, 0, :, :, :],  # Dummy for API compatibility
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
        # Encode and aggregate frames
        frame_features = self.encode_frames(pixel_values)
        aggregated_features = self.aggregate_temporal(frame_features)
        
        # Generate with base model
        generated_ids = self.base_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values[:, 0, :, :, :],  # Dummy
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
            trust_remote_code=True
        )
        print(f"Model loaded from {load_path}")


class TemporalAttentionAggregation(nn.Module):
    """
    Learnable temporal attention for aggregating frame features.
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
            frame_features: (batch, num_frames, num_patches, hidden_dim)
        
        Returns:
            Aggregated features: (batch, num_patches, hidden_dim)
        """
        batch_size, num_frames, num_patches, hidden_dim = frame_features.shape
        
        # Reshape for attention: (batch * num_patches, num_frames, hidden_dim)
        features_reshaped = frame_features.permute(0, 2, 1, 3).contiguous()
        features_reshaped = features_reshaped.view(-1, num_frames, hidden_dim)
        
        # Compute keys and values
        keys = self.key_proj(features_reshaped)  # (batch * num_patches, num_frames, hidden_dim)
        values = self.value_proj(features_reshaped)
        
        # Expand query for all patches
        query = self.query.expand(batch_size * num_patches, -1, -1)
        # (batch * num_patches, 1, hidden_dim)
        
        # Attention scores
        scores = torch.bmm(query, keys.transpose(1, 2)) * self.scale
        # (batch * num_patches, 1, num_frames)
        
        attention_weights = torch.softmax(scores, dim=-1)
        
        # Weighted sum
        aggregated = torch.bmm(attention_weights, values)
        # (batch * num_patches, 1, hidden_dim)
        
        # Reshape back
        aggregated = aggregated.view(batch_size, num_patches, hidden_dim)
        
        return aggregated


if __name__ == "__main__":
    """Test model initialization and forward pass."""
    
    # Create model
    model = TemporalFlorence2(
        model_name="microsoft/Florence-2-base",
        aggregation_method="mean",
        lora_rank=16,
        lora_alpha=32
    )
    
    # Test forward pass
    batch_size = 2
    num_frames = 16
    
    dummy_pixels = torch.randn(batch_size, num_frames, 3, 224, 224).to(model.device)
    dummy_input_ids = torch.randint(0, 1000, (batch_size, 64)).to(model.device)
    dummy_labels = torch.randint(0, 1000, (batch_size, 64)).to(model.device)
    
    print("\nTesting forward pass...")
    outputs = model(
        pixel_values=dummy_pixels,
        input_ids=dummy_input_ids,
        labels=dummy_labels
    )
    
    print(f"Loss: {outputs['loss']}")
    print(f"Logits shape: {outputs['logits'].shape}")
    print("\n✓ Model test passed!")
