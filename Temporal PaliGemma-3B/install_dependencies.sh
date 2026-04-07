#!/bin/bash
#
# Quick Installation Script for Temporal PaliGemma Dependencies
# Run this once before training
#

echo "Installing Temporal PaliGemma dependencies..."

# Install PyTorch with CUDA support
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install Transformers and PEFT
pip3 install transformers>=4.36.0
pip3 install peft>=0.7.0
pip3 install accelerate>=0.24.0

# Install data processing libraries
pip3 install pandas numpy Pillow tqdm

echo "✅ Installation complete!"
echo ""
echo "To start training:"
echo "  screen -S paligemma"
echo "  python3 train_temporal_paligemma.py"
echo "  # Detach: Ctrl+A, D"
