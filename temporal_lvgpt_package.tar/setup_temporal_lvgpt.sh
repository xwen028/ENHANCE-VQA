#!/bin/bash
# Setup script for Temporal LV-GPT training environment
# Run this on SMU GPU server before training

echo "=========================================="
echo "Temporal LV-GPT Setup"
echo "=========================================="

# Create output directory structure
echo ""
echo "Creating output directories..."
mkdir -p /home/XINGDI/temporal_lvgpt/checkpoints
mkdir -p /home/XINGDI/temporal_lvgpt/results

# Install required packages
echo ""
echo "Installing required packages..."
pip install --break-system-packages torch torchvision transformers timm pillow numpy pandas scikit-learn tqdm

# Verify data structure
echo ""
echo "Verifying data structure..."
if [ -d "/home/XINGDI/temporal_florence2/data/iframes" ]; then
    echo "✓ I-frames directory found"
    frame_count=$(find /home/XINGDI/temporal_florence2/data/iframes -name "*.jpg" | wc -l)
    echo "  Total frames: $frame_count"
else
    echo "✗ I-frames directory not found!"
    echo "  Please ensure temporal_florence2 data is extracted"
fi

if [ -f "/home/XINGDI/temporal_florence2/data/metadata/duke_labels_full.csv" ]; then
    echo "✓ Metadata file found"
else
    echo "✗ Metadata file not found!"
fi

if [ -f "/home/XINGDI/temporal_florence2/data/qa_pairs/temporal_qa.json" ]; then
    echo "✓ QA pairs file found"
    qa_count=$(python3 -c "import json; print(len(json.load(open('/home/XINGDI/temporal_florence2/data/qa_pairs/temporal_qa.json'))))")
    echo "  Total QA pairs: $qa_count"
else
    echo "✗ QA pairs file not found!"
fi

# Check GPU availability
echo ""
echo "Checking GPU availability..."
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "To start training, run:"
echo "  screen -S lvgpt_training"
echo "  python3 train_temporal_lvgpt.py"
echo ""
