#!/bin/bash
# SurgicalGPT Environment Setup and Check Script
# Run this script first to verify your environment is ready

echo "=========================================="
echo "SurgicalGPT Environment Check"
echo "=========================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check Python version
echo "1. Checking Python version..."
python_version=$(python --version 2>&1 | awk '{print $2}')
echo "   Python version: $python_version"
if command -v python &> /dev/null; then
    echo -e "   ${GREEN}✓${NC} Python found"
else
    echo -e "   ${RED}✗${NC} Python not found!"
    exit 1
fi
echo ""

# Check CUDA and PyTorch
echo "2. Checking PyTorch and CUDA..."
python -c "
import torch
print(f'   PyTorch version: {torch.__version__}')
print(f'   CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'   CUDA version: {torch.version.cuda}')
    print(f'   Number of GPUs: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'   GPU {i}: {torch.cuda.get_device_name(i)}')
" 2>&1 | head -10
echo ""

# Check required libraries
echo "3. Checking required libraries..."
libraries=("torch" "torchvision" "transformers" "PIL" "numpy" "pandas" "sklearn" "h5py")
missing=()

for lib in "${libraries[@]}"; do
    if python -c "import $lib" 2>/dev/null; then
        version=$(python -c "import $lib; print(getattr($lib, '__version__', 'unknown'))" 2>/dev/null)
        echo -e "   ${GREEN}✓${NC} $lib (v$version)"
    else
        echo -e "   ${RED}✗${NC} $lib"
        missing+=("$lib")
    fi
done
echo ""

# Report missing libraries
if [ ${#missing[@]} -gt 0 ]; then
    echo -e "${YELLOW}⚠ Missing libraries detected!${NC}"
    echo "   Please install them using:"
    echo "   pip install torch torchvision transformers pillow numpy pandas scikit-learn h5py --user"
    echo ""
fi

# Check project structure
echo "4. Checking project structure..."
PROJECT_ROOT="/mnt/markwen/SurgicalGPT"

# Check if we're in the right directory
if [ "$PWD" != "$PROJECT_ROOT" ]; then
    echo -e "   ${YELLOW}⚠${NC} Not in project root directory"
    echo "   Current directory: $PWD"
    echo "   Expected: $PROJECT_ROOT"
    echo ""
    read -p "   Do you want to create the project directory? (y/n) " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        mkdir -p "$PROJECT_ROOT"
        echo -e "   ${GREEN}✓${NC} Directory created: $PROJECT_ROOT"
        cd "$PROJECT_ROOT" || exit
    fi
fi
echo ""

# Create directory structure
echo "5. Creating project directories..."
dirs=("models" "dataloaders" "dataset" "checkpoints" "dataset/EndoVis-18-VQA" "dataset/Cholec80-VQA" "dataset/PSI-AVA-VQA")

for dir in "${dirs[@]}"; do
    if [ ! -d "$dir" ]; then
        mkdir -p "$dir"
        echo -e "   ${GREEN}✓${NC} Created: $dir"
    else
        echo -e "   ${GREEN}✓${NC} Exists: $dir"
    fi
done
echo ""

# Check for key files
echo "6. Checking for key files..."
key_files=(
    "models/EFGPT2Classification.py"
    "dataloaders/dataloaderGPT2Classification.py"
    "train.py"
    "Evaluation.py"
    "utils.py"
)

missing_files=()
for file in "${key_files[@]}"; do
    if [ -f "$file" ]; then
        echo -e "   ${GREEN}✓${NC} $file"
    else
        echo -e "   ${RED}✗${NC} $file"
        missing_files+=("$file")
    fi
done
echo ""

if [ ${#missing_files[@]} -gt 0 ]; then
    echo -e "${YELLOW}⚠ Missing code files detected!${NC}"
    echo "   Please copy the code files to the appropriate directories."
    echo ""
fi

# Check for datasets
echo "7. Checking for datasets..."
datasets=(
    "dataset/EndoVis-18-VQA/seq_1"
    "dataset/Cholec80-VQA/cropped_image"
)

for dataset in "${datasets[@]}"; do
    if [ -d "$dataset" ]; then
        echo -e "   ${GREEN}✓${NC} $dataset"
    else
        echo -e "   ${RED}✗${NC} $dataset"
    fi
done
echo ""

# GPU check
echo "8. Checking GPU availability..."
if command -v nvidia-smi &> /dev/null; then
    echo "   GPU Information:"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits | awk -F', ' '{printf "   - %s: %.1f GB total, %.1f GB free\n", $1, $2/1024, $3/1024}'
    echo ""
else
    echo -e "   ${RED}✗${NC} nvidia-smi not found (GPU may not be available)"
    echo ""
fi

# Summary
echo "=========================================="
echo "Environment Check Summary"
echo "=========================================="

if [ ${#missing[@]} -eq 0 ] && [ ${#missing_files[@]} -eq 0 ]; then
    echo -e "${GREEN}✓ Environment is ready!${NC}"
    echo ""
    echo "Next steps:"
    echo "  1. Ensure datasets are downloaded and extracted"
    echo "  2. Open the Jupyter notebook: SurgicalGPT_Reproduction_Guide.ipynb"
    echo "  3. Run cells sequentially"
    echo ""
else
    echo -e "${YELLOW}⚠ Some setup steps required${NC}"
    echo ""
    if [ ${#missing[@]} -gt 0 ]; then
        echo "Missing Python libraries:"
        for lib in "${missing[@]}"; do
            echo "  - $lib"
        done
        echo ""
    fi
    if [ ${#missing_files[@]} -gt 0 ]; then
        echo "Missing code files:"
        for file in "${missing_files[@]}"; do
            echo "  - $file"
        done
        echo ""
    fi
fi

echo "=========================================="
echo ""
echo "For detailed instructions, see: REPRODUCTION_GUIDE.md"
echo ""
