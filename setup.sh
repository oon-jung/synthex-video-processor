#!/bin/bash
# Vortex Video Processor - SAM3 Backend Setup
# For macOS Apple Silicon (MPS acceleration)

set -e

echo "=== Vortex SAM3 Backend Setup ==="
echo ""

# Check conda
if ! command -v conda &> /dev/null; then
    echo "ERROR: conda not found. Install Miniconda first:"
    echo "  https://docs.anaconda.com/miniconda/"
    exit 1
fi

# Create conda environment
echo "[1/5] Creating conda environment (Python 3.12)..."
conda create -n vortex-sam3 python=3.12 -y
eval "$(conda shell.bash hook)"
conda activate vortex-sam3

# Install PyTorch for macOS Apple Silicon
echo ""
echo "[2/5] Installing PyTorch (Apple Silicon MPS)..."
pip install torch torchvision torchaudio

# Install SAM3_CPU fork
echo ""
echo "[3/5] Installing SAM3_CPU..."
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d "SAM3_CPU" ]; then
    git clone https://github.com/Sompote/SAM3_CPU.git
fi
cd SAM3_CPU && pip install -e . && cd ..

# Install backend dependencies
echo ""
echo "[4/5] Installing backend dependencies..."
pip install -r backend/requirements.txt

# Verify installation
echo ""
echo "[5/5] Verifying installation..."
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'MPS available: {torch.backends.mps.is_available()}')
import fastapi
print(f'FastAPI: {fastapi.__version__}')
import cv2
print(f'OpenCV: {cv2.__version__}')
try:
    import sam2
    print('SAM2/SAM3: installed')
except ImportError:
    try:
        import sam3
        print('SAM3: installed')
    except ImportError:
        print('WARNING: SAM2/SAM3 not found - check installation')
"

echo ""
echo "=== Setup Complete ==="
echo ""
echo "To start the backend:"
echo "  conda activate vortex-sam3"
echo "  cd backend && uvicorn server:app --reload"
echo ""
echo "Then open vortex-video-processor_9.html in your browser."
echo ""
echo "Note: First run will download the SAM2 model (~2.4GB)."
echo "If prompted, run: huggingface-cli login"
