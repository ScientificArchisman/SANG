#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source "$HOME/miniconda3/etc/profile.d/conda.sh"

DITTO=third_party/ditto-talkinghead
if [ ! -d "$DITTO/.git" ]; then
    git clone --depth 1 https://github.com/antgroup/ditto-talkinghead "$DITTO"
fi
echo "ditto commit: $(git -C "$DITTO" rev-parse --short HEAD)"

conda env list | grep -qE "^ditto\s" || conda create -y -n ditto -c conda-forge --override-channels python=3.10 pip libegl libgles libglvnd
conda activate ditto
pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu121
pip install librosa tqdm filetype imageio imageio-ffmpeg opencv-python-headless scikit-image cython colored \
            einops mediapipe "numpy<2.1" onnxruntime-gpu "huggingface_hub[cli]"
pip uninstall -y opencv-contrib-python opencv-python || true
pip install --force-reinstall --no-deps opencv-python-headless

python - "$DITTO/checkpoints" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download("digital-avatar/ditto-talkinghead", allow_patterns=["ditto_pytorch/*", "ditto_cfg/*"],
                  local_dir=sys.argv[1])
EOF
ls "$DITTO/checkpoints/ditto_pytorch/models" "$DITTO/checkpoints/ditto_cfg"
LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" python -c "
import torch, onnxruntime, librosa, cv2, einops, numpy, mediapipe
from mediapipe.tasks.python import vision, BaseOptions
print('torch', torch.__version__, '| ort', onnxruntime.__version__, '| mediapipe', mediapipe.__version__,
      '| cv2', cv2.__version__, '| numpy', numpy.__version__)"
echo "ditto install ok (test it on a GPU node with scripts/eval/ditto_hdtf.py)"
