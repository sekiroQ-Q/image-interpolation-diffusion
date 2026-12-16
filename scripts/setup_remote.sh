#!/usr/bin/env bash
# One-shot setup on a Linux GPU machine (tested layout; needs git, curl, python>=3.10, CUDA driver).
#   git clone <repo> && cd image-interpolation-diffusion && bash scripts/setup_remote.sh
# Re-running is safe: every step skips work that is already done.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}

[ -d .venv ] || $PY -m venv .venv
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install -q -U pip
# CUDA torch: pick the wheel index from the driver's CUDA version; override with TORCH_INDEX.
# (RTX 50-series cards need cu128 or newer.)
cuda=$(nvidia-smi | sed -n 's/.*CUDA [A-Z ]*Version: *\([0-9]*\)\.\([0-9]*\).*/\1\2/p' | head -1)
if   [ "${cuda:-0}" -ge 130 ]; then whl=cu130
elif [ "${cuda:-0}" -ge 128 ]; then whl=cu128
else whl=cu124; fi
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || \
  python -m pip install -q torch torchvision --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/$whl}"
python -m pip install -q -r requirements.txt

bash scripts/download_weights.sh
python scripts/apply_patches.py          # no-op on a clone (code is committed patched); verifies it
[ -s 2307.12560v1.pdf ] || curl -L --fail -o 2307.12560v1.pdf https://arxiv.org/pdf/2307.12560v1
python scripts/extract_paper_pairs.py 2307.12560v1.pdf

python - <<'PY'
import torch
p = torch.cuda.get_device_properties(0)
print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GiB  ->  use --precision fp32 if >= 12 GiB")
PY
# smoke test (~2-5 min): exercises textual inversion, the tree sampler and CLIP ranking
python scripts/run.py configs/pika.yaml --quick
echo "setup OK - next: bash scripts/run_full.sh"
