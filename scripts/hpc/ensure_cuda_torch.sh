#!/bin/bash
set -euo pipefail

# Some login nodes do not expose GPUs, so the important signal here is
# whether the installed PyTorch build includes CUDA support at all. Inside a
# scheduled GPU job, the script also verifies that CUDA becomes available.

PYTHON_BIN="${PYTHON_BIN:-python}"
TORCH_VERSION="${TORCH_VERSION:-2.10.0}"
CUDA_FLAVOR="${CUDA_FLAVOR:-cu126}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/${CUDA_FLAVOR}}"
TRITON_VERSION="${TRITON_VERSION:-3.6.0}"
REQUIRE_CUDA_AVAILABLE="${REQUIRE_CUDA_AVAILABLE:-0}"

check_torch_cuda_build() {
  "${PYTHON_BIN}" - <<'PY'
import sys

try:
    import torch
except Exception:
    print("TORCH_STATUS missing")
    sys.exit(1)

print(f"TORCH_STATUS version={torch.__version__} cuda_build={getattr(torch.version, 'cuda', None)} cuda_available={torch.cuda.is_available()}")

if getattr(torch.version, "cuda", None) is None:
    sys.exit(2)

require_available = False
try:
    import os
    require_available = os.environ.get("REQUIRE_CUDA_AVAILABLE", "0") == "1"
except Exception:
    require_available = False

if require_available and not torch.cuda.is_available():
    sys.exit(3)
PY
}

if check_torch_cuda_build; then
  exit 0
fi

echo "Installing CUDA-enabled torch ${TORCH_VERSION} (${CUDA_FLAVOR}) into the active environment..."
"${PYTHON_BIN}" -m pip uninstall -y torch triton >/dev/null 2>&1 || true
"${PYTHON_BIN}" -m pip install --no-cache-dir --force-reinstall --index-url "${TORCH_INDEX_URL}" "torch==${TORCH_VERSION}"
"${PYTHON_BIN}" -m pip install --no-cache-dir --force-reinstall "triton==${TRITON_VERSION}"

check_torch_cuda_build
