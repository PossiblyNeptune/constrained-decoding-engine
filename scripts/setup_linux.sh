#!/usr/bin/env bash
# Setup for Linux / WSL. Creates .venv-linux (never touches a Windows .venv).
#   bash scripts/setup_linux.sh              core + test dependencies
#   bash scripts/setup_linux.sh --with-llm   also CPU torch, transformers, tokenizers
set -euo pipefail
cd "$(dirname "$0")/.."

command -v python3 >/dev/null || { echo "python3 not found"; exit 1; }
command -v g++ >/dev/null || command -v clang++ >/dev/null || { echo "no C++ compiler (sudo apt install build-essential)"; exit 1; }

[ -d .venv-linux ] || python3 -m venv .venv-linux
. .venv-linux/bin/activate
pip install -U pip
pip install cmake ninja pybind11 scikit-build-core numpy pytest regex jsonschema
if [ "${1:-}" = "--with-llm" ]; then
  # CPU-only torch: the default Linux wheel pulls several GB of CUDA libraries.
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install transformers tokenizers huggingface_hub
fi
pip install .
pytest -q
python examples/toy_demo.py
echo "Setup complete. Activate with: source .venv-linux/bin/activate"
