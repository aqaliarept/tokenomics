#!/bin/bash
# install.sh VENV — create VENV (relocatable, Python 3.12) and install tokenomics/requirements.lock exactly, then the
# package itself editable without dependencies. The VM and every worker use this (one lock for both).
set -eu
VENV=$1
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
uv venv --relocatable --python 3.12 "$VENV"
uv pip install --python "$VENV/bin/python" --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  -r "$ROOT/tokenomics/requirements.lock"
uv pip install --python "$VENV/bin/python" --no-deps -e "$ROOT/tokenomics"
"$VENV/bin/python" -c "import torch, numpy, scipy, duckdb, pettingzoo, pytest; print('torch', torch.__version__, 'numpy', numpy.__version__)"
