#!/bin/bash
# Rebuild tokenomics/requirements.lock: the project's dependencies with every extra (dev, train, events, lp), torch
# from the CPU index (tokenomics/constraints.txt), Python 3.12, linux x86_64. The VM and every worker install from it
# (scripts/env/install.sh); the suite selector reads it as the environment (scripts/suite/suite.py).
set -eu
cd "$(dirname "$0")/../../tokenomics"
uv pip compile pyproject.toml --extra dev --extra train --extra events --extra lp --python-version 3.12 \
  --python-platform x86_64-unknown-linux-gnu --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  --constraint constraints.txt --annotation-style line --custom-compile-command "scripts/env/lock.sh" -o requirements.lock
