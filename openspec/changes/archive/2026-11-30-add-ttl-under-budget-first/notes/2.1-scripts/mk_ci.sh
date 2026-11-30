#!/bin/bash
# Writes the one-off cloud-init to $1 without echoing the Tailscale key.
set -eu
OUT=$1; NAME=$2
. ~/.config/hworker/tailscale.env
umask 077
cat > "$OUT" <<YAML
#cloud-config
runcmd:
  - curl -fsSL https://tailscale.com/install.sh | sh
  - tailscale up --authkey=${TS_AUTH_KEY} --hostname=${NAME} --accept-dns=false
  - touch /var/lib/cloud/instance/ts-ready
  - bash -c 'set -x; export HOME=/root; curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh; apt-get install -y git >/dev/null 2>&1 || true; mkdir -p /srv/research/tokenomics/runs; cd /srv/research/tokenomics; uv venv --python 3.12 .venv; uv pip install --python .venv/bin/python torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu; touch /var/lib/cloud/instance/env-ready' > /var/log/envbuild.log 2>&1
YAML
