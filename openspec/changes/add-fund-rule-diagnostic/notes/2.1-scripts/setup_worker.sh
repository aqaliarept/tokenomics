#!/bin/bash
# setup_worker.sh IP — sync pinned tree + staging, prove byte-equal, install, prove again. Exits nonzero on any problem.
# Adapted from add-supply-cause-by-ttl 2.1 for add-fund-rule-diagnostic 2.1 (m6_fund staging, v33 + v32 hashes).
set -u
IP=$1
SP=/var/tmp/fund21
SSH="ssh -i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15"
R="root@$IP"
$SSH $R 'uname -m' </dev/null | grep -qx x86_64 || { echo "not x86"; exit 8; }
rsync -a --delete --exclude tokenomics.egg-info/ --exclude _pod_ckpts/ -e "$SSH" $SP/pin/tokenomics/ $R:/opt/tokenomics/tokenomics/ || exit 9
$SSH $R "mkdir -p /opt/tokenomics/tokenomics/_pod_ckpts" </dev/null; rsync -a -e "$SSH" /srv/research/tokenomics/tokenomics/_pod_ckpts/m6_fund/ $R:/opt/tokenomics/tokenomics/_pod_ckpts/m6_fund/ || exit 9
MAN='cd /opt/tokenomics/tokenomics && find . -type f -not -path "./tokenomics.egg-info/*" -not -path "./_pod_ckpts/*" | LC_ALL=C sort | xargs sha256sum'
$SSH $R "$MAN" </dev/null > $SP/manifest.worker.pre; cmp -s $SP/manifest $SP/manifest.worker.pre || { echo "manifest differs pre-install"; diff $SP/manifest $SP/manifest.worker.pre | head; exit 8; }
echo "manifest equal pre-install ($(wc -l < $SP/manifest) files)"
$SSH $R 'cd /opt/tokenomics/tokenomics && sha256sum tokenomics/train/registry/m6_prereg_v33.json tokenomics/train/registry/m6_prereg_v32.json _pod_ckpts/m6_fund/models.pt _pod_ckpts/m6_fund/start_models.pt _pod_ckpts/m6_fund/exp0139/*' </dev/null > $SP/hashes.worker
for h in 41449012793bf39f27767f096089d022d41a3aa928250dec8363843c461d15b8 ce8e9bbf8d167c0c118ae091f10591536bfcb2589d7608517277243266d504b6 c62a3ce88befa54754cfe7407aebd0c2b3b12209ec7208d33fa9cf2674cbb2d8 697d94c08321fffe08cb6a44bfeaba14988da21821cbed502ec78d54fb528d2c 93413026657723cbc72d94ea7801b0bc9c7e095220ef022026ad561be08f9c2e a898dd354ae8c69b715ede95d2d4db9df3f0e4960e67f6875954ae67b388eafe 6ed85782b062c1046d3260a8d17d998ed6fd120aad36381f954f3391d52458b4; do grep -q "^$h " $SP/hashes.worker || { echo "hash missing $h"; exit 8; }; done
echo "hashes ok (v33, v32, 2 checkpoints, 3 EXP-0139 inputs)"
$SSH $R 'cd /opt/tokenomics/tokenomics && export PATH=/usr/local/bin:$PATH && uv pip install --python ../.venv/bin/python -e ".[train,lp]" > /var/log/install.log 2>&1' </dev/null || { echo install failed; exit 9; }
$SSH $R "$MAN" </dev/null > $SP/manifest.worker.post; cmp -s $SP/manifest $SP/manifest.worker.post || { echo "manifest differs post-install"; exit 8; }
echo "manifest equal post-install"
$SSH $R '/opt/tokenomics/.venv/bin/python -c "import torch,numpy,scipy,sys,platform;print(platform.machine(),sys.version.split()[0],torch.__version__,numpy.__version__,scipy.__version__)"; nproc; lscpu | grep "Model name"' </dev/null
echo SETUP_OK
