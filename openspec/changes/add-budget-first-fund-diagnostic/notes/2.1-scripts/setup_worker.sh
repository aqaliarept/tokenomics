#!/bin/bash
# setup_worker.sh IP — sync the pinned repo tree (git archive of the run commit, LFS content) + staging, prove the
# package tree byte-equal, install the train / events / lp / dev extras and DuckDB's httpfs + aws, prove again.
# Adapted from add-fund-rule-diagnostic 2.1 for add-budget-first-fund-diagnostic 2.1 (whole repo, v35 + v33 hashes).
set -u
IP=$1
SP=/var/tmp/bf21
SSH="ssh -i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15"
R="root@$IP"
$SSH $R 'uname -m' </dev/null | grep -qx x86_64 || { echo "not x86"; exit 8; }
t0=$(date +%s)
rsync -a --delete --exclude .venv/ --exclude runs/ --exclude tokenomics/tokenomics.egg-info/ --exclude tokenomics/_pod_ckpts/ -e "$SSH" $SP/pin/ $R:/opt/tokenomics/ || exit 9
$SSH $R "mkdir -p /opt/tokenomics/tokenomics/_pod_ckpts" </dev/null; rsync -a -e "$SSH" /srv/research/tokenomics/tokenomics/_pod_ckpts/m6_fund_budget_first/ $R:/opt/tokenomics/tokenomics/_pod_ckpts/m6_fund_budget_first/ || exit 9
echo "synced in $(( $(date +%s) - t0 )) s"
MAN='cd /opt/tokenomics/tokenomics && find . -type f -not -path "./tokenomics.egg-info/*" -not -path "./_pod_ckpts/*" | LC_ALL=C sort | xargs sha256sum'
$SSH $R "$MAN" </dev/null > $SP/manifest.worker.pre; cmp -s $SP/manifest $SP/manifest.worker.pre || { echo "manifest differs pre-install"; diff $SP/manifest $SP/manifest.worker.pre | head; exit 8; }
echo "manifest equal pre-install ($(wc -l < $SP/manifest) files)"
$SSH $R 'cd /opt/tokenomics/tokenomics && sha256sum tokenomics/train/registry/m6_prereg_v35.json tokenomics/train/registry/m6_prereg_v33.json _pod_ckpts/m6_fund_budget_first/models.pt _pod_ckpts/m6_fund_budget_first/start_models.pt _pod_ckpts/m6_fund_budget_first/exp0143/*' </dev/null > $SP/hashes.worker
for h in f69557c2075b7d4df862aff2bf89e8f5eed91825f7bea86b15241dce18b54afd 41449012793bf39f27767f096089d022d41a3aa928250dec8363843c461d15b8 c62a3ce88befa54754cfe7407aebd0c2b3b12209ec7208d33fa9cf2674cbb2d8 697d94c08321fffe08cb6a44bfeaba14988da21821cbed502ec78d54fb528d2c 406724cb10edea8d748820a56af724255696189dcac640938524ce4f42eb68b8 a898dd354ae8c69b715ede95d2d4db9df3f0e4960e67f6875954ae67b388eafe 6ed85782b062c1046d3260a8d17d998ed6fd120aad36381f954f3391d52458b4; do grep -q "^$h " $SP/hashes.worker || { echo "hash missing $h"; exit 8; }; done
echo "hashes ok (v35, v33, 2 checkpoints, 3 EXP-0143 inputs)"
$SSH $R 'cd /opt/tokenomics/tokenomics && export PATH=/usr/local/bin:$PATH && uv pip install --python ../.venv/bin/python -e ".[dev,train,events,lp]" > /var/log/install.log 2>&1 && ../.venv/bin/python -c "import duckdb; c=duckdb.connect(); c.execute(\"INSTALL httpfs\"); c.execute(\"INSTALL aws\"); print(\"duckdb\", duckdb.__version__, \"httpfs+aws installed\")"' </dev/null || { echo install failed; exit 9; }
$SSH $R "$MAN" </dev/null > $SP/manifest.worker.post; cmp -s $SP/manifest $SP/manifest.worker.post || { echo "manifest differs post-install"; exit 8; }
echo "manifest equal post-install"
$SSH $R '/opt/tokenomics/.venv/bin/python -c "import torch,numpy,scipy,duckdb,pytest,sys,platform;print(platform.machine(),sys.version.split()[0],torch.__version__,numpy.__version__,scipy.__version__,duckdb.__version__,pytest.__version__)"; nproc; free -g | head -2; lscpu | grep "Model name"' </dev/null
echo SETUP_OK
