#!/bin/bash
# setup_worker.sh IP — add-gate-v3 14.2 (from add-ttl-under-budget-first 2.1): the pinned tree
# (git archive of the run commit with LFS content, /var/tmp/tb21/pin) and .git without LFS objects to
# /srv/research/tokenomics on the worker; prove the tree byte-equal, install the extras, prove again.
set -u
IP=$1
C=08e9d1e5
SP=/var/tmp/gv14
W=/srv/research/tokenomics
SSH="ssh -i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15"
R="root@$IP"
$SSH $R 'uname -m' </dev/null | grep -qx x86_64 || { echo "not x86"; exit 8; }
t0=$(date +%s)
rsync -a --delete --exclude /.venv/ --exclude /runs/ --exclude /.git/ --exclude /tokenomics/tokenomics.egg-info/ -e "$SSH" $SP/pin/ $R:$W/ || exit 9
rsync -a --delete --exclude /lfs/ -e "$SSH" /srv/research/tokenomics/.git/ $R:$W/.git/ || exit 9
echo "synced in $(( $(date +%s) - t0 )) s"
$SSH $R "git config --global --add safe.directory $W" </dev/null
$SSH $R "cd $W && git update-ref --no-deref HEAD 08e9d1e57586af976515f70c21884dabc46e592b" </dev/null  # the synced .git carries the VM's later HEAD
MAN="cd $W && find . -type f -not -path './.git/*' -not -path './.venv/*' -not -path './runs/*' -not -path './tokenomics/tokenomics.egg-info/*' | LC_ALL=C sort | xargs -d '\n' sha256sum"
$SSH $R "$MAN" </dev/null > $SP/manifest.worker.pre; cmp -s $SP/manifest $SP/manifest.worker.pre || { echo "manifest differs pre-install"; diff $SP/manifest $SP/manifest.worker.pre | head; exit 8; }
echo "tree equal pre-install ($(wc -l < $SP/manifest) files)"
$SSH $R "cd $W && git rev-parse HEAD && git rev-parse --short=8 HEAD | grep -qx $C && git cat-file -e da4ed46e && echo history-ok" </dev/null | tr '\n' ' '; echo
HC="cd $W && sha256sum openspec/changes/add-gate-v3/drafts/worlds_v3_draft.json openspec/changes/add-gate-v3/drafts/roster_v3_draft.json openspec/changes/add-gate-v3/drafts/roster_v3_pilot_ep.json experiments/EXP-0047-registry-v2-calibration/episodes.csv"
$SSH $R "$HC" </dev/null > $SP/hashes.worker
for h in 88be45f9fe397f8e3d96569de64304b80e8c98bd882aa270e29eb18daec2654f d8542e7a89d483bff0795b10d9d80a163e98b13dc11121a7f0e989451e97b158 d517c95fa24f5e83229e75ba9fe5de0f17aec1a3755319d929dfd40dcbaa7f25 7036cf295d7b84dcda6e56d592fb717cade0f0ee5cd3f937d979315e7eee6bac; do grep -q "^$h " $SP/hashes.worker || { echo "hash missing $h"; exit 8; }; done
echo "hashes ok (v3 world + roster + pilot drafts, EXP-0047 episodes.csv)"
$SSH $R "cd $W/tokenomics && export PATH=/usr/local/bin:\$PATH && uv pip install --python ../.venv/bin/python -e '.[dev,train,events,lp]' > /var/log/install.log 2>&1 && ../.venv/bin/python -c 'import duckdb; c=duckdb.connect(); c.execute(\"INSTALL httpfs\"); c.execute(\"INSTALL aws\"); print(\"duckdb\", duckdb.__version__, \"httpfs+aws installed\")'" </dev/null || { echo install failed; exit 9; }
$SSH $R "$MAN" </dev/null > $SP/manifest.worker.post; cmp -s $SP/manifest $SP/manifest.worker.post || { echo "manifest differs post-install"; diff $SP/manifest $SP/manifest.worker.post | head; exit 8; }
echo "tree equal post-install"
$SSH $R "$W/.venv/bin/python -c 'import torch,numpy,scipy,duckdb,pytest,sys,platform;print(platform.machine(),sys.version.split()[0],torch.__version__,numpy.__version__,scipy.__version__,duckdb.__version__,pytest.__version__)'; nproc; free -g | head -2" </dev/null
echo SETUP_OK
