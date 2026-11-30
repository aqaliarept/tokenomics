#!/bin/bash
# setup_worker.sh IP — add-partial-delivery 2.1 (from add-ttl-under-budget-first 2.1): the pinned tree
# (git archive of the run commit with LFS content, /var/tmp/tb21/pin) and .git without LFS objects to
# /srv/research/tokenomics on the worker; prove the tree byte-equal, install the extras, prove again.
set -u
IP=$1
C=d0de9f0c
SP=/var/tmp/pd21
W=/srv/research/tokenomics
SSH="ssh -i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15"
R="root@$IP"
$SSH $R 'uname -m' </dev/null | grep -qx x86_64 || { echo "not x86"; exit 8; }
t0=$(date +%s)
rsync -a --delete --exclude /.venv/ --exclude /runs/ --exclude /.git/ --exclude /tokenomics/tokenomics.egg-info/ -e "$SSH" $SP/pin/ $R:$W/ || exit 9
rsync -a --delete --exclude /lfs/ -e "$SSH" /srv/research/tokenomics/.git/ $R:$W/.git/ || exit 9
echo "synced in $(( $(date +%s) - t0 )) s"
$SSH $R "git config --global --add safe.directory $W" </dev/null
$SSH $R "cd $W && git update-ref --no-deref HEAD d0de9f0c3589e26b852d4718b59368c56bbd11a2" </dev/null  # the synced .git carries the VM's later HEAD
MAN="cd $W && find . -type f -not -path './.git/*' -not -path './.venv/*' -not -path './runs/*' -not -path './tokenomics/tokenomics.egg-info/*' | LC_ALL=C sort | xargs -d '\n' sha256sum"
$SSH $R "$MAN" </dev/null > $SP/manifest.worker.pre; cmp -s $SP/manifest $SP/manifest.worker.pre || { echo "manifest differs pre-install"; diff $SP/manifest $SP/manifest.worker.pre | head; exit 8; }
echo "tree equal pre-install ($(wc -l < $SP/manifest) files)"
$SSH $R "cd $W && git rev-parse HEAD && git rev-parse --short=8 HEAD | grep -qx $C && git cat-file -e da4ed46e && echo history-ok" </dev/null | tr '\n' ' '; echo
HC="cd $W && sha256sum tokenomics/tokenomics/train/registry/m6_prereg_v38.json experiments/EXP-0144-m6-fund-budget-first/artifacts/run/selection.json experiments/EXP-0144-m6-fund-budget-first/artifacts/run/selection_lock.json experiments/EXP-0146-m6-ttl-budget-first/artifacts/run/episode_rows.jsonl experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt experiments/EXP-0110-m6-stage0/artifacts/start_models.pt"
$SSH $R "$HC" </dev/null > $SP/hashes.worker
for h in c5eeb4a46d2f968115deceb6224ab5f191c7c6722a47960d3c50646cbda7584f a898dd354ae8c69b715ede95d2d4db9df3f0e4960e67f6875954ae67b388eafe 6ed85782b062c1046d3260a8d17d998ed6fd120aad36381f954f3391d52458b4 31f3475cedb83ad353bda7a0ddd66b965e6cfb8fa1b7522dcf255545e739a5e8 c62a3ce88befa54754cfe7407aebd0c2b3b12209ec7208d33fa9cf2674cbb2d8 697d94c08321fffe08cb6a44bfeaba14988da21821cbed502ec78d54fb528d2c; do grep -q "^$h " $SP/hashes.worker || { echo "hash missing $h"; exit 8; }; done
echo "hashes ok (v38, EXP-0139 selection + lock via EXP-0144, EXP-0146 rows, 2 checkpoints)"
$SSH $R "cd $W/tokenomics && export PATH=/usr/local/bin:\$PATH && uv pip install --python ../.venv/bin/python -e '.[dev,train,events,lp]' > /var/log/install.log 2>&1 && ../.venv/bin/python -c 'import duckdb; c=duckdb.connect(); c.execute(\"INSTALL httpfs\"); c.execute(\"INSTALL aws\"); print(\"duckdb\", duckdb.__version__, \"httpfs+aws installed\")'" </dev/null || { echo install failed; exit 9; }
$SSH $R "$MAN" </dev/null > $SP/manifest.worker.post; cmp -s $SP/manifest $SP/manifest.worker.post || { echo "manifest differs post-install"; diff $SP/manifest $SP/manifest.worker.post | head; exit 8; }
echo "tree equal post-install"
$SSH $R "$W/.venv/bin/python -c 'import torch,numpy,scipy,duckdb,pytest,sys,platform;print(platform.machine(),sys.version.split()[0],torch.__version__,numpy.__version__,scipy.__version__,duckdb.__version__,pytest.__version__)'; nproc; free -g | head -2" </dev/null
echo SETUP_OK
