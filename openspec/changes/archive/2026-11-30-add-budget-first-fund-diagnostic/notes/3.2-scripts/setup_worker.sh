#!/bin/bash
# setup_worker.sh IP — add-budget-first-fund-diagnostic 3.2. The pinned tree (git archive of the run commit with LFS
# content, /var/tmp/cap32/pin) and .git without LFS objects to /srv/research/tokenomics on the worker (the suite's path,
# with history); prove the tree byte-equal, install the extras and DuckDB's httpfs + aws, prove again.
set -u
IP=$1
C=417ecd4076251878b1f40c63b9046dcbc8f47783
SP=/var/tmp/cap32
W=/srv/research/tokenomics
SSH="ssh -i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15"
R="root@$IP"
$SSH $R 'uname -m' </dev/null | grep -qx x86_64 || { echo "not x86"; exit 8; }
t0=$(date +%s)
rsync -a --delete --exclude /.venv/ --exclude /runs/ --exclude /.git/ --exclude /tokenomics/tokenomics.egg-info/ -e "$SSH" $SP/pin/ $R:$W/ || exit 9
rsync -a --delete --exclude /lfs/ -e "$SSH" /srv/research/tokenomics/.git/ $R:$W/.git/ || exit 9
echo "synced in $(( $(date +%s) - t0 )) s"
MAN="cd $W && find . -type f -not -path './.git/*' -not -path './.venv/*' -not -path './runs/*' -not -path './tokenomics/tokenomics.egg-info/*' | LC_ALL=C sort | xargs -d '\n' sha256sum"
$SSH $R "$MAN" </dev/null > $SP/manifest.worker.pre; cmp -s $SP/manifest $SP/manifest.worker.pre || { echo "manifest differs pre-install"; diff $SP/manifest $SP/manifest.worker.pre | head; exit 8; }
echo "tree equal pre-install ($(wc -l < $SP/manifest) files)"
$SSH $R "cd $W && git rev-parse HEAD && git cat-file -e da4ed46e && echo history-ok" </dev/null | tr '\n' ' '; echo
$SSH $R "cd $W/tokenomics && sha256sum tokenomics/train/registry/m6_prereg_v3[3569].json tokenomics/train/registry/m6_prereg_v29.json ../experiments/EXP-0144-m6-fund-budget-first/artifacts/run/{selection.json,selection_lock.json,episode_rows.jsonl,reading.json} ../experiments/EXP-0143-m6-fund-rule/artifacts/run/episode_rows.jsonl" </dev/null > $SP/hashes.worker
for h in 59ae57ca0757bd6743839e8e83d37c971704a08a01b333e010818e7e0e4527bc f69557c2075b7d4df862aff2bf89e8f5eed91825f7bea86b15241dce18b54afd 41449012793bf39f27767f096089d022d41a3aa928250dec8363843c461d15b8 4ac034ba28f7c91277dfe9287b1e87b75dcb658c726ff8cfb03925aa01738cc9 fe84adb3702a77b6b392e7fe6311d162ec1aa8397769b2cdca71d32f318e97ea 406724cb10edea8d748820a56af724255696189dcac640938524ce4f42eb68b8 a898dd354ae8c69b715ede95d2d4db9df3f0e4960e67f6875954ae67b388eafe 6ed85782b062c1046d3260a8d17d998ed6fd120aad36381f954f3391d52458b4; do grep -q "^$h " $SP/hashes.worker || { echo "hash missing $h"; exit 8; }; done
echo "hashes ok (v36, v35, v33, EXP-0144 x4, EXP-0143 rows)"
$SSH $R "cd $W/tokenomics && export PATH=/usr/local/bin:\$PATH && uv pip install --python ../.venv/bin/python -e '.[dev,train,events,lp]' > /var/log/install.log 2>&1 && ../.venv/bin/python -c 'import duckdb; c=duckdb.connect(); c.execute(\"INSTALL httpfs\"); c.execute(\"INSTALL aws\"); print(\"duckdb\", duckdb.__version__, \"httpfs+aws installed\")'" </dev/null || { echo install failed; exit 9; }
$SSH $R "$MAN" </dev/null > $SP/manifest.worker.post; cmp -s $SP/manifest $SP/manifest.worker.post || { echo "manifest differs post-install"; diff $SP/manifest $SP/manifest.worker.post | head; exit 8; }
echo "tree equal post-install"
$SSH $R "$W/.venv/bin/python -c 'import torch,numpy,scipy,duckdb,pytest,sys,platform;print(platform.machine(),sys.version.split()[0],torch.__version__,numpy.__version__,scipy.__version__,duckdb.__version__,pytest.__version__)'; nproc; free -g | head -2; lscpu | grep 'Model name'" </dev/null
echo SETUP_OK
