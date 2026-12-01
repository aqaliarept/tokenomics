#!/bin/bash
# setup_worker.sh IP — add-gate-v3 16.3 (from 16.2; the venv from the lock): the pinned tree
# (git archive of the run commit with LFS content, /var/tmp/tb21/pin) and .git without LFS objects to
# /srv/research/tokenomics on the worker; prove the tree byte-equal, install the extras, prove again.
set -u
IP=$1
C=__RUN_COMMIT8__
SP=/var/tmp/gv163
W=/srv/research/tokenomics
SSH="ssh -i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15"
R="root@$IP"
$SSH $R 'uname -m' </dev/null | grep -qx x86_64 || { echo "not x86"; exit 8; }
t0=$(date +%s)
rsync -a --delete --exclude /.venv/ --exclude /runs/ --exclude /.git/ --exclude /tokenomics/tokenomics.egg-info/ -e "$SSH" $SP/pin/ $R:$W/ || exit 9
rsync -a --delete --exclude /lfs/ -e "$SSH" /srv/research/tokenomics/.git/ $R:$W/.git/ || exit 9
echo "synced in $(( $(date +%s) - t0 )) s"
$SSH $R "git config --global --add safe.directory $W" </dev/null
$SSH $R "cd $W && git update-ref --no-deref HEAD __RUN_COMMIT__" </dev/null  # the synced .git carries the VM's later HEAD
MAN="cd $W && find . -type f -not -path './.git/*' -not -path './.venv/*' -not -path './runs/*' -not -path './tokenomics/tokenomics.egg-info/*' | LC_ALL=C sort | xargs -d '\n' sha256sum"
$SSH $R "$MAN" </dev/null > $SP/manifest.worker.pre; cmp -s $SP/manifest $SP/manifest.worker.pre || { echo "manifest differs pre-install"; diff $SP/manifest $SP/manifest.worker.pre | head; exit 8; }
echo "tree equal pre-install ($(wc -l < $SP/manifest) files)"
$SSH $R "cd $W && git rev-parse HEAD && git rev-parse --short=8 HEAD | grep -qx $C && git cat-file -e da4ed46e && echo history-ok" </dev/null | tr '\n' ' '; echo
HC="cd $W && sha256sum openspec/changes/add-gate-v3/drafts/roster_v3_draft.json experiments/EXP-0153-gate-v3-prescreen-r10/artifacts/worlds_v3_draft.json experiments/EXP-0154-gate-v3-screen/inputs/wave2_extra_0.99.json"
$SSH $R "$HC" </dev/null > $SP/hashes.worker
for h in f74b310a46a18add9e4296b3cc0202796bd644eeae9800659d30a119bd1439d6 289ede5c8b38cb7c0d0d79497bfc5237f20ed46307b9e9a0cd01dc7d71dad092 386bc1c42e7be2239f78267304d47fbbdc61aa51642056b3d70667e4af373c99; do grep -q "^$h " $SP/hashes.worker || { echo "hash missing $h"; exit 8; }; done
echo "hashes ok (121-member roster draft, EXP-0153 v3 draft, the 0.99 list)"
$SSH $R "cd $W && export PATH=/usr/local/bin:\$PATH && rm -rf .venv && bash scripts/env/install.sh $W/.venv > /var/log/install.log 2>&1 && cd tokenomics && ../.venv/bin/python -c 'import duckdb; c=duckdb.connect(); c.execute(\"INSTALL httpfs\"); c.execute(\"INSTALL aws\"); print(\"duckdb\", duckdb.__version__, \"httpfs+aws installed\")'" </dev/null || { echo install failed; exit 9; }
$SSH $R "$MAN" </dev/null > $SP/manifest.worker.post; cmp -s $SP/manifest $SP/manifest.worker.post || { echo "manifest differs post-install"; diff $SP/manifest $SP/manifest.worker.post | head; exit 8; }
echo "tree equal post-install"
$SSH $R "$W/.venv/bin/python -c 'import torch,numpy,scipy,duckdb,pytest,sys,platform;print(platform.machine(),sys.version.split()[0],torch.__version__,numpy.__version__,scipy.__version__,duckdb.__version__,pytest.__version__)'; nproc; free -g | head -2" </dev/null
echo SETUP_OK
