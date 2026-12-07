#!/bin/bash
# setup_worker.sh IP — the suite's small worker (add-affected-test-selection design.md D5): the pinned tree ($SP/pin: git
# archive of the commit, LFS content only for the inputs of the files to play, pointers for the rest) and .git without
# LFS objects to /srv/research/tokenomics on the worker; prove the tree byte-equal, install from the shared lock (git-lfs's
# clean filter configured), prove again.
set -u
IP=$1
C=__RUN_COMMIT8__
SP=${SP:?}
W=/srv/research/tokenomics
SSH="ssh -i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15"
R="root@$IP"
$SSH $R 'uname -m' </dev/null | grep -qx x86_64 || { echo "not x86"; exit 8; }
t0=$(date +%s)
rsync -a --delete --exclude /.venv/ --exclude /runs/ --exclude /.git/ --exclude /tokenomics/tokenomics.egg-info/ -e "$SSH" $SP/pin/ $R:$W/ || exit 9
# a git operation on the VM can drop a temporary object directory while this copies (T3's checkpoints write
# .git/objects/tmp_objdir-*): those are excluded, and rsync's 24 (a source file vanished) is not a failure (DIAGNOSTICS 60)
rsync -a --delete --exclude /lfs/ --exclude 'objects/tmp_objdir*' -e "$SSH" /srv/research/tokenomics/.git/ $R:$W/.git/
rc=$?; [ $rc = 0 ] || [ $rc = 24 ] || exit 9
echo "synced in $(( $(date +%s) - t0 )) s"
$SSH $R "git config --global --add safe.directory $W" </dev/null
# the synced .git carries the VM's later HEAD and index: both are set to the pinned commit (the selector reads blob ids
# from the index; a commit on the VM between the pin and this sync made worker_check refuse, DIAGNOSTICS 57)
$SSH $R "cd $W && git update-ref --no-deref HEAD __RUN_COMMIT__ && git read-tree __RUN_COMMIT__" </dev/null || exit 8
MAN="cd $W && find . -type f -not -path './.git/*' -not -path './.venv/*' -not -path './runs/*' -not -path './tokenomics/tokenomics.egg-info/*' | LC_ALL=C sort | xargs -d '\n' sha256sum"
$SSH $R "$MAN" </dev/null > $SP/manifest.worker.pre; cmp -s $SP/manifest $SP/manifest.worker.pre || { echo "manifest differs pre-install"; diff $SP/manifest $SP/manifest.worker.pre | head; exit 8; }
echo "tree equal pre-install ($(wc -l < $SP/manifest) files)"
$SSH $R "cd $W && git rev-parse --short=8 HEAD | grep -qx $C" </dev/null || { echo "HEAD is not $C"; exit 8; }
$SSH $R "git lfs version && git -C $W config --get filter.lfs.clean" </dev/null || { echo "git-lfs missing"; exit 8; }
$SSH $R "cd $W && export PATH=/usr/local/bin:\$PATH && rm -rf .venv && bash scripts/env/install.sh $W/.venv > /var/log/install.log 2>&1 && cd tokenomics && ../.venv/bin/python -c 'import duckdb; c=duckdb.connect(); c.execute(\"INSTALL httpfs\"); c.execute(\"INSTALL aws\"); print(\"duckdb\", duckdb.__version__, \"httpfs+aws installed\")'" </dev/null || { echo install failed; exit 9; }
$SSH $R "$MAN" </dev/null > $SP/manifest.worker.post; cmp -s $SP/manifest $SP/manifest.worker.post || { echo "manifest differs post-install"; diff $SP/manifest $SP/manifest.worker.post | head; exit 8; }
echo "tree equal post-install"
$SSH $R "$W/.venv/bin/python -c 'import torch,numpy,scipy,duckdb,pytest,sys,platform;print(platform.machine(),sys.version.split()[0],torch.__version__,numpy.__version__,scipy.__version__,duckdb.__version__,pytest.__version__)'; nproc; free -g | head -2" </dev/null
echo SETUP_OK
