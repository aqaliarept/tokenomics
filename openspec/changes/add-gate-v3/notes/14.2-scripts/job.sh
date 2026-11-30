#!/bin/bash
# job.sh — add-gate-v3 14.2 on the worker, detached: the full suite (suite.sh, N = nproc file sets), its logs copied to
# RDIR/suite/, then the timing probe under the registry's rule on every development gate world x the class set, one job
# per vCPU, into RDIR/timing_screen_v3_spend_cutoff.jsonl. Last act: RDIR/job.exit (JSON: exit_code, suite / probe
# return codes, stamps). Sequential, so the probe times a quiet box.
RDIR=/srv/research/tokenomics/runs/gv14
W=/srv/research/tokenomics
mkdir -p $RDIR/suite; rm -f $RDIR/job.exit
N=$(nproc)
echo "SUITE_START $(date -u +%FT%TZ) $(date +%s)" > $RDIR/stamps
bash /root/gv14/suite.sh $N
cp /var/log/suite/* $RDIR/suite/
src=$(cat /var/log/suite/rc.* | grep -vc ' rc=0$')
echo "SUITE_END $(date -u +%FT%TZ) $(date +%s) files_nonzero=$src" >> $RDIR/stamps
echo "PROBE_START $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps
cd $W/tokenomics
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../.venv/bin/python -u \
  ../openspec/changes/add-gate-v3/probes/timing_screen_v3.py --worlds gate --members classes --workers $N \
  --guard-load 100000 --guard-mem-mb 0 --out $RDIR/timing_screen_v3_spend_cutoff.jsonl > $RDIR/probe.log 2>&1
prc=$?
echo "PROBE_END $(date -u +%FT%TZ) $(date +%s) rc=$prc" >> $RDIR/stamps
code=$(( src == 0 && prc == 0 ? 0 : 1 ))
python3 - "$RDIR" "$code" "$src" "$prc" <<'PY'
import json, os, socket, sys, time
d, code, src, prc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
tmp = os.path.join(d, "job.exit.tmp")
json.dump({"exit_code": code, "suite_files_nonzero": src, "probe_rc": prc, "host": socket.gethostname(),
           "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(tmp, "w"))
os.replace(tmp, os.path.join(d, "job.exit"))
PY
