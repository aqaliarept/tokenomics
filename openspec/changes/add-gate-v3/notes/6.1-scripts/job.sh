#!/bin/bash
# job.sh — add-gate-v3 6.1 pilot on the worker, detached:
#  1. the full suite (N = nproc file sets); stop unless the counts are the expected ones;
#  2. the pilot: dry-run screen of roster_v3_pilot_ep.json on every development gate world of worlds_v3_draft.json
#     (spend_cutoff + by_part, TTL 2), --reserves none, no filters, one job per vCPU; killed at the pilot stop
#     (18.86 vCPU-h from its start = 18.86 x 3600 / N s of wall; sizing.md "Pilot re-estimated with the R8 members");
#  3. the no-rules replay check (norules_check.py): a handful of v2-world jobs under no world rule against EXP-0047 / 0048.
# Last act: RDIR/job.exit (JSON: exit_code, step, screen_rc).
RDIR=/srv/research/tokenomics/runs/pilot_v3
W=/srv/research/tokenomics
C=34e67874232106ce38f2419cf6241de298ecf818
WANT="3776 4 1"
STOP_VCPUH=18.86
mkdir -p $RDIR/suite; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
finish(){ python3 -c "import json,os,socket,time,sys; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'screen_rc': '${SRC:-}', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
stamp SUITE_START
bash /root/gvp1/suite.sh $N
cp /var/log/suite/* $RDIR/suite/
python3 /root/gvp1/suite_counts.py $RDIR/suite > $RDIR/suite_counts.txt
stamp SUITE_END
python3 - $RDIR/suite_counts.txt $WANT <<'PY' || finish 4 suite
import ast, sys
lines = open(sys.argv[1]).read().splitlines(); t = ast.literal_eval(lines[0])
ok = (t["passed"], t["skipped"], t["deselected"]) == tuple(int(x) for x in sys.argv[2:5]) and not (t["failed"] or t["error"] or t["errors"]) and not any(l.startswith("BAD") for l in lines)
sys.exit(0 if ok else 1)
PY
cd $W/tokenomics
LIMIT=$(python3 -c "print(int($STOP_VCPUH * 3600 / $N))")
echo "pilot wall limit $LIMIT s on $N vCPU (stop $STOP_VCPUH vCPU-h)" >> $RDIR/stamps
stamp PILOT_START
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout --signal=TERM --kill-after=60 $LIMIT \
  ../.venv/bin/python -u -m tokenomics.eval.gate --mode screen --dry-run \
    --registry ../openspec/changes/add-gate-v3/drafts/worlds_v3_draft.json \
    --roster ../openspec/changes/add-gate-v3/drafts/roster_v3_pilot_ep.json \
    --reserves none --workers $N --source-commit $C --out-dir $RDIR/screen > $RDIR/pilot.log 2>&1
SRC=$?
stamp "PILOT_END rc=$SRC"
stamp NORULES_START
OMP_NUM_THREADS=1 TOKENOMICS_REPO=$W ../.venv/bin/python -u /root/gvp1/norules_check.py $RDIR/norules --horizon 100 \
  --workers $N > $RDIR/norules.log 2>&1
NRC=$?
stamp "NORULES_END rc=$NRC"
case $SRC in 0|3) ;; 124|137) finish 6 pilot_stop;; *) finish 5 pilot;; esac
[ $NRC = 0 ] || finish 7 norules
finish 0 done
