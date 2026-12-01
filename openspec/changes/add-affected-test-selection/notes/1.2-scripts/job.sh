#!/bin/bash
# job.sh — add-affected-test-selection 1.2 on a small x86 worker, detached: the first ledger.
#  1. `suite.py full --workers N` on the pinned tree (the venv from the shared lock): every test file, the ledger
#     written for the files that pass;
#  2. `suite.py check` (exit 0 = the ledger is complete at HEAD on this worker);
#  3. the ledger and both logs copied to RDIR. Last act: RDIR/job.exit.
RDIR=/srv/research/tokenomics/runs/ats12
W=/srv/research/tokenomics
mkdir -p $RDIR; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
finish(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'full_rc': ${FRC:-None}, 'check_rc': ${CRC:-None}, 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
cd $W
git status --porcelain | head -20 > $RDIR/git_status.txt
stamp FULL_START
SUITE_LOGDIR=$RDIR/suite SUITE_BASETEMP=/var/tmp/suite-pt OMP_NUM_THREADS=1 .venv/bin/python scripts/suite/suite.py full --workers $N > $RDIR/full.log 2>&1
FRC=$?
stamp "FULL_END rc=$FRC"
cp tokenomics/tests/suite_ledger.json $RDIR/ 2>/dev/null
.venv/bin/python scripts/suite/suite.py check > $RDIR/check.log 2>&1
CRC=$?
stamp "CHECK_END rc=$CRC"
[ $FRC = 0 ] || finish 4 full
[ $CRC = 0 ] || finish 5 check
finish 0 done
