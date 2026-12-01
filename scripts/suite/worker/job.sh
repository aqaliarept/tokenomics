#!/bin/bash
# job.sh MODE TYPE — on the suite's small worker (design.md D5): MODE = run (the files not green at the pinned commit) or full
# (every file, the unconditional checkpoint run); then check. The ledger, each file's pytest log and stamps go to RDIR;
# last act RDIR/job.exit.
MODE=${1:-run}
TYPE=${2:-unknown}
RDIR=/srv/research/tokenomics/runs/suite
W=/srv/research/tokenomics
mkdir -p $RDIR; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
finish(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'mode': '$MODE', 'server_type': '$TYPE', 'rc': ${RC:-None}, 'check_rc': ${CRC:-None}, 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
cd $W
stamp "${MODE^^}_START"
SUITE_SERVER_TYPE=$TYPE SUITE_LOGDIR=$RDIR/suite SUITE_BASETEMP=/var/tmp/suite-pt OMP_NUM_THREADS=1 .venv/bin/python scripts/suite/suite.py $MODE --workers $N > $RDIR/$MODE.log 2>&1
RC=$?
stamp "${MODE^^}_END rc=$RC"
cp tokenomics/tests/suite_ledger.json $RDIR/
.venv/bin/python scripts/suite/suite.py check > $RDIR/check.log 2>&1
CRC=$?
stamp "CHECK_END rc=$CRC"
[ $RC = 0 ] || finish 4 $MODE
[ $CRC = 0 ] || finish 5 check
finish 0 done
