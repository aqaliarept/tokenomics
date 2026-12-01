#!/bin/bash
# phase_b.sh TYPE — rebuild task 2.2 on the run worker, after V's lock is committed on the VM: the hindsight plan
# ceiling read on V (`eval/plan_ceiling_read.py`): timing (one job per size) -> size (stage 2's 15 vCPU-h less what the
# timing billed; `run: false` / exit 3 ends the job cleanly) -> run under its sized stop -> recompute (MATCH required).
# Last act: RDIR/job.exit.
TYPE=$1
RDIR=/srv/research/tokenomics/runs/rb22
W=/srv/research/tokenomics
C=__RUN_COMMIT__
V=$RDIR/v_select/valid_worlds.json
O=$RDIR/ceiling
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
fin(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'server_type': '$TYPE', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=(../.venv/bin/python -u -m tokenomics.eval.plan_ceiling_read --valid $V --out-dir $O --source-commit $C)
T0=$(date +%s); stamp TIMING_START
"${P[@]}" --mode timing --sizes 12,42 --workers $N > $RDIR/c_timing.log 2>&1 || fin 5 timing
BILLED=$(python3 -c "print(round(($(date +%s) - $T0) * $N / 3600, 3))"); stamp "TIMING_END billed=$BILLED"
"${P[@]}" --mode size --sizes 12,42 --timing $O/timing.json --billed-vcpu-h $BILLED --workers $N > $RDIR/c_size.log 2>&1
SRC=$?; stamp "SIZE_END rc=$SRC"
[ $SRC = 3 ] && fin 3 size_run_false
[ $SRC = 0 ] || fin 6 size
STOP_S=$(python3 -c "import json; d=json.load(open('$O/sizes.json')); print(int(d['stop_vcpu_h'] * 3600 / $N))")
stamp "RUN_START stop_s=$STOP_S"
timeout --kill-after=60 $STOP_S "${P[@]}" --mode run --sizes-json $O/sizes.json --workers $N > $RDIR/c_run.log 2>&1
RRC=$?; stamp "RUN_END rc=$RRC"
case $RRC in 0) ;; 124|137) fin 7 run_stop;; *) fin 8 run;; esac
"${P[@]}" --mode recompute > $RDIR/c_recompute.log 2>&1; MRC=$?; stamp "RECOMPUTE_END rc=$MRC"
[ $MRC = 0 ] || fin 10 recompute_mismatch
fin 0 done
