#!/bin/bash
# invest_job.sh TYPE CREATED_EPOCH — stage B's read on T (rebuild rulings 41, 42, 46, 47; eval/rb_teacher_invest.py, the
# grid driver's `invest` mode, its reading pinned in `invest_read`) on one dedicated worker: worker_check, host facts,
# then `invest` on EXP-0159 attempt 4's grid (its grid/ and extension/ copied by launch_invest.sh; `headroom`): on the
# 16 T-hard world-episodes the present teacher (replayed, equal to its grid row), invest:util and invest:path, on the
# rest of T invest:util; ruling 48: invest:debt on T-hard and R's members replayed (stop 1.5 x the estimate of 4,968
# CPU-s: DIAGNOSTICS 61's rule on three measured invest episodes at horizon 100, 22.5 / 23.4 / 21.1 s, the largest x 1.5), then recompute (MATCH), then C_all on the seven worlds of the stage-B note with max capacity bounded by the
# sustainable max (c_all_sust.py --sust, ruling 42's terminal row kept; stop 300 s: 7 solves of up to 89 s in two waves, x 1.5). Last act: job.exit.
TYPE=$1 CREATED=$2
RDIR=/srv/research/tokenomics/runs/rbB
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/teacher
mkdir -p $RDIR; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
fin(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'server_type': '$TYPE', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
cd $W
python3 -c "import json,platform; m=[l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.lower().startswith('model name')][0]; json.dump({'cpu': m, 'server_type': '$TYPE', 'nproc': $N, 'arch': platform.machine()}, open('$RDIR/host.json','w'))"
stamp CHECK_START
SUITE_SERVER_TYPE=$TYPE bash scripts/suite/worker_check.sh $W > $RDIR/worker_check.log 2>&1 || fin 4 worker_check
stamp CHECK_END
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SERVER_TYPE=$TYPE
[ -f $O/grid/choice.json ] && [ -f $O/grid/spec.json ] && [ -f $O/extension/extension.json ] && [ ! -d $O/invest ] || fin 5 inputs
S=$(python3 -c "print(int(1.5 * max(4968 / $N, 120)))")
stamp "INVEST_START stop_s=$S"
timeout --kill-after=60 $S ../.venv/bin/python -u -m tokenomics.eval.rb_teacher_grid --out-dir $O --source-commit $C \
  --workers $N --replenish-bound headroom --mode invest > $RDIR/invest.log 2>&1
rc=$?; stamp "INVEST_END rc=$rc"
case $rc in 0) ;; 124|137) fin 6 invest_stop;; *) fin 7 invest;; esac
../.venv/bin/python -u -m tokenomics.eval.rb_teacher_grid --mode recompute --out-dir $O > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
mkdir -p $RDIR/c_all_sust
stamp CALL_START
printf '%s\n' calm-021 calm-044 calm-069 shocked-307 calm-040 calm-010 shocked-258 | timeout --kill-after=60 300 \
  xargs -P $N -I{} sh -c "../.venv/bin/python -u /root/rbB/c_all_sust.py rb-t-ws_loaded-12-{} --sust > $RDIR/c_all_sust/{}.json 2> $RDIR/c_all_sust/{}.err"
rc=$?; stamp "CALL_END rc=$rc"
[ $rc = 0 ] || fin 11 c_all_sust
fin 0 done
