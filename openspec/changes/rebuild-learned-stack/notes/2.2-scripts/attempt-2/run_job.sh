#!/bin/bash
# run_job.sh TYPE CREATED_EPOCH STAGE2_BASE — rebuild 2.2 attempt 3's runs on the worker type its size rule chose
# (ruling 20: "if it picks another type, the run moves there"). The timed directories `v/` and `panel/` (pass A rows,
# traces, timing.json, the timing-time sizes.json) are copied here from attempt 3 before this starts; nothing is timed
# again. The superviser's rule (2026-12-01): the panel first (the smaller deciding part); before each part
# `--mode size` again with --billed-vcpu-h = stage 2's billed so far (STAGE2_BASE: attempt 2 + attempt 3's ccx23,
# plus this worker's life); the timing-time sizes.json is kept as sizes_timing.json; the part runs only when the new
# sizes.json says run and picks TYPE (its own cut order applies), under its sized stop; recompute (MATCH) after each
# part; the combined reading only when both parts ran and are valid. Last act: job.exit.
TYPE=$1 CREATED=$2 BASE=$3
RDIR=/srv/research/tokenomics/runs/rb22b
W=/srv/research/tokenomics
C=__RUN_COMMIT__
EXP=$W/experiments/EXP-0156-rb-v-ceiling
rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
fin(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'v': '${VRES:-}', 'panel': '${PRES:-}', 'server_type': '$TYPE', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
cd $W
python3 -c "import json,platform; m=[l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.lower().startswith('model name')][0]; json.dump({'cpu': m, 'server_type': '$TYPE', 'nproc': $N, 'arch': platform.machine()}, open('$RDIR/host_run.json','w'))"
stamp RUNJOB_CHECK_START
SUITE_SERVER_TYPE=$TYPE bash scripts/suite/worker_check.sh $W > $RDIR/worker_check_run.log 2>&1 || fin 4 worker_check
stamp RUNJOB_CHECK_END
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SERVER_TYPE=$TYPE
billed(){ python3 -c "print(round($BASE + ($(date +%s) - $CREATED) * $N / 3600, 3))"; }
runpart(){
  local name=$1 list=$2 o=$RDIR/$1
  local P=(../.venv/bin/python -u -m tokenomics.eval.plan_ceiling_read --valid $list --out-dir $o --source-commit $C --sizes 12,42)
  [ -f $o/sizes_timing.json ] || cp $o/sizes.json $o/sizes_timing.json
  local b; b=$(billed)
  "${P[@]}" --mode size --timing $o/timing.json --billed-vcpu-h $b > $RDIR/${name}_size_run.log 2>&1
  local src=$?; stamp "${name}_RESIZE_END billed=$b rc=$src"
  [ $src = 3 ] && { RES=size_run_false; return; }
  [ $src = 0 ] || { RES=size_failed; return; }
  local wt stop
  read wt stop <<< "$(python3 -c "import json; d=json.load(open('$o/sizes.json')); print(d['type'], d['stop_s'])")"
  [ "$wt" = "$TYPE" ] || { RES=run_type_differs; return; }
  stamp "${name}_RUN_START type=$wt stop_s=$stop"
  timeout --kill-after=60 $stop "${P[@]}" --mode run --sizes-json $o/sizes.json > $RDIR/${name}_run.log 2>&1
  local rrc=$?; stamp "${name}_RUN_END rc=$rrc"
  case $rrc in 0) ;; 124|137) RES=run_stop; return;; *) RES=run_failed; return;; esac
  "${P[@]}" --mode recompute > $RDIR/${name}_recompute.log 2>&1 || { RES=recompute_mismatch; return; }
  stamp "${name}_RECOMPUTE_END MATCH"
  RES=done
}
runpart panel $EXP/panel/panel_list.json; PRES=$RES
runpart v $EXP/artifacts/v_select/valid_worlds.json; VRES=$RES
[ "$VRES" = done ] && [ "$PRES" = done ] || fin 12 parts_not_both_done
../.venv/bin/python -u -m tokenomics.eval.plan_ceiling_read --mode reading --v-dir $RDIR/v --panel-dir $RDIR/panel \
  --out-dir $RDIR/stage2 > $RDIR/stage2.log 2>&1 || fin 13 reading
stamp STAGE2_READING_END
fin 0 done
