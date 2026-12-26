#!/bin/bash
# job.sh TYPE CREATED_EPOCH — rebuild 2.2 attempt 2 (ruling 20) on one dedicated worker.
#   worker_check, host facts, the proof (attempt 1's 11 kept chains re-solved from their traces: identical on
#   attempt 1's CPU model, else within 1e-9 relative, both models recorded);
#   then two parts on the same worker, V's read and the shocked panel's, each: timing (pass A + the load pass at the
#   worker's width) -> size (stage 2's 15 vCPU-h less what this worker has billed so far) -> run, only when the size
#   rule picks this worker's own type (else the part ends with `run_type_differs`) -> recompute (MATCH).
#   A part's gate failing ends that part, never the other one; the panel runs after V whatever V's outcome.
#   Then the combined reading (calm from V, shocked from the panel) when both parts are valid.
# Last act: job.exit (exit_code 0 only when both parts and the combined reading are done).
TYPE=$1 CREATED=$2
RDIR=/srv/research/tokenomics/runs/rb22b
W=/srv/research/tokenomics
C=__RUN_COMMIT__
EXP=$W/experiments/EXP-0156-rb-v-ceiling
V=$EXP/artifacts/v_select/valid_worlds.json
PANEL=$EXP/panel/panel_list.json
A1=$EXP/artifacts/ceiling
mkdir -p $RDIR; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
fin(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'v': '${VRES:-}', 'panel': '${PRES:-}', 'server_type': '$TYPE', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
billed(){ python3 -c "print(round(($(date +%s) - $CREATED) * $N / 3600, 3))"; }
cd $W
python3 -c "import json,platform; m=[l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.lower().startswith('model name')][0]; json.dump({'cpu': m, 'server_type': '$TYPE', 'nproc': $N, 'arch': platform.machine()}, open('$RDIR/host.json','w'))"
stamp CHECK_START
SUITE_SERVER_TYPE=$TYPE bash scripts/suite/worker_check.sh $W > $RDIR/worker_check.log 2>&1 || fin 4 worker_check
stamp CHECK_END
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SERVER_TYPE=$TYPE
stamp PROOF_START
../.venv/bin/python -u $W/openspec/changes/rebuild-learned-stack/notes/2.2-scripts/attempt-2/proof.py $EXP/artifacts $N > $RDIR/proof.jsonl 2> $RDIR/proof.log || fin 5 proof
stamp PROOF_END

# part NAME LIST — one read (timing, size, run, recompute) into $RDIR/NAME; sets RES to its outcome
part(){
  local name=$1 list=$2 o=$RDIR/$1
  local P=(../.venv/bin/python -u -m tokenomics.eval.plan_ceiling_read --valid $list --out-dir $o --source-commit $C --sizes 12,42)
  stamp "${name}_TIMING_START"
  "${P[@]}" --mode timing --workers $N --load-workers $N > $RDIR/${name}_timing.log 2>&1 || { RES=timing_failed; return; }
  local b; b=$(billed); stamp "${name}_TIMING_END billed=$b"
  "${P[@]}" --mode size --timing $o/timing.json --billed-vcpu-h $b > $RDIR/${name}_size.log 2>&1
  local src=$?; stamp "${name}_SIZE_END rc=$src"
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

part v $V; VRES=$RES
part panel $PANEL; PRES=$RES
[ "$VRES" = done ] && [ "$PRES" = done ] || fin 12 "parts_not_both_done"
../.venv/bin/python -u -m tokenomics.eval.plan_ceiling_read --mode reading --v-dir $RDIR/v --panel-dir $RDIR/panel \
  --out-dir $RDIR/stage2 > $RDIR/stage2.log 2>&1 || fin 13 reading
stamp STAGE2_READING_END
fin 0 done
