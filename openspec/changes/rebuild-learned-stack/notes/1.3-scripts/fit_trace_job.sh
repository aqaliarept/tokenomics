#!/bin/bash
# fit_trace_job.sh TYPE CREATED_EPOCH — rebuild ruling 32's discriminating check on one dedicated worker: worker_check,
# host facts, then fit_trace.py (the exact replay of attempt 4's fit with a per-step record) for rb_imit_split through
# epoch 2, then rb_imit_whole through epoch 8, one at a time (a fit holds about 5 GB), each under its stop (1.5 x the
# smoke's 0.17 s per step: split 2 x 5,656 steps, whole 8 x 5,278). Inputs: attempt 4's records, sizes.json and
# run.json, rsync'd to $IN by launch_fit_trace.sh (outside the pulled directory). Last act: job.exit.
TYPE=$1 CREATED=$2
RDIR=/srv/research/tokenomics/runs/rb13t
IN=/srv/research/tokenomics/runs/rb13t_in/imit
W=/srv/research/tokenomics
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
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -f $IN/run.json ] && [ -f $IN/sizes.json ] && [ -d $IN/local/rec ] || fin 5 inputs
F=(../.venv/bin/python -u ../openspec/changes/rebuild-learned-stack/notes/1.3-scripts/fit_trace.py --out-dir $IN
   --valid ../experiments/EXP-0156-rb-v-ceiling/artifacts/v_select/valid_worlds.json)
for ph in rb_imit_split:2:6:2900 rb_imit_whole:8:7:10800; do
  IFS=: read s ep code stop <<< "$ph"
  stamp "${s^^}_START stop_s=$stop"
  timeout --kill-after=60 $stop "${F[@]}" --stack $s --epochs $ep --trace-out $RDIR/trace_$s.jsonl.gz > $RDIR/$s.log 2>&1
  rc=$?; stamp "${s^^}_END rc=$rc"
  case $rc in 0) ;; 124|137) fin $code ${s}_stop;; *) fin $code $s;; esac
done
fin 0 done
