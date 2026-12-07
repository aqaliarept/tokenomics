#!/bin/bash
# fit_trace_job.sh TYPE CREATED_EPOCH — rebuild ruling 32's discriminating check on one dedicated worker: worker_check,
# host facts, then fit_trace.py (the exact replay of attempt 4's fit with a per-step record), one fit at a time (a fit
# holds about 5 GB): rb_imit_split epochs 1-2 as run; the same window with the orderer under its own clip (ablation a);
# the same window at lr 1e-3 (ablation b); rb_imit_whole epochs 1-8 as run. Each under its stop: 1.5 x its steps x
# 0.07 s (attempt 4's measured fit rate on a ccx, 0.058 s per step, plus the record): split 11,312 steps -> 1,200 s,
# whole 42,224 -> 4,450 s. Inputs: attempt 4's records, sizes.json and run.json, rsync'd to $IN by
# launch_fit_trace.sh (outside the pulled directory). Last act: job.exit.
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
for ph in split_as_run:rb_imit_split:2:joint:as_run:6:1200 split_own_clip:rb_imit_split:2:per_network:as_run:7:1200 \
          split_lr1e-3:rb_imit_split:2:joint:1e-3:8:1200 whole_as_run:rb_imit_whole:8:joint:as_run:9:4450; do
  IFS=: read name s ep clip lr code stop <<< "$ph"
  LR=(); [ "$lr" = as_run ] || LR=(--lr $lr)
  stamp "${name^^}_START stop_s=$stop"
  timeout --kill-after=60 $stop "${F[@]}" --stack $s --epochs $ep --clip $clip "${LR[@]}" \
    --trace-out $RDIR/trace_$name.jsonl.gz > $RDIR/$name.log 2>&1
  rc=$?; stamp "${name^^}_END rc=$rc"
  case $rc in 0) ;; 124|137) fin $code ${name}_stop;; *) fin $code $name;; esac
done
fin 0 done
