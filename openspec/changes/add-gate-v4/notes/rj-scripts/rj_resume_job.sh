#!/bin/bash
# rj_resume_job.sh TYPE CREATED_EPOCH — the RESUME of add-gate-v4 task 2.1 (EXP-0180; the superviser's ruling after the
# 45-min play stop): the pulled out directory (without segments_json) resumes at the run commit eca55b2c (the package
# tree of this launch equals it; --source-commit names it, so the pins match).: the hard families re-judged under the v4 rules
# (notes/2.1.md, frozen; `prescreen --mode rejudge`, keep rule r10 in stages, every play recorded at 12 and 42) on one
# dedicated worker: worker_check, host facts, the run (its stop: RUN_S), the dataset verified against its manifest.
# Last act: job.exit.
TYPE=$1 CREATED=$2
RDIR=/srv/research/tokenomics/runs/rj
W=/srv/research/tokenomics
C=eca55b2ce41739aad6ee266ee23a7a6d044b7016  # the run commit (the frozen pre-registration's; tree-equal to this launch)
O=$RDIR/rejudge
RUN_S=1316  # 1.5 x the resume's play wall (877 s: 110 stage-3 plays x the measured +37% for recording, 4 workers)
mkdir -p $O; rm -f $RDIR/job.exit $O/rejudge.exit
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
stamp "RUN_START stop_s=$RUN_S"
timeout --kill-after=60 $RUN_S ../.venv/bin/python -u -m tokenomics.eval.prescreen --mode rejudge --workers $N \
  --source-commit $C --reference ../experiments/EXP-0153-gate-v3-prescreen-r10/artifacts/prescreen/selection.json \
  --record-events --event-sizes 12,42 --dataset EXP-0180-gate-v4-rejudge --out-dir $O > $RDIR/run.log 2>&1
rc=$?; stamp "RUN_END rc=$rc"
case $rc in 0) ;; 124|137) fin 8 run_stop;; 2) fin 2 refused_or_invalid;; *) fin 8 run;; esac
../.venv/bin/python -m tokenomics.eval.events verify --dataset $O/events/dataset --manifest $O/events/manifest.json \
  > $RDIR/verify.log 2>&1 || fin 10 dataset_verify
stamp VERIFY_END
fin 0 done
