#!/bin/bash
# pv_job.sh TYPE CREATED_EPOCH — add-gate-v4 task 3.2 (EXP-0181, notes/3.2.md, frozen): on one dedicated worker,
# worker_check, host facts, the neutrality check of the subject `rebuilt` (stop on a difference), then the preview's two
# dry reports (12 and 42 producers; one deadline for both: PLAY_S), each recomputed and its dataset verified, then the
# reading. Last act: job.exit.
TYPE=$1 CREATED=$2
[ "$TYPE" = ccx33 ] || { echo "pv_job.sh is sized for a ccx33, got $TYPE"; exit 9; }
RDIR=/srv/research/tokenomics/runs/pv
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/preview
PLAY_S=3000  # 50 min of play for both reports inside the 8.58 vCPU-h stop (64 min of ccx33 life with setup)
mkdir -p $O; rm -f $RDIR/job.exit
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
E=$W/experiments; X=$E/EXP-0181-gate-v4-preview/inputs; PV=$W/openspec/changes/add-gate-v4/notes/pv-scripts
MODELS=$E/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt
HEAD=$E/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt
stamp NEUTRALITY_START
../.venv/bin/python $PV/neutrality.py --v12-rows $E/EXP-0179-rb-dagger42d/artifacts/run/read/v12_rows.jsonl \
  --models $MODELS --head $HEAD --out $O > $RDIR/neutrality.log 2>&1
rc=$?; stamp "NEUTRALITY_END rc=$rc"
[ $rc -eq 0 ] || fin 6 neutrality
P=entity_planner_buyahead_k5_rf5_ex; NC=${P}_nocap; K4=entity_planner_buyahead_k4; K5=entity_planner_buyahead_k5_rf5
U4="$NC/makeable_split,$NC/mww_keyed,$NC/random,$P/mww_keyed"
M12="$U4,$P/makeable_split,$P/blend_0.5,$P/even_split,$P/random,$K5/even_split,$K4/makeable_split,$K4/even_split"
M42="$U4,$P/random,$P/even_split,$P/makeable_split,$K4/makeable_split,random/makeable_weighted_whole"
COMMON="--mode report --dry-run --subject rebuilt --rebuilt-models $MODELS --rebuilt-head $HEAD \
  --registry $E/EXP-0180-gate-v4-rejudge/artifacts/worlds_v4_draft.json --roster $X/roster_v4_draft.json \
  --params $X/params_v3_working_capacity_preview_only.json --split development --replicates 1 --record-events --workers $N --source-commit $C"
END=$(( $(date +%s) + PLAY_S ))
stamp "PLAY42_START deadline=$END"
timeout --kill-after=60 $(( END - $(date +%s) )) ../.venv/bin/python -u -m tokenomics.eval.gate $COMMON --sizes 42 \
  --families ws_loaded,ws_wide --members "$M42" --episode-positions 42:shocked:0-2 --event-sizes "" \
  --event-candidate-sizes 42 --dataset EXP-0181-gate-v4-preview-42 --out-dir $O/rep42 > $RDIR/run42.log 2>&1
rc=$?; stamp "PLAY42_END rc=$rc"
case $rc in 0) ;; 124|137) fin 8 run_stop_42;; 2) fin 2 invalid_42;; *) fin 8 run_42;; esac
stamp PLAY12_START
timeout --kill-after=60 $(( END - $(date +%s) )) ../.venv/bin/python -u -m tokenomics.eval.gate $COMMON --sizes 12 \
  --families ws_loaded --members "$M12" --episode-positions 12:shocked:3-5 --event-sizes 12 \
  --dataset EXP-0181-gate-v4-preview-12 --out-dir $O/rep12 > $RDIR/run12.log 2>&1
rc=$?; stamp "PLAY12_END rc=$rc"
case $rc in 0) ;; 124|137) fin 8 run_stop_12;; 2) fin 2 invalid_12;; *) fin 8 run_12;; esac
for s in 42 12; do
  ../.venv/bin/python -m tokenomics.eval.gate --mode recompute --out-dir $O/rep$s > $RDIR/recompute$s.log 2>&1 || fin 10 recompute_$s
  grep -q "MATCH with" $RDIR/recompute$s.log && ! grep -q MISMATCH $RDIR/recompute$s.log || fin 10 recompute_$s
  ../.venv/bin/python -m tokenomics.eval.events verify --dataset $O/rep$s/events/dataset \
    --manifest $O/rep$s/events/manifest.json > $RDIR/verify$s.log 2>&1 || fin 10 dataset_verify_$s
done
stamp CHECKS_END
../.venv/bin/python $PV/read_preview.py --report $O/rep12 --report $O/rep42 --out $O/reading.json > $RDIR/reading.log 2>&1 \
  || fin 12 reading
stamp READ_END
fin 0 done
