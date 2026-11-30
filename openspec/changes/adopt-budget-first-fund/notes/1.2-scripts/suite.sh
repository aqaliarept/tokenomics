#!/bin/bash
# suite.sh N — the full suite on the worker as N disjoint file sets run side by side (no xdist in the venv), each its
# own --basetemp, OMP_NUM_THREADS=1; one log per file under /var/log/suite/. Writes /var/log/suite/DONE when all end.
N=$1
cd /srv/research/tokenomics/tokenomics
mkdir -p /var/log/suite /tmp/pt; rm -rf /var/log/suite/* /tmp/pt/*
ls tests/test_*.py | LC_ALL=C sort > /var/log/suite/files
for i in $(seq 0 $((N-1))); do
  ( awk -v n=$N -v i=$i 'NR % n == i' /var/log/suite/files | while read f; do
      b=$(basename $f .py)
      OMP_NUM_THREADS=1 ../.venv/bin/python -m pytest -q -p no:cacheprovider --basetemp=/tmp/pt/$b $f > /var/log/suite/$b.log 2>&1
      echo "$b rc=$?" >> /var/log/suite/rc.$i
    done ) &
done
wait
date -u +%FT%TZ > /var/log/suite/DONE
