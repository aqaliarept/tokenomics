# Sizing: add-producer-market-observations

Tranche: **0 vCPU-h.** No cloud run. Everything is local code, tests on horizon-12 episodes and queries over a
recorded dataset.

Local limits: one core and ≤ 1.5 GB per task (`--workers 1`, `OMP_NUM_THREADS=1`); the full suite alone on the
machine (2 cores, ≤ 3 GB). Queries run with `SET threads = 1`, `SET memory_limit = '400MB'`. Large temporary
files go under `/var/tmp`.

A training run on the new feature version is not part of this change and is sized in the change that rebuilds
a stack.
