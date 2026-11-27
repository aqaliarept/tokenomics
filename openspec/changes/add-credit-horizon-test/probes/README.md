# Probes: the post-hoc credit-horizon analysis (2026-11-27)

Four descriptive scripts, run locally on recorded data after EXP-0133. They are **not pre-registered** and
decide nothing; they are the evidence that motivates this change. Each runs in under two minutes.

Run from `/srv/research/tokenomics/tokenomics`, with `OMP_NUM_THREADS=1`:

```
P=../openspec/changes/add-credit-horizon-test/probes
../.venv/bin/python $P/horizon.py     ../experiments/EXP-0133-m6-fork-audit/artifacts/audit
../.venv/bin/python $P/gamma_sweep.py ../experiments ../experiments/EXP-0130-m6-power-f40-gates/artifacts/local/npz ../experiments/EXP-0129-m6-power-start/artifacts/local/npz
../.venv/bin/python $P/align.py       ../experiments/EXP-0133-m6-fork-audit/artifacts/audit ../experiments
../.venv/bin/python $P/sweep2.py      ../experiments
```

Inputs: EXP-0133's `segments/` (git-lfs) and the local, untracked score files of EXP-0112, EXP-0127, EXP-0129
and EXP-0130 (`artifacts/local/`, hashes in each experiment's `npz_sha256.txt`).

## What they found

**`horizon.py`: how long a single decision's effect stays predictable** (EXP-0133 fork rows, main arm).
- The mean absolute per-cycle reward difference between a fork and its base grows after the fork: 0.022 in the
  fork's cycle, 0.14 ten cycles later, 0.19 fifty cycles later.
- Cumulative reward difference over the first h cycles, second-future pairs (n = 1,329), and a ridge on the
  agent's own features, leave-one-world-out (gates, n = 1,584):

  | h (cycles) | Correlation between the two futures | Sign agreement | Held-out correlation of the local probe (gates) |
  |---:|---:|---:|---:|
  | 1 | 1.00 | 1.00 | 0.70 |
  | 2 | 0.92 | 0.97 | 0.63 |
  | 3 | 0.67 | 0.89 | 0.37 |
  | 5 | 0.38 | 0.73 | 0.17 |
  | 10 | 0.17 | 0.65 | 0.05 |
  | 20 | 0.02 | 0.56 | 0.01 |
  | 100 | −0.03 | 0.54 | −0.06 |

**`gamma_sweep.py` and `sweep2.py`: E3 at shorter discounts on recorded rows** (24 seeds × 4 siblings, 12
producers; the split-half cosine is between gradient estimates from two random halves of the seeds, the null is
`m6_power.detection` at zero signal).

| Run, role | γ = 0 | γ = 0.5 | γ = 0.8 | γ = 0.9 | γ = 0.99 |
|---|---|---|---|---|---|
| EXP-0130 (F40), gates: noise RMS per seed | 133 | 163 | 281 | 477 | 1,513 |
| EXP-0130, gates: mean split-half cosine | 0.74 | 0.69 | 0.53 | 0.40 | 0.02 |
| EXP-0130, gates: share of splits above the null's q95 | 0.88–0.91 | 0.63–0.71 | 0.02–0.06 | 0.00 | 0.00 |
| EXP-0129 (EXP-0100's start), gates: cosine | 0.91 | 0.85 | 0.66 | 0.39 | 0.05 |
| EXP-0112 (EXP-0100's start), gates: cosine | 0.93 | 0.86 | 0.72 | 0.60 | 0.22 |
| EXP-0130, orderer: cosine | 0.87 | 0.77 | 0.34 | 0.18 | 0.27 |
| EXP-0129, orderer: cosine | 0.78 | 0.37 | −0.03 | −0.08 | −0.23 |
| EXP-0112, orderer: cosine | 0.81 | 0.71 | 0.24 | −0.06 | −0.14 |
| EXP-0127 (all heads noisy, λ / 4), orderer: cosine | 0.92 | 0.88 | 0.69 | 0.35 | −0.11 |
| EXP-0127, producer: cosine | −0.17 | −0.06 | 0.30 | 0.32 | −0.21 |

- EXP-0112's 42-producer rows (8 seeds) show nothing at any γ; 8 seeds cannot decide.
- With every producer head noisy (EXP-0127), the producer's short-horizon signal is not visible.

**`align.py`: does the short-horizon signal carry to the full episode?** Not decidable from recorded data.
- Gate forks that a short-horizon probe predicts as gains keep a positive cumulative difference to h = 10
  (+0.023 to +0.029 ± 0.015). At the full horizon the mean is +0.03 to +0.07 ± 0.11: the noise there (RMS 3.1 per
  fork) is about 100 times the early effect (RMS 0.22 at h = 5). The early part and the later part of a fork's
  difference are uncorrelated (+0.008).
- The long-horizon E3 estimate projects positively on the short-horizon direction (leave-one-out, EXP-0130:
  t = +4.1 at γ 0.9, +2.7 at 0.95, +1.1 at 0.99). This is partly by construction: the long return contains the
  immediate reward.

## Limits
- Post-hoc and unregistered; the thresholds of this change were written after seeing these numbers, so the
  change's own run uses fresh episodes.
- EXP-0129 and EXP-0130 share their 24 seeds.
- A reproducible short-horizon gradient is the gradient of a short-sighted objective. Nothing here shows that
  following it improves a whole episode.
