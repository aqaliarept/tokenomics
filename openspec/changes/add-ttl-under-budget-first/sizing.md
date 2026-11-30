# Sizing: add-ttl-under-budget-first

Tranche: **20 vCPU-h** (director's authority; per-run stop ≤ 40, daily ≤ 100).

Work, from EXP-0144 / EXP-0145's episode seconds (x86): 12 producers, 192 episodes per arm and lifetime, hand-written about
3 s, learned about 10 s: 3 × 192 × 13 ≈ 7,500 CPU-s; 42 producers, 48 episodes per arm and lifetime, hand-written about
55 s, learned about 140 s: 3 × 48 × 195 ≈ 28,100 CPU-s; twins and recording about 10%: **≈ 11 vCPU-h of work**.

No timing step: the run is small against its tranche. Stop = 16 vCPU-h billed from the run's start, enforced by
the watchdog. Machine: the largest dedicated x86 type that creates (`ccx53` → `ccx43` → `ccx33`), workers = vCPU;
the full suite before the run and the recompute after it on the same worker, together ≤ 4 vCPU-h.
