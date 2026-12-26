# Tasks: the second champion iteration

Rules for every task: `/srv/research/tokenomics/CLAUDE.md` and design.md. Events first. One review round per code
task. New terms go into `/srv/research/tokenomics/GLOSSARY.md` in the commit that first uses them.

## 1. The headroom map of the champion

- [ ] 1.1 **code, local.** The map driver (D2) on the pattern of `eval/gate_v4_probe.py` / `eval/gate_v4_heavy.py`
      with `s7` as the subject: the two samples, the reserved source, the plays, the classes, the event tables,
      the readings, recompute; the pre-registration note frozen. Tests; a horizon-12 dry run valid.
      - Resources: ≤ 1 core, ≤ 1.5 GB
- [ ] 1.2 **experiment, remote:ccx33.** The map. `/srv/research/tokenomics/experiments/EXP-NNNN-champion2-map/
      RESULT.md` in plain language: where the champion leaves room, how much, what loses the units. Verify: valid,
      recompute MATCH, dataset verified, the worker destroyed.
      - Resources: line 15 vCPU-h in I2, stop 1.5 × the timing estimate

## 2. The round

- [ ] 2.1 **code, local.** D3: search space v1 on `s7` (θ = 0 equal to `s7` bit for bit, a test), the paired
      objective with its penalties, the antithetic evolution strategy, the step calibration, the signal check's
      two estimates, null and step read; events recorded on a seeded sample of perturbed plays; the
      pre-registration note frozen. One review round.
      - Resources: ≤ 1 core, ≤ 1.5 GB
- [ ] 2.2 **experiment, remote.** Stage 0, the signal check, on EXP-0194's 128 training worlds:
      `signal` / `direction_only` / `no_signal`. RESULT.md in plain language. Verify: valid, recompute MATCH, the
      worker destroyed.
      - Resources: line 25 vCPU-h in I2, stop 1.5 × the timing estimate
- [ ] 2.3 **experiment, remote.** After 1.2, 2.2 `signal` and the director's go: the search on D4's worlds, the
      choice of θ on the validation worlds, `s8`'s development read by reuse (D5). Priced by the superviser.

## Workflow follow-up

- The director reads 1.2 from the rows and events and brings the map to the user with the gate-world question.
