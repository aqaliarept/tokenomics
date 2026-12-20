# Tasks: the sealed read of `s7` on set v4.1

Rules for every task: `/srv/research/tokenomics/CLAUDE.md` and design.md. One review round. No sealed world is
played before task 2.1's launch. New terms go into `/srv/research/tokenomics/GLOSSARY.md`.

## 1. Code

- [ ] 1.1 **code, local.** The sealed mode of the read driver (D2: members played in the same run, the
      development checks before any sealed job), the ledger and its refusals (D4), the refusal of a sealed world
      under `--dry-run`, the pre-registration note (D1 to D5, the hashes), launch scripts (ccx53, fallback ccx43;
      guard, watchdog, lowered stop; the disk check). Tests: a dry run on development worlds valid; a sealed
      world refused under `--dry-run`; a run without a pending ledger entry refused; a fourth entry refused.
      - Resources: ≤ 1 core, ≤ 1.5 GB

## 2. The read

- [ ] 2.1 **experiment, remote:ccx53.** After `add-run-down-tie-reference` 2.2's freeze and the director's go:
      the sealed read. `/srv/research/tokenomics/experiments/EXP-NNNN-sealed-read-s7/RESULT.md` in plain
      language: the verdict, each clause's cell values and lines. Verify: valid, the development checks equal,
      recompute MATCH, dataset verified, the worker destroyed, the ledger entry closed.
      - Resources: tranche S1 (170), stop 1.5 × the timing estimate

## Workflow follow-up

- The director reads the verdict from the rows (verdict-level numbers only, D4) and reports to the user;
  on `accept` the promotion is the director's decision.
- Sync the `gate-harness` spec and archive the change after the read is recorded.
