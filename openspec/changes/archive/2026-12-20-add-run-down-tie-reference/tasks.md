# Tasks: the run-down guard's reference among tied members

Rules for every task: `/srv/research/tokenomics/CLAUDE.md` and design.md. Every verdict under a parameter file
without `run_down_reference` stays byte-identical; code pinned by a pre-registration with data is not edited. One
review round. New terms go into `/srv/research/tokenomics/GLOSSARY.md` in the commit that first uses them.

## 1. Code

- [x] 1.1 **code, local.** D2 and D3: the paired run-down's reference under `run_down_reference = least_tied`
      (the projection on the same member), the parameter field and its admission, `side_effect_params_v4_1.json`
      as a candidate file (not packaged before 2.2), the reported `run_down_by_reference` table in the
      development read, an ADR (the user's decision, D1), GLOSSARY, CLAUDE.md. Tests: every existing verdict and
      recompute byte-identical without the field (EXP-0157, EXP-0190); a hand-built tie (three members equal in
      units, different capacity) picks the least; no tie = the present reference; an unmeasurable tied member is
      passed over; a file with the field and no paired margins is refused.
      - Resources: ≤ 1 core, ≤ 1.5 GB

## 2. Derivation and freeze

- [x] 2.1 **experiment, local.** D4: the verdicts of EXP-0190, EXP-0193 and EXP-0195 derived again under v4.1
      from their recorded rows (arithmetic, seconds; no play), each into its own directory; `s7`'s four guard
      ratios against the pre-stated ones; the result written into each record's `RESULT.md` and the index.
      - Resources: ≤ 1 core, ≤ 1.5 GB
- [x] 2.2 **experiment, remote:small worker.** An unconditional `full`; on green the director freezes set v4.1
      and the parameter file is packaged; DIAGNOSTICS gets an entry (a paired guard decided by a tie-break; the
      check = the `run_down_by_reference` table).
      - Resources: about 1.3 vCPU-h, booked to RB-2's reserve
      - Done 2026-12-20: the full at 82c98738 (ccx23 181939548; 226 files, 225 green, the one failure a test's pointer
        guard, fixed at 0268ba6d, ledger complete at 7ecd1a2f); the director froze set v4.1 (b4b3bc2a); the file
        packaged as `eval/registry/side_effect_params_v4_1.json` (sha256 `752ad5e3…`); DIAGNOSTICS 73. About 1.23
        vCPU-h booked to RB-2's reserve, the other half to add-sealed-read-v4's S1 reserve line.

## Workflow follow-up

- The director reads 2.1 before 2.2 and orders the sealed read under `rebuild-learned-stack`.
- Sync the `side-effect-guards` spec and archive the change after the freeze.
