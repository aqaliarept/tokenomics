# Tasks: gate v5

Rules for every task: `/srv/research/tokenomics/CLAUDE.md` and design.md. Sets v1 to v4.1, their reports and every
pre-registration pin stay byte-identical. One review round per code task. New terms go into
`/srv/research/tokenomics/GLOSSARY.md` in the commit that first uses them. An ADR records D1, D5 and D6.

## 1. Code

- [ ] 1.1 **code, local.** Families `room` and `wide` in the registry (D2), the pools and keep rules `r12` and `g1`
      in the pre-screen (D3, D4), the reserved source; the checkpoint member `champion:s7` in roster v5 (D5); the
      clause `worst_guard_world` and its parameter (D6); the screen with reuse of EXP-0190 / EXP-0195 rows (D7).
      Tests: v1 to v4.1 byte-identical; a hand-built guard world under 0.90 fails the clause and a file without
      the field ignores it; `champion:s7`'s rows equal EXP-0195's on a sample; dry runs valid.
      - Resources: ≤ 1 core, ≤ 1.5 GB

## 2. Worlds and screen

- [ ] 2.1 **experiment, remote.** The pre-screen: selection locked, per cell the kept worlds, the keep rate and
      what is short. Verify: valid, recompute MATCH, the worker destroyed.
      - Resources: line 40 vCPU-h in G3, stop 1.5 × the timing estimate
- [ ] 2.2 The director reads the selection (re-derived from the rows) and orders the screen or a widening.
- [ ] 2.3 **experiment, remote.** The screen of roster v5 on the new development worlds, with the reused rows.
      Verify: valid, recompute MATCH, dataset verified, the worker destroyed.
      - Resources: line 60 vCPU-h in G3
- [ ] 2.4 **experiment, remote:small worker.** An unconditional `full`; the director's freeze and the packaging of
      set v5; the sealed ledger of set v5.

## Workflow follow-up

- The champion's own development read on set v5 is reported with the freeze (it is expected to fail the margins
  over itself and `worst_guard_world`).
- Sync the specs and archive the change after the freeze.
