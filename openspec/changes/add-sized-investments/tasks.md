# Tasks

> **Parked 2026-12-07 (rebuild-learned-stack ruling 41): no task below is started.** Group 1's three notes exist
> (`notes/1.1.md`, `1.2.md`, `1.3.md`) and were answered; the slot counts of 1.2 and 3.2 are built under
> rebuild-learned-stack.

Local budget (probed 2026-12-01): 2 cores, about 3.8 GB RAM; `/tmp` is a 1.9 GB tmpfs, large temporary files go
under `/var/tmp`. Shared by superviser + implementer + reviewer.
Classes: local | local-exclusive | remote:<profile>.

Rules for every task: `/srv/research/tokenomics/CLAUDE.md`, this change's design.md, and
`/srv/research/tokenomics/docs/research/implicit-limits-audit-2026-12-07.md`. No code that a pre-registration with
data pins is edited (`ProducingAgent.handle_cmd`, `System.__init__`, `start_ordering`, `build_system` among
them); every pin check passes after every code task. Unset settings leave every existing row, digest and
fingerprint byte-identical. No validation world (V), panel world or gate world is played. The hand-written member
is a reference: its three rules are the ones of design.md D8 and are not tuned. New terms go into
`/srv/research/tokenomics/GLOSSARY.md` in the commit that first uses them. Anything over ~2 min runs on a
dedicated Hetzner worker; `scripts/suite/prelaunch.sh` before any worker. One review round per code task. A design
question goes to the director thread. Tranche SI = 20 vCPU-h; a run's stop is 1.5 × its timed estimate.

Order: group 1's notes come first and need the director's answer; 2 and 3 may interleave; 4 needs 2 and 3; 5
needs 4; 6 needs 5; 7 closes the change.

## 1. Notes to the director before any code

- [ ] 1.1 [code][local] `notes/1.1.md`: the seams by which the rule reaches a system without editing pinned code (the command's handling, the investment order's quantity, the completion's effect, the refusal when the rule is set and not applied), each with its file and line, which functions must be copied and the drift guard for each copy (design.md D6). Done when the director has answered the note.
  - Resources: ≤ 1 core, ≤ 1 GB, read-only
- [ ] 1.2 [code][local] `notes/1.2.md`: the exact form of the three size components of the producing action (design.md D7) with the largest expressible size per kind, set against the investments in EXP-0159's `C_all` solutions on T-hard (read from the recorded solutions or one local solve per world); and the slot counts of the accept turn (design.md D12) from the largest lists seen at 12 producers and one local timing play at 42, with what the change does to the accept action's shape and to a learned accept head. Done when the director has approved both forms.
  - Resources: ≤ 1 core, ≤ 1.5 GB; a 42-producer play above 2 min goes to a small worker
- [ ] 1.3 [code][local] `notes/1.3.md`: `C_all` restated under the rule (design.md D10): the program's changed rows, the nesting it keeps, and what stays relaxed. Done when the director has answered the note.
  - Resources: ≤ 1 core, ≤ 1 GB, read-only

## 2. The rule in the domain

- [ ] 2.1 [code][local] The setting `investment_size = chosen` and the command's three optional sizes (design.md D1, D2): its own validator, left out of the digest, the fingerprint and the stored world when unset; a sized command without the rule and a zero size are refused. Verified by tests: an unset world's `config_digest` and stored JSON are unchanged; the two refusals; every existing pin check passes.
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [ ] 2.2 [code][local] The rule itself (design.md D3, D4, D6): `domain/sized_investments.py` with `apply`, an order of n units with funding target n × cost, the effect n × the configured amount, one open order per kind, the refusal when the rule is set and not applied. Verified by tests: the three kinds at sizes 1, 2 and 5 on a hand-built world (units asked, target, effect, restoration capped at max); size 1 under the rule equals the same play without it, row for row, on the plain auction and under producer turns, with `spend_cutoff`; the drift guards of 1.1; a deep-copied system keeps the rule.
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [ ] 2.3 [code][local] With partial delivery (design.md D5, spec `order-delivery`): a completed part applies its share of the effect in its cycle; the order resolves completed, partly delivered or rejected; the kind is free when it resolves. Verified by tests: a 4-unit restoration delivered 2 + 2 in two cycles; a 4-unit upgrade expiring with 1 unit delivered; all or nothing without `by_part`.
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [ ] 2.4 [code][local] The event record and the replay (design.md D13): the command row carries the three sizes (additive columns, schema note), `investment_applied` carries the units, and `replay_episode` reproduces a sized episode's record and row. Verified by tests: record on equals record off but for timing; a sized episode replays exactly; an episode recorded before this change still replays.
  - Resources: ≤ 1 core, ≤ 1.5 GB

## 3. The action and the accept turn's slots

- [ ] 3.1 [code][local] The size components of the producing action as approved in 1.2 (design.md D7): decode, the action space, the edge counter in every row. Verified by tests: a toggle with its size at rest decodes to one unit, so an action recorded before this change decodes to the same command; sizes across the range decode as specified; off, the action space and every decoded command are unchanged; the `random` producer keeps its meaning (its size components sample the at-rest range).
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [ ] 3.2 [code][local] The slot counts as a setting, as approved in 1.2 (design.md D12, spec `producer-turn-slots`): unset = 64 / 48 / 48 and byte-identical; raised counts keep the default accept policy exact for every list that fits; every row carries the largest bid list and the count past the slots. Verified by tests: an unset world's rows under producer turns equal recorded rows; with raised counts the default policy reproduces the plain auction on a world whose lists exceed 64; the counters on a hand-built overflow.
  - Resources: ≤ 1 core, ≤ 1.5 GB

## 4. The reference member, the teacher and the ceiling

- [ ] 4.1 [code][local] `k5_rf5x_sized` (design.md D8) as a wrapper in `eval/baselines.py`: the three sizing rules, nothing else changed. Verified by tests: `k5_rf5x` and `k5_rf5x_nocap` are byte-identical on recorded rows; with every size forced to one the wrapper equals `k5_rf5x_nocap` on the same states; each rule's size on a hand-built state.
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [ ] 4.2 [code][local] The teacher's stage A (design.md D9): the forecast planner plays the sized member's investment rules and takes sized orders as fixed work at the earliest feasible cycle. Verified by tests: without the rule the planner's rows equal EXP-0159 attempt 4's on two T-hard worlds at horizon 12; under the rule a sized restoration is accepted in its placement cycle where capacity allows; no cycle is unsolved on two T-hard worlds at horizon 12.
  - Resources: ≤ 1 core, ≤ 1.5 GB, `--workers 1`
- [ ] 4.3 [code][local] `C_all` under the rule as answered in 1.3 (design.md D10). Verified by tests: C_buy ≤ C_all on two T-hard worlds at horizon 12; without the rule the bounds equal the recorded ones.
  - Resources: ≤ 1 core, ≤ 1.5 GB

## 5. The read on T

- [ ] 5.1 [code][local] The read's driver and its pre-registration (design.md D11): arms, the neutrality check against EXP-0159 attempt 4's rows, the reading and its reported cells, timing / size / run / recompute with exit markers, resumable. Verified by a dry run at horizon 12 on two worlds (rows, reading marked "not a reading", recompute MATCH) and by the refusals (a filter, a missing pin, a host that is not x86).
  - Resources: ≤ 1 core, ≤ 1.5 GB, `--workers 1`
- [ ] 5.2 [experiment][remote:ccx23] One worker: the full suite (a domain rule changed), then the read (timing, size, run, recompute), then `C_all` for the sized member on the 16 T-hard world-episodes. `/srv/research/tokenomics/experiments/EXP-NNNN-sized-investments/RESULT.md` in plain language first: what the rule is worth for the hand-written stack per regime, the guards, the reported cells, the ceiling's room left; the index row in `experiments/README.md`. The watchdog pulls and deletes on the exit marker; the sweep's state file is written. Done when the director has read the rows.
  - Resources: the cheapest dedicated x86 type that fits; stop 1.5 × the timed estimate inside tranche SI

## 6. The teacher's stage B (only on the director's go after 5.2)

- [ ] 6.1 [code][local] `notes/6.1.md`: investments as variables of the planner's program, with the value given to capacity at the horizon's end and why (design.md D9). Done when the director has answered; no code before that.
  - Resources: ≤ 1 core, ≤ 1 GB, read-only
- [ ] 6.2 [code][local] The reported arm built as answered in 6.1. Verified by tests on two T-hard worlds at horizon 12 (no unsolved cycle; with investments fixed to stage A's the arm equals stage A).
  - Resources: ≤ 1 core, ≤ 1.5 GB, `--workers 1`

## 7. Records

- [ ] 7.1 [code][local] The ADR for the sizing rule and the ADR note for the slot counts in `/srv/research/tokenomics/docs/adr/`; `GLOSSARY.md`; CLAUDE.md's Domain Language (*Investment*, *Restoration*, *Upgrade*) and its Evaluation section for the read's driver; `/srv/research/tokenomics/docs/world-assumptions.md` (the fixed sizes and the sustainable-max ceiling as assumptions, and their removal); `/srv/research/tokenomics/docs/DIAGNOSTICS.md` (the ceiling as a diagnosed cause, the check that shows it). Verified by `openspec validate add-sized-investments --strict` and `scripts/suite/suite.py check`.
  - Resources: ≤ 1 core, ≤ 1 GB

## Workflow follow-up

- rebuild-learned-stack sets the rule on T and V by its own ruling, replays EXP-0159's grid on T, then freezes its teacher read (3.2).
- add-gate-v3's single revision takes the rule, the sized member, the `headroom` setting with the uncapped member, the working-capacity statistic and the slot counts.
- Archive this change after the director's read of 5.2 and the user's report.
