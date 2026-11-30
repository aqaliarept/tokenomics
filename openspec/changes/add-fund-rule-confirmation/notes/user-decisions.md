# User decisions

2026-11-30, after EXP-0143 (`cutoff_spill`: +16.6% / +24.9% delivered units at 12 producers, +21.7% / +35.0%
at 42, every world, ceiling equal to the spill; diagnostic because the worlds had been read before). The
director asked what to do with the fund rule and offered: confirm on fresh worlds; adopt at once; design an
adaptive rule or a fund agent; leave the rule. The user chose **"Подтвердить на свежих мирах"**, and
**"Push + archive"** for EXP-0143.

The option as shown to the user: a registered read on new worlds plus the gate's worlds, both stacks, today's
rule against the spill; about a day and 15–20 vCPU-h; then an ADR and the user's decision on adoption, knowing
how the gate's reference moves.

Director's decisions in this plan (not the user's words): no ceiling arm; the gate part is the two stacks on
development gate worlds, not the roster's baseline (that belongs to adoption, gate v3); the read records
events and replaces the event store's separate verification slice; the deciding stack is the deployed learned
stack, with the bar required not to be harmed.

## 2026-11-30, later: the run is cancelled

After the director traced the fund's history (the 2025 emulator gave an order its whole share; the fixed cost
that caps it dates from 2026-06-14), the user decided to restore the original mechanism ("Ок, тогда давай
восстановим изначальный цикл") and, asked what to do with this read of the spill rule, chose **"Отменить"**:
the spill rule is no longer a candidate for adoption.

State: tasks 1.1 and 1.2 are done and committed (the driver, v34, the third reserved-seed tier with source
`m6_fund`); task 2.1 is not run and no worker was created. The fresh worlds of atlas `m6-fund-v1` were never
played and stay reserved. The change stays open and parked: when add-budget-first-fund-diagnostic has read, the
director revises it to confirm the restored mechanism on these same fresh worlds (v34 has no data and is
re-frozen then).
