# ADR-0063: The order TTL cap rises from 4 to 10 for a reported limit case

Status: accepted (user request 2026-11-29, "Добавь TTL 10 ради эксперимента"; change `add-supply-cause-by-ttl`
task 1.1)

## Context
The order TTL is a world setting (add-m4-orderer-redesign task 7.12): `Config.order_ttl`, default 2, validated
in `[1, MAX_ORDER_TTL]` with the cap at 4. The cause read of `add-supply-cause-by-ttl` (design.md D1) plays
EXP-0139's 12-producer episodes at TTL 2, 3 and 4. The user asked on 2026-11-29 for TTL 10 as well: a limit case
where an order lives eleven cycles, so time cannot be what stops the three-step supply chain. Its tables are
reported and decide nothing.

## Decision
- `MAX_ORDER_TTL` in `tokenomics/tokenomics/domain/config.py` becomes 10. Only the validation bound changes.
- The default TTL stays 2. No gate world, registry, roster or packaged config sets a TTL; nothing sets one above 4.
- The supply observer (`eval/supply_trace.SupplyObserver`) keeps 8 cycles of history by default, which every
  earlier read used. The history length is a constructor parameter; `history_cycles_for(ttl)` gives
  max(8, TTL + 2), 12 at TTL 10. With the default 8 at TTL 10 the observer reports `history_missing`
  (task 1.1 notes), so a read at TTL 10 must pass the longer history.

## Consequences
- Every default path is byte-identical: the goldens and `tests/test_domain_*` pass unchanged, and every pinned
  pre-registration (v21 to v31) still matches its pin (no fingerprint covers `domain/config.py` or
  `eval/supply_trace.py`).
- A TTL above 4 widens the order and reservation lifetimes the env encodes (`order_lifetime` = TTL + 1 slots).
  The stacks were built at TTL 2 and are not rebuilt; at TTL 10 they read lifetimes far outside what they saw.
  This is a property of the read, not of this ADR.
- Not decided here: any change of the default TTL (the user's call).
