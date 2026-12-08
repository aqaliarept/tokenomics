# ADR-0074: An input ask is bounded by the inventory headroom, not by `max_replenish` (opt-in `replenishBound`)

Status: **accepted** — the user decided on 2026-12-07 that `max_replenish` is an action limit, to be removed (rebuild
ruling 37); the encoding approved by the director (5139ae97 and the director's reply relayed by the superviser).
Supersedes ADR-0025's per-ask cap clause, under the setting only.

## Context
- Decode reads each input ask of a producing action as `round(min(raw, B) / B × max_replenish)` (B =
  `ACTION_LOGIT_BOUND` 10, box [−B, B]), then scales the asks down to the inventory headroom when their sum exceeds it
  (ADR-0025). `max_replenish` is a per-producer configuration value (default: the inventory limit).
- DIAGNOSTICS 54 (EXP-0159 attempt 3): the forecast planner's asks sit at `max_replenish` (85–98%), and the hindsight
  ceiling C_buy, which has no such cap, falls to within 2% of the planner once the cap is added to it. The room the
  ceiling showed was the cap. The user ruled it an action limit, not a world rule: an input ask is limited only by the
  buyer's inventory room, its budget and its suppliers.

## Decision
1. **An opt-in setting `replenish_bound`** (configuration `replenishBound`): `max_replenish` (the default, today's
   encoding; stored unset) or `headroom`. Unset, it is left out of `config_digest`, the checkpoint economy fingerprint
   and the stored world JSON, so every existing path is byte-identical. Set, it is part of the economy fingerprint
   (a headroom checkpoint is its own economy) and of the stored world (an event replay reads it).
2. **The scale is unchanged.** In both bounds an ask is `round(raw / B × max_replenish)`: raw = B is one
   `max_replenish`. Records and fits made under the cap mean the same asks under the setting.
3. **Under `headroom` the producing action's replenish components range over [−B, K·B]**, K =
   `REPLENISH_SCALE_MAX` = 64 (the 3 investment toggles keep [−B, B]); decode clips raw at K·B.
4. **The enforcement point is decode's joint headroom rule** (ADR-0025's largest-remainder scaling to exactly the
   headroom). `ProducingAgent.handle_cmd` does not check an ask against the headroom; each hand-written planner's own
   program bounds its asks. A test shows no decoded command exceeds the headroom in either bound
   (`tests/test_replenish_bound.py`). Budget and suppliers bind downstream in the domain, unchanged.
5. **K is watched, not trusted.** Under the setting the env counts every input ask whose raw component reaches K·B
   (before the headroom rule): episode statistics `replenish_edge_asks` / `replenish_edge_units` (`aec_env.EDGE_STATS`),
   written under the setting only. Zero is expected; any other count is named in the run's record. K = 64 is 3× the
   largest single purchase (one buyer, one input, one cycle) of the ceiling's C_buy solutions on the three worlds
   examined (20.3× `max_replenish`); the 16-world check runs inside EXP-0159 attempt 4.
   **Where a learned head's watch reads (rebuild ruling 66, 2026-12-08):** a level head (`train/rb_dagger_level.py`)
   predicts the level, not the ask; its decode subtracts the position (ask = max(0, level − stock − inbound)) and the
   K bound applies to that ask (action = min(K, ask / `max_replenish`) · B), so the student's edge watch counts asks at
   K, not predicted levels above K (the level is uncapped). The env's own counts above are unchanged.
6. **The `random` producer keeps its meaning:** its replenish components sample the legacy range [−B, B] in both
   bounds, from the same generator, so its episodes are today's (tested); a uniform draw over [−B, K·B] would ask about
   32 × `max_replenish` on average.

## Consequences
- The hand-written reference gains an uncapped member (`k5_rf5x_nocap`); the planner teacher drops its `ask_cap`
  under the setting (rebuild ruling 37, steps 2–3).
- A learned head that emits asks must be able to reach above B under the setting; heads fitted under the cap read the
  same scale.
- `max_replenish` stays a configuration value, the action's unit and an observation feature.

## Considered options
- A K tied to each producer's live inventory limit: the box would change during an episode.
- Rescaling raw ∈ [−B, B] to the headroom: changes the meaning of every recorded action.
- Removing `max_replenish` from the configuration: it is the unit of every recorded action and an observation feature.
