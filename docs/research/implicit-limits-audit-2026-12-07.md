# Implicit limits in the domain, the env adapter and the generator

Audit of 2026-12-07 (director, at the user's request, after `max_replenish` was found to cap every input ask;
rebuild-learned-stack ruling 37). It adds to `docs/world-assumptions.md` (2026-11-30), which covered the generator
and the domain but not the layer that turns actions and observations into domain commands.

**Method.** Three read-only sweeps (the domain; the env adapter and the learned stack's encodings; the generator and
the hand-written policies), then every finding below checked by the director against the quoted lines at commit
`5139ae97`. "Measured" marks a number taken from a play or a configuration on that commit's clean tree; the rest is
read from code. Paths are under `/srv/research/tokenomics/tokenomics/tokenomics/`.

**The kind of limit looked for:** a constant, a default, a rounding rule or a fixed number of slots that bounds a
quantity or a choice for every policy, is not a stated rule of the economy, and does not move when a lever loads the
world or when the economy grows within an episode.

## A. Limits of the world that bound every stack

| # | Limit | Where | Scales with load or growth | State on T-hard (measured) |
|---|---|---|---|---|
| A1 | **Restoration restores a fixed number of units; degradation is a share of max capacity.** One restoration at a time, so a producer cannot hold a max above about 100 × `restores` / rate. | `domain/producing_agent.py:288, 418`; `eval/families.py:403-404` | `restores` × capacity scale only; not with upgrades | Max at the end is 0.28 to 0.60 of the summed sustainable max on 6 worlds (reference and teacher). Not binding in total at horizon 100; it is why the share of capacity in working order falls as a stack upgrades. `k5_rf5x` refuses an upgrade past it (`eval/baselines.py:447`). |
| A2 | **Inventory limit and its expansion step.** Limit 20 to 40 units at reset, step 15 to 25, one expansion at a time; one pool for all of a producer's inputs; in-flight asks count against it. | `eval/families.py:415-419`; `domain/producing_agent.py:359, 431` | No lever touches it (capacity scale, consumer and quantity multipliers leave it alone) | Limit 20–40, step 15–25 on every world read. With the per-ask cap removed this is the next bound on an ask. |
| A3 | **The inventory limit is not checked by the simulation.** `handle_cmd` and delivery never read it; the decode's joint headroom rule and each planner's own program apply it. | `domain/producing_agent.py:361-408, 456`; `env/decode.py:112-126` | – | A stated rule enforced only in the adapter, as `max_replenish` was. |
| A4 | **Accept-turn slots: 64 bids, 48 reservations, 48 pending claims per producer and cycle.** Under producer turns a bid past the 64th by price is declined, for any stack, the default accept policy included. | `domain/producing_agent.py:144`; `env/producer_turns.py:164, 191`; counted in `env/aec_env.py:488` | Fixed | Largest bid list 57 and 47 on `calm-010` and `calm-009` with `makeable_split` (23 and 19 with MWWk), reservations up to 40; nothing past the slots. Close at 12 producers; not measured at 42. |
| A5 | **Degradation is at least one unit per cycle, and the capacity spread clamps weak producers to capacity 1.** A producer with max 1 loses all of it every cycle; a recipe needs 2 to 6 units per product unit. | `domain/producing_agent.py:288` (`ceil`); `eval/families.py:202, 274` | Worse at a low capacity scale (112 of 178 v3 registry records are below 0.5) | Producers with max ≤ 10 at reset: 3, 1, 2, 4, 0, 5 of 12 on six worlds, losing 12% to 100% of max per cycle against a nominal 3 to 7%. |
| A6 | **Upgrade and expansion steps are constants, one order of each kind at a time** (listed 2026-11-30 as "one unit per investment order"). Growth is linear, at most one step per cycle. | `domain/producing_agent.py:366-371, 424-431` | Upgrade step × capacity scale; expansion step no | Max capacity grows about 7 times in 100 cycles on T-hard through these steps. |
| A7 | **`max_replenish` is a bare draw of 8 to 14 units, untouched by any lever**; unset, it falls back to the inventory limit at reset. | `eval/families.py:416`; `env/spaces.py:494` | No | Removed by ruling 37 (opt-in). The fallback goes with it. |

## B. Rules an agent cannot influence

| # | Rule | Where |
|---|---|---|
| B1 | A producer's order is funded once: its tokens are its bid for its whole life, it cannot be re-priced or cancelled, and it holds its slot (one investment per kind) or its headroom until it resolves. | `domain/order.py:215-216`; `domain/system.py:284-285`; `domain/producing_agent.py:368-369` |
| B2 | Under budget-first a producer's budget is spread over its asks by configured costs times quantity; no policy sets the price of one ask against another (the fund turn is inert). The heterogeneity lever spreads restoration and upgrade costs but not expansion or input costs. | `domain/budget_first.py:89`; `eval/families.py:278-279, 417, 419` |
| B3 | An ordering agent must route the whole of every order it holds in every cycle; it cannot hold quantity back for the next cycle. Tokens follow quantities, so every part of an order has the same unit price. | `domain/ordering_agent.py:94, 124`; `env/allocator.py:64` |
| B4 | At a producer's auction carried reservations take capacity before any new bid, and bids of equal price are served in routing order, so the ordering agent that acts first wins ties. | `domain/producing_agent.py:893-894, 926` |
| B5 | A zero share in the budget split leaves a small ask unfunded, and a producer whose held cut-off price is 0 gets a budget of 0. | `domain/budget_first.py:52, 68, 142-143` |

## C. Limits of the learned stack's encodings (not rules of the world)

| # | Limit | Where |
|---|---|---|
| C1 | **The rebuilt stack's turn heads have a normaliser that is never fitted.** `rb_imitation` fits the producer's and the orderer's trunk normalisers only; the turn heads' stays the identity with the clip at 5, so every `log1p` column of a bid or claim row reads the same above about 147 units or tokens. A defect. | `train/m6_gnn.py:623`; `train/rb_imitation.py:526-530` |
| C2 | Every feature is clipped at 5 scales of a normaliser fitted once on training records; columns that are not log-scaled saturate early in a growing economy. | `train/m6_gnn.py:285, 331` |
| C3 | The replenish head is a sigmoid of the fraction of `max_replenish`, and the imitation label is clipped to [0, 1]; a learned producer cannot ask above the cap whatever the env allows. | `train/m6_gnn.py:552, 844`; `train/m6_imitation.py:449` |
| C4 | The flat observations (`env.observe`) clip at 10 times references taken from the configuration at reset. The M6 and rebuilt networks do not read them. | `env/spaces.py:40, 515-518`; `env/encode.py:93` |

## D. Limits of the hand-written policies (properties of a policy, not of the world)

| # | Rule | Where |
|---|---|---|
| D1 | Input asks are capped at the fund figure divided by the configured input cost (358 to 1,090 units per cycle at 12 producers). Hidden behind `max_replenish` today; it will bind first on the uncapped member. Against ADR-0068's wording that a configured cost never caps a quantity. | `domain/producer_planner.py:177-178`; `eval/baselines.py:381-382` |
| D2 | The input stock target is 3 units, absolute; buy-ahead is k cycles of the producer's own recent completions. | `domain/producer_planner.py:19, 184-187`; `eval/baselines.py:299-300` |
| D3 | Restoration only under 60% of max or under demand pressure; pressure counts consumer orders of declared products, so raw and intermediate producers read 0. | `domain/producer_planner.py:98, 121`; `domain/metrics.py:212` |
| D4 | MWW and MWWk never split, and give weight 0 to a producer with capacity but no input stock. | `eval/rotation_routers.py:74, 165-167` |

## What the director does with it

- **A1, A2, A5, A6 are questions about the world for the user.** They are put with numbers from EXP-0159 attempt 4
  (the uncapped planner): units cut by the headroom rule, producers at their sustainable max, weak producers' share of
  what is made.
- **A3:** the ADR of ruling 37's setting names where the limit is enforced, with a test.
- **A4:** every run reports the largest bid list and the count past the slots; the slot counts are raised before any
  42-producer read under producer turns if a list passes 48.
- **C1 is fixed before the next fit; C2 and C3 before DAgger** (stage 3b).
- **D1:** the uncapped reference member drops the cost cap too, or reports how often it binds.
- B1 to B5 are recorded; B2 is the parked question of price signalling between buyer and supplier.
