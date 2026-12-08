# Assumptions and simplifications of the test worlds

Audit of 2026-11-30 (director, at the user's request). Every world the experiments and the gate play comes from
`build_family_config` (`tokenomics/tokenomics/eval/families.py`), on which `build_world`
(`eval/world_space.py`) applies its levers. The lists below say what is true of **every** such world.

Sources: the generator and domain code as read on 2026-11-30 (line numbers are of that date), and counts over the
144 world configurations recorded in EXP-0144's dataset (EXP-0139's selection: 96 worlds at 12 producers, 48 at
42). "Counted" marks a statement checked on those 144; the rest is from the code.

"Generator" means the configuration format and the domain can already express more, so relaxing it is a change of
the world generator. "Domain" means the simulation itself cannot express more.

## 0. Principles of the domain (not simplifications, not to be relaxed)

The user's ruling of 2026-11-30: **tokens are used for distribution only, never for accumulation.** This is the
core constraint of the domain, as *Token* in CLAUDE.md's Domain Language says: a token is a demand signal, fresh
tokens are emitted every cycle, the tokens on an accepted order are burnt, the fund starts every cycle anew, and a
producing agent keeps nothing of what it is paid (`funds` is a record, not a balance). No proposal may add a
balance that a producer, the fund or anyone else carries from one cycle to the next. Signals computed from past
cycles (a held cut-off price, averaged receipts, the market view) are not accumulation.

One carry-over stays, by the user's decision of 2026-11-30: a consumer order that is rejected returns its tokens to
the consumer (`domain/system.py:884`, `domain/consumer.py:71-81`), and the consumer's next order carries its new
share plus that refund. It is the only one; it is not a precedent for a producer or fund balance.

## 1. Structure of production

| Assumption | Value | Fixed by | Where |
|---|---|---|---|
| Chain levels | exactly 3 in every world (raw, intermediate, final); counted | generator (`DEPTH = 3`) | eval/families.py:113, 382 |
| A producer's chain level | each producer sits in one level and makes only that level's products; a third of the producers per level; counted | generator | eval/families.py:408 |
| Inputs per recipe | raw: none; intermediate and final: exactly one input, quantity 1, from the level directly below; counted (1,872 input edges, all quantity 1) | generator | eval/families.py:385-390 |
| Shape of the recipes | parallel chains without joins: product i of a level takes product i of the level below | generator | eval/families.py:385-390 |
| Recipes per product | one; a second is rejected | domain | domain/config.py:291-292 |
| Capacity types | one per producer and per recipe; one type per chain level (`capacity-0/1/2`), shared by all producers of the level; counted | generator | eval/families.py:383-385, 395 |
| Capacity per unit of product | 2 to 6 units; counted | generator | eval/families.py:385 |
| Makers per product (fanout) | 2 or 4 at 12 producers; 2, 4, 7 or 14 at 42; or dense (every producer of a level makes all 4 products); counted | generator | eval/families.py:205-209; eval/world_space.py:83-86 |
| Strong and weak producers | capacity 80 to 140 or 8 to 20; 60% strong | generator | eval/families.py:376, 397-398 |

## 2. Sizes

| Assumption | Value | Fixed by | Where |
|---|---|---|---|
| Producers | 12 or 42 only | generator | eval/world_space.py:78, 201-205 |
| Products | 12 at 12 producers; 42, or 12 when dense, at 42; counted | generator | eval/families.py:116, 158-160 |
| Consumers | 3 at 12 producers, 11 at 42, times the consumer lever (0.5 to 8) | generator | eval/families.py:181-183, 441-453 |
| Gate registries | v1 / v2: `sparse_wide`, fanout 2 only; the v3 draft adds loaded worlds at 12 and wide-choice worlds at 42 | generator | eval/registry.py:88-116 |

## 3. Investments

| Assumption | Value | Fixed by | Where |
|---|---|---|---|
| Product an investment needs | restoration, upgrade and inventory expansion of a producer all need the same raw product; counted for restoration and upgrade | generator | eval/families.py:399-419 |
| Who makes it | raw producers; a raw producer may be its own supplier (a third of all producers; counted); for an intermediate producer the product is also its recipe input (counted) | generator | eval/families.py:399, 408 |
| Size and time | **a stated rule of the world since 2026-12-07 (rebuild ruling 41, the user's decision; the implicit-limits audit's A1 and A6): one unit of each investment kind per order, one open order per kind.** No build time (the effect applies when the order completes, possibly in the same cycle). Consequence: degradation is a share of max capacity and one restoration returns a fixed amount, so a producer cannot hold a max above 100 × `restores` / degradation % (the sustainable max). Why it stays: with this rule the hindsight ceiling `C_all` (R's capped play) serves 97.6 to 99.2% of the consumer units ordered on seven T-hard worlds, the four with most producers at the sustainable max among them; lifting the one-unit bound adds 0.26 to 1.37% (table below). A sizing rule is written and parked (`openspec/changes/add-sized-investments`). **The cost of passing the sustainable max without restoring more** (EXP-0161, rebuild rulings 43 / 47; 16 T-hard world-episodes under `headroom`, the reference planner with its upgrade refusal off against on, same orderer): units −2.6% (makeable_split) and −10.4% (MWWk), upgrades +23% / +42%, restorations unchanged, working capacity at the end 0.81 / 0.75 of the refusing planner's (mean of per-world ratios, the same capped at 1): an upgrade past the sustainable max raises max capacity, not what the producer can work, and its cost is real under the fixed restoration | domain | domain/order.py:139-142; domain/system.py:861-866 |
| Costs | restoration 20 to 50, upgrade 20 to 50, expansion 20 to 40 tokens: constants per producer | generator | eval/families.py:405-419 |
| Inventory | intermediate and final producers only (limit 20 to 40 units, then expandable); raw producers hold nothing and buy only investments; counted | generator | eval/families.py:410-420 |
| What is held | bought inputs only; products are made to order, no finished stock | domain | domain/producing_agent.py:217-228 |
| Degradation | 3 to 7% of max capacity per cycle before the heterogeneity lever (1 to 10% counted); capacity starts at max | generator / domain | eval/families.py:403 |

**The one-unit rule against the hindsight ceiling** (2026-12-07, local solves of `C_all` on R's capped play; R and the
teacher (`forecast|mean|5|0.5`) from EXP-0159 attempt 4 under `headroom`; shares of the consumer units ordered):

| T-hard world | `C_all`, one unit per kind and cycle | lifted | gain | `C_all` / ordered (one unit / lifted) | teacher / ordered | R / ordered |
|---|---|---|---|---|---|---|
| calm-021 (A1) | 6,707 | 6,799 | +1.37% | 97.6% / 98.9% | 84.1% | 79.1% |
| calm-044 (A1) | 8,590 | 8,663 | +0.86% | 98.1% / 99.0% | 90.7% | 85.6% |
| calm-069 (A1) | 7,577 | 7,617 | +0.52% | 98.9% / 99.4% | 90.1% | 86.9% |
| shocked-307 (A1) | 6,355 | 6,382 | +0.42% | 99.1% / 99.5% | 94.3% | 87.0% |
| calm-040 | 17,635 | 17,737 | +0.58% | 98.9% / 99.5% | 92.9% | 84.3% |
| calm-010 | 27,254 | 27,325 | +0.26% | 99.2% / 99.5% | 92.6% | 89.4% |
| shocked-258 | 27,135 | 27,292 | +0.58% | 99.0% / 99.5% | 90.4% | 86.5% |

The ceiling relaxes the auction, tokens, order life and the one-open-order rule, so it cannot show what more
capacity would buy a real stack's imperfect coordination; what the teacher leaves is in which investments are made
and when, and in the chain's coordination (rebuild ruling 41).

## 4. Demand

| Assumption | Value | Fixed by | Where |
|---|---|---|---|
| What consumers order | final products only, from a window of 2 products (4 when dense) | generator | eval/families.py:212-220, 423-428 |
| How often | exactly one order per consumer per cycle | domain | domain/consumer.py:74-81 |
| Tokens on an order | the consumer's whole balance: its equal share of the emission plus refunds, whatever the quantity | domain | domain/consumer.py:74-81 |
| Reaction | none: demand is a script; a consumer does not react to prices, to failures or to its own unfilled orders | domain | domain/consumer.py |
| Shapes | cyclic (calm gate worlds), independent draws, drift, burst, moving hit, seasonal, switch | generator | eval/families.py:432-434; eval/world_space.py:88-91 |

## 5. Tokens and the fund

| Assumption | Value | Fixed by | Where |
|---|---|---|---|
| Emission | 4,400 per cycle at 12 producers, 15,400 at 42 (counted); not adjusted for the load, the number of consumers or capacity | generator | eval/families.py:186-188 |
| Split | half to the fund, half to the consumers in equal shares | domain | domain/system.py:711-717 |
| No accumulation | a principle, see section 0: the fund is reset every cycle; a producer keeps nothing of what it is paid | domain | domain/system.py:712; domain/order.py:129-136 |
| Input cost | `replenish_cost_per_unit` 2 to 6 tokens, a constant per producer | generator | eval/families.py:417 |
| Fund share signal | new world sets (from the rebuild's T and V on): `spend_receipts` with `fund_use = asked`, each producer's budget by averaged receipts times the share of recent cycles it asked, with a 0.10 equal floor (ADR-0076, 2026-12-08); `spend_cutoff` (ADR-0068) and today's split stay on the world sets, registries and gate worlds that set them | world setting `fund_mechanism` | domain/budget_first.py |

## 6. Time

| Assumption | Value | Fixed by | Where |
|---|---|---|---|
| Order lifetime | TTL 2 in every world; reservations share it | generator (1 to 10 allowed) | domain/config.py:18-19 |
| Production | no duration: a bid whose inputs are in stock completes in the cycle it is accepted | domain | domain/producing_agent.py:921-926 |
| Delivery | no transport; delivered inputs are usable from the next cycle | domain | domain/system.py:872-874 |
| Horizon | 100 cycles (200 in some reads at 42 producers) | harness | env/aec_env.py:89 |
| Start | capacity at max, empty inventory, no open orders | domain | domain/producing_agent.py:238-239 |

## 7. Shocks

| Assumption | Value | Fixed by | Where |
|---|---|---|---|
| Kinds | capacity hit and producer outage; supply-link cut, demand surge and fund shock are declared and not implemented | domain | domain/shocks.py:34-44 |
| Profile `shocks-i` | hits: one per 6 producers, 30 to 60% of current capacity; outages: one per 12 producers, 3 to 6 cycles; onsets in cycles 21 to 90 | generator | eval/registry/shock_profiles_v1.json |
| A hit | lowers current capacity, never max capacity | domain | domain/system.py:540-552 |

## 8. Other

| Assumption | Value | Fixed by | Where |
|---|---|---|---|
| Orders | all or nothing: a partly delivered order counts as lost | domain | domain/order.py:285-300 |
| Population | no producer enters or leaves; the episode ends when a product can no longer be made | domain | domain/system.py:999-1004 |
| Holding cost | only in the training reward, not in the economy | env | env/aec_env.py:57-81 |
| Units | integers | domain | domain/common.py |
| Input ask per cycle | at most the producer's `max_replenish` units of one input per ask (configured per producer; default its inventory limit; 8–14 on the T worlds). **Unstated until DIAGNOSTICS 54** (EXP-0159 attempt 3: the planner's asks sat at it, 85–98%, and the hindsight ceiling's room above the planner was this cap). The user ruled it an action limit, not a world rule (2026-12-07, rebuild ruling 37); removed under the opt-in `replenishBound: headroom` (ADR-0074): an ask is then bounded by the buyer's inventory headroom, its budget and its suppliers. Today's encoding stays the default | env (action encoding) | env/decode.py `decode_producing`; ADR-0025, ADR-0074 |

## What it costs to relax

**The generator only (the domain already supports it):** several capacity types per producer and per recipe;
recipes with several inputs, input quantities above 1, joins and uneven depth (`config/phase1.json` and
`eval/fixtures.py` already hold such worlds for tests); more or fewer than 3 chain levels; producers that span
levels; separate products for restoration, upgrade and expansion, made at other levels; consumers that order
intermediate products; inventory for raw producers; an order lifetime other than 2; an emission tied to the load.

**New domain code:** production, delivery or investment lead times; finished-goods stock; partial delivery;
consumers that react or place several orders; investment orders above one unit; the three unimplemented shock kinds; producer entry and exit.

## Direction set by the user (2026-11-30)

In this order; nothing below is planned as a change yet.

1. **First, the present worlds.** Every problem on them is identified before the worlds are made richer.
2. **Then a richer structure** (the generator; the domain already expresses it, `config/phase1.json` holds a join
   and investments bought across producers, and recipes may be circular across producers, ADR-0025):
   - **A closed economy.** Raw producers buy the equipment they extract with: an investment needs a product made
     further down the chain, so what the chain makes flows back to its start. Today every investment needs one raw
     product, a raw producer may supply itself, and nothing an intermediate or final producer makes goes anywhere
     but forward. (The director's reading of "equipment": a composite product. To be confirmed when the change is
     written; that an investment may name a composite product is to be proved on a test world.)
   - A more complex dependency graph and complex recipes: several inputs, quantities above 1, joins, uneven depth.
   - Producers with several recipes and several capacity types. This wakes the auction's one price over all capacity
     types (ADR-0068, open rule question).
   - **One recipe per product stays.**
3. **Then finished-goods stock:** a producer may make a product without an order and hold it. New domain code and an
   ADR (today products are made to order only, `domain/producing_agent.py:217-228`).

4. **The order lifetime as a parameter of the action** (added by the user the same day, with a correction of the
   director's first reading: not a world setting; its place in the order is not set). The user's words: "Срок жизни
   должен быть не настройкой, а параметром действия. Тоесть если полуфабриката не хватает для создания срочного
   заказа то производитель может создать заказ с низким ттл." A producing agent chooses the TTL of each order it
   places: when an input product is missing for an urgent order, it can order that input with a low TTL. Orders
   then differ in TTL, consumers' orders too.
   - **What exists:** an `Order` carries its own `ttl`, the event record stores it per order, and a supplier already
     sees the remaining lifetime of every routed sub-order (ADR-0061).
   - **What is missing:** the TTL on the producer's command (per input request and per investment request), within a
     world maximum; a reservation that follows its order's lifetime instead of the producer-wide constant
     (`domain/producing_agent.py`, six comparisons; `domain/system.py:449, 465` hand one world value to every order
     and producer today); the action space of the env adapter and a head of the learned producer for it.
   - New domain code and an ADR; `System.__init__` is pinned by v32 and v33, so it comes with the fold of ADR-0068
     point 4 or as a subclass. The hand-written planners keep the world's default lifetime.
   - Confirmed by the user on 2026-11-30: a consumer is not an agent, so a consumer order's TTL comes from the
     demand schedule (urgent and patient orders); the world still sets the default and the largest lifetime.

5. **Partial delivery, units as a measure, and a learned acceptance policy** (the user, 2026-11-30, after
   EXP-0146's diagnosis that the expired orders are the large cheap ones). His words: "Логично было бы строить
   частичную доставку, и метрикой сделать не только количество полностью поставленных заказов но и количество
   единиц. Тогда сплит заказов который был исключен ранее приобретает смысл. Плюс производитель должен иметь
   обученную политику того какие заказы брать в работу и какие принимать с аукциона со штрафом приема заказов и
   последующим их невыполнением."
   - **Partial delivery:** an order that is delivered in part counts for its delivered units. Today a failed part
     sinks the whole order (`domain/order.py`, `complete_cycle`), though the order already keeps `accepted_qty`,
     `completed_qty` and `failed_qty` per sub-order. New domain code and an ADR.
   - **Measures:** units delivered beside orders delivered in full.
   - **Order splitting** by the ordering agent becomes worth deciding again (EXP-0066 read `whole_suffices` under
     the all-or-nothing rule; both stacks route every order whole today).
   - **A learned producer policy** for which bids to accept at the auction and which accepted orders to work first,
     trained with a penalty for accepting an order and then not making it. The decision points exist (the accept
     turn, ADR-0062); the penalty is a new reward term in the env layer; the hand-written stack is not changed.

## Which of these bear on the present findings

- **Consumer prices carry no preference.** Every consumer spends its whole equal balance on one order, so the
  price per unit only reflects the order's size. The price signal the fund's split follows starts there.
- **One input per recipe, no joins.** A producer never waits for one of several inputs; derived demand is a
  product's demand times one. Coordination across inputs is untested.
- **Every investment needs one raw product, one unit, at once.** Restoration, upgrade and expansion compete with
  input orders for the same raw suppliers (EXP-0144: investment bids accepted at about 36 tokens per capacity unit,
  input bids at about 2.7).
- **Raw producers buy nothing but investments.** Under the budget-first fund they leave two thirds of their
  budget unspent (EXP-0144). Under plain receipts the share of the whole fund never spent is 22–25% for R and the
  present teacher on T, nearly all in the raw tier (EXP-0165); under the rule of ADR-0076 (`fund_use = asked`)
  9–11%, the investing stage-B teacher still 22% (EXP-0167); under `spend_cutoff` 6–8%.
- **No lead times and no finished stock.** The only delay in the chain is the cycle between a delivery and its
  use, so the order lifetime of 2 against 3 chain levels is the binding calendar (EXP-0141, EXP-0142).
- **The emission does not follow the load.** Tokens per unit of demand differ between worlds by construction.
