# Glossary: the language of the experiments, the readings and the reports

One word, one meaning. This file is the source for the vocabulary of experiments, measurement, learning, the gate
and reports, and for the Russian words used in chat with the user. The vocabulary of the simulated economy itself
(token, cycle, capacity, order, cut-off price, system death, …) is defined in [CLAUDE.md](CLAUDE.md) under
*Domain Language*; section 12 gives its Russian words.

Rebuilt on 2026-11-30 from `experiments/HISTORY.md` and the records EXP-0001 to EXP-0145. Old experiment records
are frozen and keep their words; section 2 maps them.

## 1. Rules of use

1. **One name per thing.** Use the name in bold. The names under "also seen as" are for reading old records, not
   for writing new text.
2. **A word from section 2 is never used bare.** Write the qualified form given there ("hindsight baseline",
   "hand-written stack", "atlas bar"; never "the bar").
3. **Label values stay in code form** (`lever`, `matches_patch`, `cap_is_cause`), with the plain meaning beside them
   the first time. They are never translated or paraphrased as if they were ordinary words.
4. **A threshold is called a threshold or a line**, with its number. Not a bar, a floor or a ceiling.
5. **Design-decision numbers** (D1, D7, ruling 6) are written with their change: "add-gate-v3 D2". The same number
   means something else in another change.
6. **Russian chat** uses the Russian column of sections 3 and 12. No second translation is coined.
7. **A new term, arm name, label or abbreviation** is added here in the commit that first uses it. A term whose
   meaning changes gets a new name; the old one is listed as retired.
8. **An inconsistency** found in a live document (a plan, a spec, an ADR draft, CLAUDE.md, a `RESULT.md` not yet
   pushed) is fixed in that document. Frozen records are left alone.

## 2. Words with several meanings

| Word | Meanings found in the records | Write instead |
|---|---|---|
| bar | (a) the gate's best-of-roster reference; (b) the atlas reference on one world; (c) `entity_planner+mpc_search`, arcs 1 to 11; (d) `k5_rf5` + MWWk in the M6 reads; (e) the M4 / M5 training normaliser B_we; (f) any threshold | (a) **hindsight baseline**; (b) **atlas bar**; (c) **reference bar** (historical); (d) **hand-written stack**; (e) **training bar B_we**; (f) "threshold" or "line" |
| floor | (a) 3 SE of a paired difference; (b) the atlas per-world floor; (c) the mining admission rule; (d) the search's default router; (e) a minimum count of worlds, seeds or forks; (f) the equal part of a fund share | (a) **noise floor**; (b) **atlas noise floor**; (c) **mining noise floor** (historical); (d) "the search's default router"; (e) "minimum"; (f) "equal floor of the share" |
| gate, gates | (a) the registry + roster + verdict harness; (b) the promotion check of arcs 1 to 11; (c) a decision only the user makes; (d) the producing agent's three investment toggles; (e) a check before the next ladder step | (a) **the gate**; (b) **promotion gate** (historical); (c) **human gate**; (d) **investment gates**; (e) "check" |
| ceiling | (a) the 0.95 fill threshold of the gate's headroom check; (b) the analytic bound C on a world's units; (c) the fund rule `all_asks` | (a) "saturation threshold"; (b) **ceiling C**; (c) "`all_asks` (ceiling)" |
| headroom | (a) how much a world allows beyond the atlas bar (Domain Language); (b) the gate's median-fill check; (c) free room in a producer's inventory; (d) H1 of the fork audit | (a) **headroom**; (b) **headroom check**; (c) "free inventory room"; (d) "single-change gain H1" |
| closure | (a) the share of a mined gap a retrained candidate recovered; (b) the share of the stack gap one role swap closes | (a) **mined-gap closure** (historical); (b) **closure (role attribution)** |
| gap | (a) reference bar − champion on a mined world; (b) G = Σ (T − S) in role attribution; (c) RR − TR in the decoder check; (d) learned − hand-written units | (a) **mined gap**; (b), (c) name both sides; (d) **edge** |
| replay | (a) retraining on archived tasks; (b) playing an earlier experiment's jobs again; (c) re-running the domain on recorded decisions; (d) playing at fresh draw keys | (a) **curriculum replay** (historical); (b) **job replay**; (c) **event replay**; (d) **re-key** |
| twin | (a) the same world without its shocks; (b) the same job played without the record or observer | (a) **shock-free twin**; (b) **unrecorded twin** |
| screen | (a) the gate's roster-only run that freezes a registry; (b) the atlas's one-episode pass; (c) the bar-only stage that selects fresh worlds | (a) **gate screen**; (b) **atlas screen**; (c) **screening stage** |
| pilot | (a) the ES pilot of M4 / M5; (b) the cheap pre-screen of gate v3; (c) M6's Stage 1 RL pilot | name it: "ES pilot", "gate pilot", "RL pilot" |
| probe | (a) a small targeted measurement; (b) the gate's capacity retune probe; (c) the ES gradient probe; (d) the fork audit's predictors | "representability probe", "retune probe", "gradient probe", "predictor" |
| step | (a) a step of a ladder; (b) the ES perturbation size σ; (c) a parameter step along a direction | "ladder step", "perturbation size", "parameter step" |
| price | (a) cut-off, entry and accepted prices (Domain Language); (b) what a longer order lifetime adds | (a) as in Domain Language; (b) **price of the lifetime p(T)** |
| prize | (a) a hindsight bound over delivered units (EXP-0140, EXP-0141); (b) a rule's gain over today's rule (EXP-0143 on) | (a) "bound share"; (b) **prize** |
| level | (a) the label `level`; (b) final / intermediate / raw; (c) a depth in a recipe | (a) `level`; (b) **chain level**; (c) "recipe level" |
| budget | (a) a producer's share of the fund in a cycle; (b) compute allowed to a change; (c) the capacity an auction starts with | (a) **budget**; (b) **tranche**; (c) "auction-start capacity" |
| cap | (a) the withdrawn planner rule of EXP-0144; (b) the upgrade limit of `rf4` / `rf5`; (c) the largest TTL a world may set | "planner cap", "upgrade cap", "TTL cap" |
| stop | (a) the compute limit of a run; (b) the branch `stop` of EXP-0144 | (a) **stop**; (b) `stop` |
| plateau, kill | defined per ladder; the conditions differ between M4 and M5 | cite the experiment: "`plateau` (EXP-0097)" |
| flat | (a) atlas class; (b) the old `champion.json` stack; (c) `flat` of EXP-0134; (d) a zero slope or gradient | (a) `flat` (atlas); (b) "flat champion"; (c) `flat` (EXP-0134); (d) "no slope", "no gradient" |
| mixed, unstable, aligned, none, short | values of several label sets | cite the experiment with the value |
| collapse | (a) atlas class: every arm dies early; (b) atlas class by the dead-arm rule | `collapse`, with the rule when it matters; never for system death |
| R | (a) replicates of a stochastic arm; (b) the rank of ES arm A2; (c) the mean gain of random directions | "replicates R", "rank", "random mean R" |
| ρ | (a) tightness of a world; (b) r_end / r_start in M5's v8 fitness | **tightness ρ**; "capacity ratio" |
| σ | (a) order size against capacity; (b) the ES perturbation size; (c) spreads σ_ep, σ_rep, σ_k | "order size σ", "perturbation size", "spread" |
| seed | world seed, episode seed, replicate, optimiser seed | always name the kind |
| reserve | (a) a replacement gate world; (b) "reserved seeds" of finished reads | **reserve world**; **reserved seeds**. A producer's held capacity is a "reservation" |
| record | (a) an experiment's directory; (b) the event record of a cycle; (c) a decision record (ADR) | "experiment record", "event record", "decision record" |
| read, reading | a read is a run that measures; a reading is the label it gives | keep the two apart (section 4) |
| slot | (a) a position in a stream agent's backlog (orderer features, draw key); (b) a request's position in a fund turn (`fund_slots`); (c) the market view's (role, product) key; (d) a region world's position in its (split, regime) group of the v3 draft | (a) **backlog slot**; (b) **fund-turn slot**; (c) **order slot**; (d) **region slot** |

## 3. Stacks, policies and arms

| Name | What it is | Russian in chat |
|---|---|---|
| **stack** | A complete set of policies played together: a producing policy and an ordering policy, with turn policies where the world has producer turns. | стек |
| **arm** | One stack or one variant played in an experiment, under a short code (`f40_v15`, `k5_rf5`, TR). | вариант |
| **baseline** | A hand-written, non-learned policy used for comparison. | ручное правило |
| **roster** | The versioned list of baseline pairs the gate plays (v2: 6 members; the v3 draft: 110). | ростер |
| **hindsight baseline** | Per world-episode, the largest consumer units among the roster's members, chosen after the fact; averaged over a world's episodes. What a gate candidate is accepted against. | планка |
| **hand-written stack** | `k5_rf5` + MWWk: the strongest single hand-written stack known. The reference of the M6 reads, where the records call it "the bar". One stack, so never above the hindsight baseline of a roster that holds it. | ручной стек |
| **learned stack** | `f40_v15`: F40 with the v15 turn heads. The deployed M6 result. | обученный стек |
| `entity_planner` | The hand-written producing policy of EXP-0010B: restoration, input purchases, upgrade and inventory expansion by fixed rules. | ручной планировщик |
| buy-ahead, `k` | `entity_planner` that also keeps `k` cycles of its recent input use in stock (`entity_planner_buyahead_k4`). | закупка впрок |
| `rf` ("reservations first") | Three rules on a buy-ahead producer: waiting orders' inputs get room first, some room is kept back, inventory is expanded early. `rf3` = the third only; `rf4` / `rf5` = `rf3` with an upgrade cap from the estimated / the exact degradation rate. | — |
| `k5_rf5` | `entity_planner_buyahead_k5_rf5`: buy-ahead of 5 cycles with `rf5`. The final hand-written producer (EXP-0088). | — |
| **router** | A hand-written ordering policy. | правило маршрутизации |
| RR, `round_robin` | Each order whole to the next eligible producer in turn. | — |
| MWW, `makeable_weighted_whole` | Each order whole to one producer drawn with weight `makeable_qty_now` (the units it can finish now). | — |
| MWWk, `mww_keyed` | MWW with keyed draws: the same policy, reproducible per (world, episode, replicate, agent, cycle, backlog slot). | — |
| uTWF | Unsplittable tidal water filling (Goren, Vargaftik, Moses 2020) from local information. Did not beat RR (EXP-0067). | — |
| TR, TS, TW | The trained orderer of EXP-0012 as deployed (split by softmax); sampled whole; argmax whole. | — |
| `portable` | The EXP-0035 producer scorer with the EXP-0012 orderer scorer: the gate's subject before M6. Also the property of reading an economy as a table of entities, so a model runs on any size. | — |
| F40 | The M6 producer and orderer network after iteration 40 of the RL pilot, with greedy investment gates. | — |
| v15 turn heads | The fund-turn and accept-turn heads imitated on F40 (pre-registration v15). | — |
| `f40_def`, `imit` | F40 with the default turn policies; the imitated start before RL. | — |
| **investment gates** | The producing agent's three yes / no decisions per cycle: restoration, upgrade, inventory expansion. A **gate head** is the network output that takes one. | инвестиционные решения |
| replenish head | The network output that sets how much of each input to buy. | закупка входных продуктов |
| fund turn, accept turn | The producing agent's two extra decision points (Domain Language, *Producer Turn*). | ход фонда, ход приёма |
| teacher, student | Imitation roles: the policy whose decisions are recorded, and the network trained to reproduce them. | учитель, ученик |
| `d2` | `entity_planner` with a depth-2 rollout search over routing (the teacher of EXP-0053). | — |
| candidate, champion | The stack a training run produces; the incumbent best stack. Promotion is the director's decision since 2026-12-01, reported to the user. | кандидат, чемпион |
| checkpoint | A file with a trained model's parameters. | чекпойнт |

## 4. Measurement

| Term | Definition | Russian in chat |
|---|---|---|
| **units** | Consumer units delivered in an episode (`consumer_fulfilled_units`). The headline number of every comparison. | доставленные единицы |
| **fill rate** | Delivered over ordered consumer units. | доля исполнения |
| **read** | An experiment that measures and trains nothing. | чтение |
| **reading** | The label a read gives by its pre-registered rule. | вывод |
| **pre-registration** | The file `train/registry/m6_prereg_vNN.json`, frozen before data: the sample, the readings, their thresholds. Its hash is **pinned** in the driver; its **fingerprints** hash the code the read runs on. An edit of pinned code voids it. **Retired** = a pre-registration whose code an adopted decision changed; its experiment is reproduced at its run commit. | предрегистрация |
| **retired version**, `retired.json` | A pre-registration whose pinned code an adopted decision removed. `train/registry/retired.json` names its experiment, run commit and decision record; its pin check passes only through that record, and its driver refuses real runs, recomputes and freezes at HEAD, naming the run commit that reproduces the experiment (`train/retired.py`). v35 and v36 (ADR-0068). | списанная предрегистрация |
| **golden rows** | Rows recorded before a code edit and kept in a test file or under `tokenomics/tests/data/` (e.g. `GOLDEN` in `tests/test_domain_events.py`, `tests/data/budget_first_golden.json`); the edited code must reproduce them on every field but the timing fields. | эталонные строки |
| **deciding / reported** | Deciding rows and arms give the reading. Reported ones are shown and never decide. | решающий / справочный |
| **diagnostic** | A read on worlds read before, or with stacks built under another rule. It shows a direction and cannot be adopted on its own. | диагностический |
| **paired difference** | Per world, the mean over its episodes and replicates of (A − B) on the same world-episodes and draw keys; then the mean over worlds. | парная разница |
| **noise floor** | 3 standard errors, over worlds, of a paired difference. A difference inside it reads `level`. | порог шума |
| `gains` / `level` / `loses` | A paired difference above the noise floor, inside it, below minus it. | выигрывает / на уровне / проигрывает |
| **prize** | A rule's paired difference in units against today's rule; "relative" = over the units under today's rule. | выигрыш |
| **edge** | Learned stack − hand-written stack, in units, under the same conditions. | преимущество |
| **price of the lifetime p(T)** | A stack's units at order lifetime T minus its units at TTL 2. | цена срока жизни |
| **guards** | The three side-effect checks of a reading: deaths, run-down, starvation. Worse = the paired difference is above its noise floor; deaths also when the death share rises by more than 0.01 (EXP-0143 on). | защитные проверки |
| **death** | An episode that ends in system death. | смерть системы |
| **run-down** | An episode that ends below X of its starting capacity ratio (X = 0.7516 in side-effect parameters v2). | износ мощностей |
| **starvation** | An episode in which some consumer's fill rate is below Y (0.7302). It is about consumers. | голодание потребителя |
| **side-effect parameters** | X, Y and the quantile q, calibrated by a gate screen and frozen with the registry. | параметры побочных эффектов |
| **held stock** | Inventory units held per cycle (`holding_units_per_cycle`). | запас на складе |
| `lever` / `minor` / `none` / `harmful` | A rule's label against today's rule: gains with relative prize ≥ 0.05 and no guard worse; gains with a condition failing; `level`; `loses`. | рычаг / слабый эффект / нет эффекта / вред |
| `lever_both` / `lever_hand_written_only` / `lever_learned_only` / `no_lever` | add-ttl-under-budget-first D3.4: the reading of a longer order lifetime at TTL 3 from the two stacks' labels against TTL 2: both read `lever`; only the hand-written stack; only the learned stack; neither. Also seen as `lever_bar_only` (renamed before any data, ruling 3). `harmful` when either reads `harmful`. | рычаг у обоих / только у ручного стека / только у обученного стека / нет рычага |
| `propose_ttl` / `to_user_both_tables` / `ttl2_stays_diagnose_expired` / `ttl2_stays_diagnose_side_effect` | add-ttl-under-budget-first D5's branches: propose TTL 3 (or 4) to the user for the gate's new world set; both tables to the user, no proposal; TTL 2 stays and the expired units are diagnosed; TTL 2 stays and the side effect is diagnosed. | — |
| **lifetime in force** | The order lifetime a played system ran under, read at every reset (`System.order_ttl`, row field `bf_ttl_in_force`) and on every order the episode placed (`ttl_delivery.sql`). | — |
| `split_beats_whole` / `split_matches_whole` / `whole_stays_ahead` | add-partial-delivery D5: a splitting orderer under partial delivery against the hand-written stack (MWWk, whole orders): delivered units above / inside / below the noise floor. | деление лучше / наравне / целые заказы впереди |
| `diagnose_loss` / `split_reference` / `whole_stays` / `no_branch` | add-partial-delivery D6: the rule reads `loses` for an arm (diagnosed first) / a splitting orderer beats the hand-written stack with no guard worse (k5_rf5 with it becomes the reference) / no splitting orderer does (MWWk stays) / a deciding label is undefined. | разобрать потерю / деление как эталон / целые заказы остаются / нет ветки |
| `above_patch` / `matches_patch` / `below_patch` | A fund mechanism against the spill rule: `gains` / `level` / `loses`. | выше / наравне / ниже заплатки |
| `cap_is_cause` / `cap_partial` / `cap_not_cause` | EXP-0145: was the planner cap the cause of EXP-0144's `stop`. | — |
| `better` / `parity` / `short` | The edge above the noise floor with the guards holding; inside it; otherwise (EXP-0137). | лучше / паритет / хуже |
| `confirmed`, `confirmed_12_only`, `confirmed_42_only`, `not_confirmed` | A read on fresh worlds, from the per-size readings at 12 and 42 producers. | подтверждено … |
| **validity** | The checks a run must pass to give a reading. A miss makes it `invalid`: exit 2, no reading. | действительность |
| **neutrality** | A job played with an observer or the record equals the same job played without, field by field but the timing fields. | нейтральность |
| **unrecorded twin** | The same job played inside the job without the record or observer, to prove neutrality. | двойник без записи |
| **reference replay** | A sample of an earlier experiment's jobs played again first; it must equal the recorded rows. | повтор эталонных заданий |
| **digest** | A hash of an episode's demand or shock schedule; equal digests mean the same exogenous episode. | — |
| **recompute** | A driver mode that rebuilds the reading from the saved rows: MATCH or MISMATCH. | пересчёт |
| **draw key** | The key of a keyed random draw: (world, episode, replicate, agent, cycle, backlog slot). | ключ случайного выбора |
| **replicate** | One of R plays of a stochastic arm on the same world-episode. | повтор |
| **world-episode** | A world with one episode seed. | мир-эпизод |
| **contract failure** | A job that raises, or an observation or action outside its space. Never mixed with a policy playing badly. | нарушение контракта |
| **tranche**, **stop**, **billed vCPU-h** | The compute allowed to a change; a run's hard limit (1.5 × its estimate, from job start); wall time × vCPUs of a worker's life. | выделение, жёсткий стоп, vCPU-часы |

## 5. Losses

| Term | Definition | Russian in chat |
|---|---|---|
| **lost units** | Consumer units ordered and not delivered, counted by the last reason. | потерянные единицы |
| `ttl` | The order or its reservation expired waiting (Domain Language, *TTL*). | сгорел по сроку |
| `displaced` | The bid fitted the capacity the auction started with, not what dearer bids left. | проиграл по цене |
| `no_fit` | The bid needed more capacity than the auction started with. | не поместился по мощности |
| `outage`, `ttl_outage` | Rejected, or expired, while the supplier was in an outage. Hidden from agents. | простой поставщика |
| `dropped` | A reservation lost when degraded capacity no longer held it. | снят из-за износа |
| `declined` | Refused by a learned accept turn. | отклонён ходом приёма |
| `never_bid` | Never routed to any producer. | не отправлен |
| **classes A to E** (EXP-0140) | Lost units by what unused means could have filled them, as hindsight bounds: A as is; B inputs made in time; C capacity held by reservations; D capacity below its max; E beyond installed capacity. A + B + C = **coordination share**, D + E = **capacity share**. | классы A–E |
| **B1, B2, B2x, B3, B4** (EXP-0141) | Class B by when the missing input had to be made: after routing; when the order appeared; with demand visible upstream; ahead within the stock limit; ahead beyond it. | — |
| **nine causes** (EXP-0074, EXP-0142) | `a_capacity`, `b1_not_ordered`, `b2_not_delivered` (late, short, unfunded, open, lost upstream), `b3_upstream_unable`, `b4_contention`, `c_outbid`, `d_outage`, `e_declined`, `never_bid`. | причины потерь |
| **reason groups** (ADR-0067) | What a producing agent sees of its own lost orders: `price`, `capacity`, `late`, `declined`, `unfunded`, `unrouted`, `hidden`. | группы причин |

## 6. The fund

| Term | Definition | Russian in chat |
|---|---|---|
| **today's rule**, `cutoff` | The fund split after the producers ordered: stage 1 splits it among the producers with asks by cut-off price; stage 2 fills each producer's asks up to their funding targets. | сегодняшнее правило |
| **spill rule**, `cutoff_spill` | Today's rule plus stage 3: the tokens nobody was granted top up the unmet asks (ADR-0064). Not a candidate since 2026-11-30. Also seen as "the patch". | заплатка |
| `all_asks` (ceiling) | Every ask granted its target whatever the fund holds. A reference, never a rule. | потолок |
| **budget-first fund**, `spend_cutoff` | Every producer's budget is set at the start of the cycle by its last cut-off price (an equal share without history) and is spent whole over its orders (ADR-0066). The rule of new world sets from ADR-0068 until ADR-0076; existing world sets and records that set it keep it. | новый цикл фонда |
| `spend_receipts`, **receipts signal** | The same with the share by averaged receipts (r ← 0.5 r + 0.5 funds) and an equal floor (0.10 / N). The rule of new world sets since ADR-0076 (2026-12-08); diagnostic before. | сигнал по полученным токенам |
| **fund rule / fund mechanism** | The two settings: `fund_rule` changes the split after the asks; `fund_mechanism` sets budgets before them. | правило фонда / механизм фонда |
| **budget** | A producer's tokens for one cycle. | бюджет |
| **ask** | An order of a producing agent that needs funding. | заявка |
| **grant** | The tokens the fund gives an ask. | выдача |
| **funding target**, **configured cost** | The tokens an ask is filled up to under today's rule: the world's configured cost per unit × quantity (an investment's `cost`). Under the budget-first fund it only weights the split of a budget; it is not a price and not a limit. | целевая сумма, фиксированная стоимость |
| **unspent budget** | Budget of a producer that placed no ask in the cycle. It is not carried over. | неизрасходованный бюджет |
| **idle fund**, **share of the fund never spent** | The unspent budgets of a cycle over the fund, summed over an episode; ADR-0076's named cost of the receipts signal (22–25% for R and the present teacher on T, EXP-0165). | простаивающий фонд |
| **planner cap** | The withdrawn rule of EXP-0144: the hand-written planner limits its asks to budget ÷ configured cost. | ограничение планировщика |
| **chain level** | final (sells to consumers), intermediate, raw (makes primal products). | уровень цепочки |
| **world rule** | A setting of the economy itself (fund rule, order lifetime). Adopting one is a human gate with a decision record. | правило мира |

## 7. Worlds and the gate

| Term | Definition | Russian in chat |
|---|---|---|
| **the gate** | The harness that accepts or rejects a candidate: a world registry, a roster, side-effect parameters and a verdict (`eval/gate.py`). | ворота |
| **registry** | The versioned, hashed list of gate worlds (v2 packaged; v3 a draft). | реестр миров |
| **development / sealed split** | The registry worlds used for screens and development reports; the worlds held back for one exit read. | открытая / запечатанная часть |
| **gate world**, **reserve world** | A world the gate plays and decides on (in v3 a hard-family world kept by the pre-screen); a replacement used when no baseline delivers anything on a gate or guard world. | мир ворот, запасной мир |
| **guard world** (status `guard`), **no-regression clause** (`no_regression`, margin G) | add-gate-v3 R9: in registry v3 the v2 `sparse_wide` worlds are guard worlds. A report plays them but they never decide by the units margins, the no-losing check or the headroom check. They hold the no-regression clause instead: per size and regime, the equal-weight mean of the candidate's world ratios must be at least G (0.98, fixed after EXP-0149, R9 ruling 14). The side-effect and full-order clauses apply there too. The **pooled ratio** (Σ candidate units / Σ hindsight-baseline units per size and regime) is reported beside the deciding ratio and never decides (R9 ruling 12). The deciding worlds of v3 are gate worlds of the hard families. | мир-страж; условие «без регресса» |
| **pre-screen**, **selection**, **selection seed**, **candidate**, **keep rule** (`r9`, `r10`) | add-gate-v3 R9 (`eval/prescreen.py`): before any registry episode, candidates of the hard families are drawn in a fixed order per split, family, size and regime. Each is played by the **keep rule**'s members on 3 selection seeds that are never registry episode seeds: rule **`r10`** (R10 ruling 3, the default) = `k5_rf5x` × `makeable_split` (R 1), `k5_rf5x` × MWW (R 2) and `random` × `makeable_split` (R 1), at most 8 × (gates + 2) candidates per cell in the first pass, **read in stages** (R10 ruling 8: members in that order, a candidate dropped as soon as the rule is decided; the same kept set as the full rule); rule **`r9`** (EXP-0149 / EXP-0150 as run) = `k5_rf5` × `makeable_split` and × MWW (R 2), 4 × (gates + 2). A candidate is kept when the rule's survivors live (`r10`: both `k5_rf5x` members; the random member's death does not disqualify) and the best fill is at least the 0.50 fill floor and below the line (0.93 calm, 0.88 shocked); decision labels `kept`, `line`, `fill_floor`, `death`. Kept candidates fill the gate worlds, then 2 reserves; when too few calm worlds are kept for calm ≥ 2 × shocked, shocked gate worlds are **trimmed** to the first reserves of their cell, and a calm cell keeping fewer than half its count is flagged **`short`** (R9 ruling 11). The **selection** (`selection.json`) is locked by its sha256 before the v3 draft is built from it. | предварительный отбор, отбор, сид отбора, кандидат, правило отбора |
| **widening** (`--mode widen`), **extended lock** (`extends`) | add-gate-v3 R9 ruling 16: a thin pre-screen cell (gate worlds short of its count, or fewer than 2 reserves) continues its own candidate stream in draw order for at most another 4 × (gates + 2) candidates. Every world kept before stays kept, and a cell still short is reported, never forced. The new selection's lock **extends** the first: `selection_lock.json` records the new sha256 with `extends` naming the first hash and its kept copy `selection_<sha12>.json`. | расширение отбора, расширенный замок |
| **two waves by size**, **W2** (`WAVE2_ALWAYS_R9`) | add-gate-v3 R9 ruling 17: on a registry with guard worlds the two-wave screen splits by size. Wave 1 plays the whole draft roster on every 12-producer world (gate and guard). Wave 2 plays **W2** on every 42-producer world. W2 is the members that are the per-episode argmax on a wave-1 episode, plus every `entity_planner` member, plus both `k5_rf5` selection members (`makeable_split`, `makeable_weighted_whole`, always in). Without guard worlds the split stays D3's by family. The 7.1 estimate prices W2 variants (i) `base` (as built), (ii) `k5all` ((i) + every `k5_rf5` member) and `upper` (every planning producer × every router). On a roster holding `k5_rf5x`, R10 ruling 9 replaces the always-in part: every `k5_rf5x` member and both `k5_rf5` selection members, `entity_planner` no longer always in (`never-argmax-two-wave-v2`; estimate variant `r9`). | две волны по размеру, W2 |
| **membership probe**, **wave-2 extra list** (`--wave2-extra`, `eval/wave2_extra.py`) | add-gate-v3 R9 ruling 18: before the screen, every draft roster member plays replicate 0 on the first episode of each 42-producer development gate world. The extra list is every member whose units reach the threshold (0.93, else 0.95 when the 7.1 estimate with 0.93 is above 40 compute vCPU-h; R10 ruling 9: 0.99) × the best member's units on at least one of those worlds. The screen adds it to W2 and pins it by sha256. It reproduces from the probe's rows (`--check`). | проба состава, дополнительный список волны 2 |
| `diag_k5_exp` (diagnostic producer) | The inventory-expansion ablation (`eval/expansion_diagnostic.py`, EXP-0151's hold): `k5_rf5` with the inventory-expansion toggle forced on every cycle. Registered only inside the driver's processes, never in `PRODUCING_BASELINES`, a roster or a gate file. | диагностический производитель с постоянным расширением склада |
| **training list T**, **validation list V** (`rb-train-v1`, `rb-valid-v1`, source `rb_validation`) | rebuild-learned-stack D7 (`train/rb_worlds.py`): the rebuild's worlds, on streams of their own, under `spend_cutoff` + `by_part`, TTL 2, horizon 100. T: the gate's families at its sizes, not filtered; a draw meeting a reserved seed is refused. V: hard-family draws kept by the pre-screen's rule (by import) and standard draws as drawn; every V pool draw is reserved as `rb_validation` in the newest tier. Stage checks read V; the gate's worlds are never trained on. | обучающий список T, проверочный список V |
| **region slot** | add-gate-v3 D2 (`registry.region_entries`): a region world's position in its (split, regime) group of registry v3, gate worlds first, then the reserves; the acceptance rows' `slot` column. It fixes the order in which the region slots take draws and, for `ws_loaded`, the choice level (even = dense, odd = sparse_f4). Not a backlog, fund-turn or order slot. | позиция мира региона |
| **gate screen** | The roster alone on the development worlds: replaces dead worlds, checks headroom, prunes the roster, calibrates X and Y, writes the frozen files. | скрининг ворот |
| **headroom check** | Per family and size, the median over worlds of the best member's fill rate must be below the saturation threshold 0.95. | проверка запаса |
| **perfect-fill ratio**, `unattainable` | add-gate-v3 task 5.1 (`probes/attainability_v3.py`): per (size, regime, family) all ordered units over the hindsight baseline's units, the most a candidate that filled every order could gain; `unattainable` when it is below the regime's units margin (calm 1.05, shocked 1.10). | доля идеального выполнения; недостижимо |
| **routing reading** (`routing_matters`, `routing_flat`) | add-gate-v3 D3 step 4: a family reads `routing_matters` when MWW or `makeable_split` (with `entity_planner`) beats the best blind router by ≥ 5% and above the world's noise floor on at least a third of its worlds, else `routing_flat`. | маршрутизация важна / не важна |
| **frozen**, `screened_on` | Written once with a content hash; the draft hash a frozen set shares. | заморожен |
| **calm / shocked** | The two regimes of gate worlds: cyclic demand without shocks; `shocks-i` with demand drift. | спокойный / с шоками |
| **fanout**, **dense** | The number of producers that can make a product; dense = every producer of a layer makes every product of it. Also seen as "choice", "makers per product". | число поставщиков продукта |
| **tightness ρ** | Demand per cycle over the throughput of the top layer. "Loaded" = ρ > 0.28. | нагруженность |
| **atlas**, **atlas bar**, **headroom** | Domain Language. Atlas classes: `collapse`, `saturated`, `hard`, `open`, `flat`. | атлас, планка атласа, запас мира |
| **ceiling C** | The analytic bound on a world's units built from B2, B_base, B_lp and the best played arm. | потолок мира |
| **fresh worlds** | Worlds drawn for one read and never played before (`m6-indep-v1`, `m6-ttl-v1`, `m6-fund-v1`). | свежие миры |
| **screening stage / reading stage** | On fresh worlds: the hand-written stack alone selects the worlds; then every arm plays them on other seeds. The **selection lock** is the hash of the selection, written before any reading job. | отбор / чтение |
| **reserved seeds** | Seeds of finished or planned reads, excluded from every training draw. | зарезервированные сиды |
| **held-out** | Worlds or seeds no training decision touched. The **held-out ledger** allows one read per entry. | отложенные миры |
| **human gate** | A step only the user decides: a world rule, a question of the emulation or of the problem statement (goals, measures, learning method). Since 2026-12-01 pushes, archiving, experiment launches, vCPU spend, freezing a gate set and promoting a champion are the director's, reported to the user (CLAUDE.md, Approvals). | решение пользователя |
| full-order share, full-order guard | The share of consumer orders delivered in full (`orders_full / orders_placed`). Since 2026-12-01 a guard beside deaths, run-down and starvation: units decide, and a stack that delivers noticeably fewer orders in full than its reference is not accepted (ADR-0069 amendment; gate clause `full_orders` with margin Z, add-gate-v3 R8). | доля полных заказов; ограничение по полным заказам |
| paired guards: `run_down_ratio`, `worst_fill_ratio` (margins `run_down_margin`, `worst_fill_margin`), **worst-served consumer** | add-gate-v3 R11, ADR-0072 (the user, 2026-12-01): under side-effect parameters v3 the gate judges run-down and starvation against the member that sets the hindsight baseline on the same world-episode, as the full-order guard does. Run-down statistic: the replicate mean of r_end / r_start. Worst-fill statistic: the fill rate of the **worst-served consumer** (the smallest replicate-mean fill rate among the consumers that ordered). Episode ratio = min(1, candidate / reference); world = mean over episodes; a cell (size × regime, gate and guard cells apart) passes when the equal-weight mean of its worlds is at least the margin (both 0.95, fixed). Under v3 the absolute lines X and Y are derived and reported as monitored and never decide; v1 / v2 keep them as clauses. | парные защитные проверки: парная проверка износа мощностей, парная проверка по худшему потребителю; потребитель с худшим выполнением |
| play record; re-derivation (`--mode rederive`) | add-gate-v3 17.2 (R11 ruling 3): the **play record** of a derived result is the run that played its episodes: its `spec.json` and `episodes.csv`, named by SHA-256 and source commit, never copied. A **re-derivation** computes a screen's outcome again from its play record with newer code, playing nothing; it may differ from the play record's files only in declared ways. | запись прогона; повторный вывод |
| stand-in table (`paired_stand_in`); X / Y monitored (`xy_monitored`, `episodes_below_x`, `consumers_below_y`) | add-gate-v3 R11 rulings 2 and 4 (task 17.1): the **stand-in table** is the screen's record (`screening.json`, `paired_stand_in.csv`) of both paired-guard ratios per cell for every pruned-roster member played as if it were the candidate (a **stand-in**), with the reference members of the cell; reported, never deciding. Under the paired guards a report lists each episode below X and each consumer below Y as `xy_monitored`, with per-world counts `episodes_below_x` and `consumers_below_y`; they never fail a clause. | таблица подстановки (член ростера в роли кандидата); X / Y под наблюдением |
| order counts (`orders_placed`, `orders_full`, `orders_partial`, `partial_units`) | add-gate-v3 14.4 (R8): the gate row's consumer orders of the played-cycle cohort: placed, delivered in full, partly delivered, and the units of those parts (`gate.ORDER_COLUMNS`, from the env's `PARTIAL_STATS`). Written only under partial delivery; a world without the rule has none. The full-order share is `orders_full / orders_placed`. | счётчики заказов в строке ворот |
| partial delivery (`partial_delivery`, value `by_part`) | ADR-0069: a world rule under which every completed sub-order of an order is delivered and counts; the order resolves `completed`, `partial` or `rejected`. Unset = all-or-nothing, the rule of existing world sets. A partly delivered order's delivered share counts in the units; orders delivered in full are counted beside them. | частичная доставка; заказ, доставленный частично / полностью |
| `partial` (an order outcome), delivered share, part | ADR-0069, under `by_part`: an order that resolves with some, not all, of its units delivered resolves `partial` (`order_resolved.outcome`). Its **delivered share** is delivered / ordered units; where a score counts orders, the share counts as completed and the rest as rejected. A **part** is one completed sub-order, delivered in the cycle it completes (`CycleResult.consumer_parts` for consumer orders; one `delivery` row per input-order part). | `partial`; доставленная доля; часть заказа |
| `pd_*` counts | add-partial-delivery D3 (`eval/partial_trace.py`): orders placed, delivered in full, partly delivered, the units of those parts, and the units made but never counted (all-or-nothing's waste; zero under `by_part`), per consumer and input orders. | счётчики заказов при частичной доставке |

## 8. Learning

| Term | Definition |
|---|---|
| **imitation**, **distillation** | Training a network to reproduce a teacher's recorded decisions. **DAgger**: the student drives and the teacher labels the states it reaches. |
| **ES** | Evolution strategies: perturbed copies (**members**) of a policy are ranked by fitness on a **minibatch** of world-episodes; a **generation** is one update of the **center**. |
| **training bar B_we** | The per world-episode normaliser of an ES fitness (M4: the best of RR, MWW, TR and the roster's deterministic members). |
| **residual** | A small learned correction on top of a fixed hand-written or trained base (M4's per-order router, M5's producer correction). |
| **MPG** | Markov potential game: every agent is trained on one shared potential Φ. |
| **Φ, reward terms** | The M6 training reward per cycle and its parts: `units`, `rundown`, `starving`, and death. |
| **credit rule** | Whose reward a decision is credited with: `team`, `own`, `k1` (own and recipe neighbours), `k1i`. |
| **credit horizon γ** | The discount that sets how many cycles a decision is credited for (0.5 ≈ 2, 0.8 ≈ 5, 0.99 ≈ 100). |
| **siblings**, **E3**, **E5** | Episodes that share a seed and differ in exploration; the gradient estimator that scores a decision against its siblings; E3 with a state baseline. |
| **split-half cosine**, **reproducible** | The cosine between the mean gradients of two halves of the seeds; a gradient is reproducible when its median over splits is above a zero-signal null. |
| **n80** | The number of seeds a gradient estimate needs for power 0.8. |
| **KL-matched step** | A parameter step sized so the stepped policy differs from the base by a fixed mean KL per decision. |
| **fork audit** | Change one decision, play both branches to the end, compare units. A **null fork** changes nothing and must give 0; a **second future** repeats both branches under resampled demand. |
| **feature version** | The list of inputs a network reads (`v2` to `v5` in `train/m6_gnn.py`; `v6` in `train/rb_v6.py`: `v5` plus the placed-demand history on the product rows, ADR-0073). A checkpoint plays only its own version; `rb_v6.widen_v5` carries a `v5` network over with zero weights on the new columns. |
| **market view** | Domain Language. The producing agent's price, demand and order-fate signals (ADR-0067), read by feature version `v5`. |
| **order slot** | The key of a producing agent's own-order signals in the market view (ADR-0067; add-producer-market-observations ruling 10): (role, product), one per input product its recipes take (role `input`, its replenishment orders) and one per investment kind it is configured for (`restoration`, `upgrade`, `inventory_expansion`). A product bought both as an input and for an investment is two order slots. Not a backlog slot or a fund-turn slot. |
| **economy level**, **supplier level** | The two levels of the market view's signals: over all suppliers of a product (or all of an order slot's orders), and per (product or order slot, supplier). The economy level follows the order, the supplier level the bid. |
| **own prices** | The market view's memory of a producer's own prices per order slot, each with its age and a "none yet" flag: the **own order price** (tokens per unit its funded orders carried), the **own routed price** (per supplier), the **own lost-on-price price** (the highest of its bids displaced on price in the last cycle with one) and the **own accepted price** (the lowest of its accepted bids). |
| **averaged lowest accepted price** (`accepted_low_avg`) | Per product, at economy and supplier level: an average (α 0.3) of each round's lowest accepted price, updated only in a cycle with an accepted bid; the first round sets it (add-producer-market-observations ruling 12). |
| **highest displaced price** (`displaced_price`) | Per product, at economy and supplier level: the highest price displaced on price in the last cycle with such a bid, any buyer, with its age (ruling 12). |
| `entry_age`, `entry_unknown` | Beside the **entry price** (Domain Language): the cycles since a supplier last accepted any bid, its cut-off's age; and the number of a product's suppliers without a cut-off yet, left out of the lowest entry price. |
| hindsight plan ceiling | rebuild-learned-stack D3: the units a perfect-information program with free decisions delivers on one episode (what to buy, accept, route and split, under capacity, lead time, lifetime, budget and stock limits). An upper reference; not the perfect-fill ratio (all ordered units) and not the clairvoyant bound (a search on the true future). Russian: потолок плана задним числом |
| visible-demand planner | rebuild-learned-stack D3: the same program solved each cycle on what is known in that cycle (open orders and states, no future demand); a teacher for imitation, never run in the deployed stack. Russian: планировщик по видимому спросу |
| acceptance term, accept-then-fail penalty | rebuild-learned-stack D4: a training reward local to the accepting producer: plus the units of an accepted bid delivered within the order's lifetime, minus c times the units of an accepted bid that fails. Russian: штраф за принятый и невыполненный заказ |
| `k5_rf5x` (`entity_planner_buyahead_k5_rf5_ex`) | add-gate-v3 R10, ADR-0071: the planner `k5_rf5` with the inventory-expansion toggle on in every cycle; a roster baseline (and the rebuild's teacher and reference producer), never a product. Russian: ручной планировщик с расширением лимита запаса |
| `k5_rf5x_nocap` (`entity_planner_buyahead_k5_rf5_ex_nocap`) | Rebuild ruling 37 (ADR-0074): `k5_rf5x` without the cuts on its asks: the same planner reading the producer's inventory headroom as its `max_replenish` and with the fund-over-cost cut on its asks lifted (`baselines.producing_uncapped`, `_no_cost_cut`; the director's audit D1), its asks re-encoded against the real `max_replenish`, above one where it asks more. The cost stays set, so its investment gates are charged its asks as the capped member's are (on the same state, where the capped member's asks hit no cut, the two decide the same investments). Asks above the cap pass only under the `headroom` replenishment bound. A reference member beside the capped ones (R = the largest per world-episode), never a product. | ручной планировщик без потолка |
| `k5_rf3x_nocap` (`entity_planner_buyahead_k5_rf3_ex_nocap`; provisional), arm `ref:rf3nocap:<orderer>`, **upgrade refusal** | Rebuild ruling 43: `k5_rf5x_nocap` with rf5's **upgrade refusal** off. The refusal (`upgrade_cap`, rf4 / rf5) drops every upgrade the plan chooses once the producer would pass the restoration-sustainable max; it kept r = current / max up, the old run-down statistic. The variant is rf3's rule at k = 5 with the expansion toggle and the uncapped asks, nothing else changed. A check's member (`eval/upgrade_cap_check.py`, decision rule pinned in its text), never a product; a name of its own only if it joins R. | ручной планировщик без отказа от апгрейда |
| **stage B** teacher (`eval/rb_teacher_invest.py`, `InvestTeacher`), arms `invest:util` / `invest:path`, **trailing utilisation**, **capacity value** | Rebuild rulings 41, 42, 46, 47: the forecast teacher deciding its investments under today's rule (one unit of a kind per order, one open order per kind) instead of playing `k5_rf5x`'s gates: planned investment orders in its program, working and max capacity lifted by the investments made, a budget row per producer and placement cycle (the budget at t, the trailing mean of its recorded budgets later), and a terminal value on working capacity at the window's end. **Capacity value** = the consumer units one unit of a producer's capacity serves per cycle (through the recipe content factors) × its expected life Σ_{j=1..⌈1/d⌉} (γ(1 − d))^j, never cut at the episode's end. `invest:util` multiplies it by the producer's **trailing utilisation** (the mean over the last 14 cycles of the plan's own work at t over its free capacity, 1 before any; the arm that can be promoted); `invest:path` is the capacity value alone (reported, T-hard only). Read by the grid driver's `invest` mode (`ahead` = d > 3 SE over T-hard worlds against the present teacher, working capacity at the end not lower, deaths not worse). | учитель стадии B |
| arms `invest:utilg` / `invest:pathg`, **restoration floor**, **wanted, not placed** | Rebuild ruling 50 (EXP-0162 attempt 2, DIAGNOSTICS 62): `invest:util` / `invest:path` with the **restoration floor**: each producer's restoration toggle is the plan's OR the present teacher's restoration gate (`k5_rf5x`'s) in the same state, so the teacher never restores less than today's; upgrades and expansions stay the plan's, the sustainable-max row kept. Rows count restoration toggles by source (`restore_sources`: the plan alone, the gate alone, both). **Wanted, not placed** (`wanted_not_placed`, every stage B arm) = investment orders the plan worked at t at a fraction in (0, 0.5]: the plan places an investment only above one half, so these are never placed. Read by the grid driver's `invest2` mode: `ahead` = (a) T-hard d > 3 SE, (b) working capacity at the end not lower on T-hard, (c) no death on a T world-episode the present teacher survives, (d) per rest-of-T family d not below −3 SE. | пол восстановления |
| **off the plan** (a bid), `OffPlanTeacher` / `with_off_plan` | Rebuild ruling 51, task 3.3a (`eval/rb_teacher_offplan.py`): under DAgger the student routes, so a producer can receive a bid the teacher's own routing did not send it. A bid is **off the plan** when its quantity exceeds the units the teacher's routing (recorded per cycle, order and producer in its `ordering`) sent to that producer for that order: a bid to a producer the teacher sent nothing, or a larger sub-order or a split the teacher did not make (accepted whole, so the planned part cannot be separated). Every other bid is decided as `Teacher.accept` decides it, the bids ruling 8 routes to be declined included. Off-plan bids are accepted in the auction's price order on the capacity the planned decisions leave, after every planned bid. Under the teacher's own routing nothing is off the plan (EXP-0160 neutral). | вне плана |
| **DAgger's student** (`train/rb_student.py`): **share columns**, **robust scale**, **fold**, **log-scale replenish head**, **upper edge** | Rebuild ruling 52 (the audit's C2 / C3, `v6` at 3b). The student reads `v6` plus one **share column** per topology count (product `declarers`, input and slot `suppliers`, the orderer's `eligible_producer_count`), the count over the economy's producers, appended last to its block (the counts themselves were already log1p'd; none replaced). **Robust scale** (C2) = per column max(IQR, (p99 − median) / 5, (median − p1) / 5), 1 for a constant column, fitted once on round-0 records of both drivers at equal weight and frozen; the **fold** rewrites each encoder's first layer for the new scales so outputs are unchanged where neither clip binds. The **log-scale replenish head** (C3) predicts u = log1p(ask / `max_replenish`), decoded as min(64, expm1(u)) × the action bound; a prediction at the **upper edge** (u ≥ log1p(64)) is counted (ADR-0074's watch). | ученик DAgger |
| **the stage-B teacher's V read** (`eval/rb_stageb_read.py`), **read 1** / **read 2**, **death clause**, **labeller rule** | Rebuild ruling 53 (ruling 41): `invest:utilg` on 3.2's frame (EXP-0160's world-episodes, rules, slots and R). **Read 1** = 3.2's pinned reading with `invest:utilg` in the deciding arm's place (labels against R per 12-producer cell, the secondary rule, the licence). **Read 2** = against the present teacher, paired per world in each 12-producer cell, `ahead` / `level` / `behind` by 3 SE, with working capacity at the end beside it. **Death clause** = no death on a V world-episode (12 or 42) that R's member or the present teacher survives. **Labeller rule** = the stage-B teacher labels DAgger when read 1 licenses it, read 2 is not `behind` and its working capacity is not lower in either cell, and the death clause holds; else the present teacher, the failing clause named. | чтение учителя стадии B на V |
| **the fund signal read** (`eval/rb_fund_signal_read.py`, EXP-0165), **fund signal**, **starved intermediates** | Rebuild ruling 56 (the user, 2026-12-08): `spend_receipts` against `spend_cutoff` (the two budget-first **fund signals**, ADR-0066: a producer's budget share follows its held cut-off price, or its averaged receipts with a 0.10 floor) on the training worlds T at 12 (83 world-episodes; T-hard its own cell), for R's four members, the present teacher and the stage-B teacher. Every `spend_cutoff` play must equal its recorded row. Per stack and cell, receipts − cutoff in units paired per world (`gains` / `level` / `loses` by 3 SE), with deaths, working capacity at the end, full-order share and worst fill as receipts / cutoff ratios; fund tables per stack and signal (budget share by tier and quarter, unspent share by tier, unfunded asks, the raw tier's cut-off, and the count of world-episodes whose **intermediates end starved**: under 5% of the fund in the last quarter). Diagnostic for the user's world-rule decision; nothing chosen on V. | чтение сигнала фонда |
| **replenishment bound** (`replenishBound`), `headroom`, **K** (`REPLENISH_SCALE_MAX`), **edge asks** (`replenish_edge_asks` / `_units`), **K check** | ADR-0074 (rebuild ruling 37): an opt-in action-encoding setting. `max_replenish` (default, today) caps each input ask at the producer's `max_replenish`; `headroom` lets an ask exceed it, up to the inventory headroom (decode's joint rule, the enforcement point), the replenish components of the action box widened to K × B, K = 64. **Edge asks**: asks decoded at the box's edge (raw ≥ K × B), counted per episode under the setting; 0 expected, any other count named. **K check**: C_buy's largest purchase per (buyer, input, cycle) over `max_replenish`, and the purchases above K (`eval/c_buy_keys.py`; EXP-0159 attempt 4's `future` mode). | граница пополнения, без потолка |
| `limits` cells: `headroom_cut_units`, `max_bid_list`, `max_reservation_list`, `max_pending_list`, `turn_beyond_k`, `near_sustainable_max`, `small_at_reset`, `cost_cap` | The director's audit of implicit limits (2026-12-07), reported per world-episode and arm on a `headroom` attempt (`rb_teacher_grid.LimitProbe`), never deciding: units the joint headroom rule cut from decoded asks; the largest bid, carried-reservation and pending-claim lists at an accept turn and the bids and claims past the turn's slots; the producers whose max capacity at the end reached 0.9 × the restoration-sustainable max (100 × `restores` / degradation %); the producers with max capacity ≤ 10 at reset and their share of the units made; for the capped `k5_rf5x` only, the producer-cycles whose hidden cost cap (int(budget // `replenish_cost_per_unit`), which ADR-0068 forbids and `k5_rf5x_nocap` drops) lies below the headroom and those where the asks reach it. | ячейки пределов |
| **accept slots** (`acceptSlots`, `accept_slots`: bids, reservations, pending), **slot timing play** (`eval/accept_slots_timing.py`) | Rebuild ruling 41 (the form of add-sized-investments D12): an opt-in action-encoding setting of a world set, the accept turn's slot counts; unset = 64 / 48 / 48 (`K_BID` / `K_RES` / `K_PEND`), today's action and every digest; set, larger counts only, so a list that fits today's slots decodes the same and the default accept policy stays exact; an accept action encoded for other slots is refused. The counts come from the **slot timing play**: the reference (`k5_rf5x_nocap` × makeable_split, × MWWk) and the teacher under `headroom` on the 16 T-hard world-episodes at 12 and one calm T world per family at 42; per kind 2 × the largest list seen, rounded up to a power of two, never below 128 / 96 / 96; pinned in an ADR note. | слоты приёма |
| `bid_lists` cell: `max_bid_list`, `bids_past_slots` (teacher read) | Rebuild ruling 39, reported per arm and size in the teacher read (`rb_teacher_read.Probe`), never deciding: the largest bid list a producer held when its production started (plain auction and producer turns alike) and the bids past the accept turn's bid slots (`K_BID`, 64) summed over producer-cycles; on the plain auction the count is what would lie past the slots. | ячейка списков заявок |
| validation worlds (rebuild), reference members | rebuild-learned-stack D7: the worlds every stage check of the rebuild reads (`rb-valid-v1`; hard-family draws kept by the pre-screen's rule plus standard-family draws), reserved against training and never the gate's. The reference members are the hand-written members a check compares against (`k5_rf5` × `makeable_split`, `k5_rf5` × `makeable_weighted_whole`, plus members that set the hindsight baseline on ≥ 5% of a size's development world-episodes); the reference R is their best units per world-episode. Russian: проверочные миры, опорные ручные стеки |
| `rb_imit_split`, `rb_imit_whole`, `rb_teacher`, `rb_dagger`, `rb_accept` | rebuild-learned-stack arms: the two imitated stacks (the orderer's scores decoded as a split / whole by the keyed draw; with the suffix `_def` the same networks played with the default turn policies, reported only), the forecast planner played as a stack (a teacher and a measured reference, never deployed), the stack trained on the planner's labels, the stack whose accept turn was trained by RL with the acceptance term. |
| **forecast planner** | rebuild-learned-stack ruling 23, the teacher (`rb_teacher`, `eval/rb_teacher.py`): once per cycle a linear program over the open orders and forecast consumer orders for t + 1 … t + H (a fixed rule on the consumer orders placed up to t: `mean`, the trailing mean, or `periodic`, a repeat of the history when it repeats with a period ≤ 14), forecast units weighed below real ones and less with distance, asks planned at later cycles too (only cycle t's are placed); the gates are `k5_rf5x`'s. Replaces the **visible-demand planner** as the teacher. | планировщик по прогнозу |
| **visible-demand planner** (retired as the teacher's name) | The planner as first built (rebuild-learned-stack 3.1 before ruling 23): open orders only, horizon t … t + TTL, asks only at t. Kept only as the name of the reported arm `rb_teacher_visible`; the teacher is the forecast planner. | планировщик по видимому спросу |
| `rb_teacher_visible`, `rb_teacher_kbuy`, `rb_teacher_future` | rebuild-learned-stack ruling 23, reported arms beside `rb_teacher`, never deciding: the visible-demand planner; `k5_rf5x`'s input quantities fixed as the program's asks of the cycle, the forecast program routing and accepting around them; the same rolling program with the realised consumer demand of the next H cycles in place of the forecast, shocks unknown: a clairvoyant bound, not a teacher (hidden information, listed apart, never a label source); `rb_teacher_future` − `rb_teacher` = the forecast's error, C_buy − `rb_teacher_future` = what playing a plan through the agents' actions takes, both reported per world. | — |
| **swap table** (rebuild), cells `B|R|A`, `planner_loses` | rebuild-learned-stack ruling 23 (`eval/rb_teacher_grid.py --mode swap`): the stack played with each of its three decisions from the planner (`P`) or the reference (`K` for buying, `R` for routing and accept): buying `P` / `K` × routing `P` / `R` × accept `P` / `R`, 8 cells (`K|R|R` = the reference stack). `planner_loses`: under equal buying, the planner's decision trails the reference's by more than 3 SE, paired per world-episode. The grid's **choice** (`choice.json`): the combination of forecast rule, H and w with the highest mean units on T, ties within 3 SE going to the simplest. | таблица подмен |
| **T-hard**, `hard:<rate>`, `too_few_hard`, **T extension** | rebuild-learned-stack ruling 24 and its addition (bd6720b8): T's `ws_loaded` 12-producer worlds where R = `k5_rf5x` × `makeable_split` rejects at least `rate` of consumer orders on the first episode (`--t-subset hard:0.10`). At least 12 decide the grid; fewer stop the run after R's pass (exit 4, `too_few_hard`), with no fallback to all of T. The **T extension** (`--extend`): T's streams continued beyond T's draws, two calm to one shocked, until 16 T-hard worlds are found or 192 candidates are played; its pool is reserved as `rb_train_extension` and its kept worlds join T in a locked file. Since ruling 33 imitation's T is T plus the 11 kept extension worlds (unweighted), and its curves report T-hard apart from the rest of T (`reported.curves`: `train_hard`, `train_rest`). | трудная часть T, расширение T |
| `rb_imit_split_def`, `rb_imit_whole_def` | rebuild-learned-stack ruling 12: the imitated stack's producer and orderer networks played with the default accept turn (the auction's accept bits and order) instead of the learned accept head; reported beside the stack, never deciding. | имитированный стек с ходом приёма по умолчанию |
| `faithful`, `not_faithful` | rebuild-learned-stack D8.1, the stage-1 reading per imitated stack: `faithful` when its paired difference of units to its own teacher (EXP-0137's rule, per world, 3 SE over worlds) is not below −3 SE at 12 and at 42 and no guard is worse (deaths, run-down, starvation against v2's X / Y, full-order share); else `not_faithful`, naming the size and clause. Held stock is reported beside it, never deciding (ruling 17). | верен учителю, не верен учителю |
| **offset penalty**, **played epoch**, **divergence stop**, `diverged` | rebuild-learned-stack ruling 33 (DIAGNOSTICS 53), the imitation fit's safeguards: the **offset penalty** adds 1e-3 × (the slot's mean logit)² on every orderer slot with more than one option, so the common per-slot logit offset, which softmax cross-entropy leaves free, is held near 0 (never output centring); the **played epoch** is the per-epoch checkpoint with the lowest equal-weight mean over heads of held-out loss / epoch 1's held-out loss, the earlier on a tie; the **divergence stop** ends the fit when a head's training loss exceeds 10× its epoch-1 value or the median |slot mean logit| (over the multi-option orderer slots of the epoch's training steps) exceeds 10× epoch 1's (the largest orderer logit and the median within-slot spread are reported per epoch, never stopping: they carry the learned spread), and the run then reports `diverged` (exit 5) and plays no monitor. The learning rate falls geometrically 1e-3 → 1e-4 over the epochs. | штраф сдвига, выбранная эпоха, стоп по расходимости |
| **accept-head check**, arms `A` / `B`, `holds` / `does_not_hold` / `invalid_harness` | Rebuild ruling 38 (`train/rb_accept_check.py`, pre-registration `rb_prereg_accept_check_v1`): the turn heads alone refitted on EXP-0158 attempt 5's records, the trunks frozen at the played epochs, from one initialisation and seed; **A** = the turn heads' normaliser at the identity (as attempt 5 ran), **B** = every normaliser fitted (the audit's C1 fix). The line, stated before the run: B's held-out accept loss at its chosen epoch below 0.69 for the split stack and at most 0.8 × A's for both (`holds`, else `does_not_hold`); `invalid_harness` when the played checkpoints do not reproduce attempt 5's held-out losses exactly or A is more than 10% off attempt 5's held-out accept loss. When it holds, B plays V at 12 (both replicates, with the default-accept arm, whose rows must equal attempt 5's) and is read by the stage-1 rule. | проверка головы приёма |
| **suite ledger**, **green**, **affected**, **selection miss** | add-affected-test-selection D2–D4 (`scripts/suite/suite.py`, `tokenomics/tests/suite_ledger.json`): per test file a digest of its inputs (its file, conftests, the package modules it imports transitively, the data and repository files they name, the environment). A file is **green** when its digest equals the one the ledger recorded when it last passed; **affected** = not green (or, with `--since REV`, an input differs from REV); the ledger is complete when every file is green. A **selection miss** is a file an unconditional `full` run finds failing although the ledger held it green. | журнал тестов, зелёный, затронутый, промах отбора |
| **`needs_content`**, **worker set** | add-affected-test-selection D5 (the director's ruling after 1.2): a test file one of whose inputs is held on this machine as an LFS pointer is listed under `needs_content` (`suite.py affected` marks it; a local `run` never plays it and exits 4). The **worker set** is the affected files that go to a small worker (`scripts/suite/small_worker.sh`): every `needs_content` file, and the whole affected set when it is above 120 recorded CPU-s. | нужен контент, набор для воркера |
| `never-argmax-two-wave-v2` (pruning rule) | add-gate-v3 R10 ruling 9: the two-wave screen's pruning on a roster holding `k5_rf5x`: as `never-argmax-two-wave-v1`, but wave 2 (W2) = the wave-1 argmax winners ∪ every `k5_rf5x` member ∪ both `k5_rf5` selection members ∪ the pinned list at the line 0.99; `entity_planner` members are no longer always in. | правило отсечения по двум волнам, v2 |
| `attainable` / `investment_needed` / `out_of_reach` | rebuild-learned-stack D8.2, the hindsight plan ceiling's reading against the gate's margins: reached with investments as the reference played them; reached only with free investments; not reached even with hindsight (goes to the user). `C_accept`, `C_route`, `C_buy`, `C_all`: the chain's bounds, each freeing one more kind of decision. `C_work` (ruling 4, reported, never deciding): only the sub-orders the reference accepted, free in how much and when; R ≤ `C_work` ≤ `C_accept`. |
| `teacher_ahead` / `teacher_level` / `teacher_short` | rebuild-learned-stack D8.3 (rulings 23, 26): the forecast planner (`rb_teacher`) played as a stack against the reference R, per 12-producer cell with the world as the unit, by the 3 SE rule and deaths. Only `teacher_ahead` licenses training on its labels. |
| `licence` | Task 3.2's verdict on stage 3b (DAgger on the teacher): `teacher_ahead` (both 12-producer cells ahead), `secondary_rule` (calm ahead, shocked level, the teacher ahead on each of the 4 panel worlds and on at least 10 of 12 panel world-episodes, deaths not worse; ruling 26) or `none`. |
| `v_shocked` | Task 3.2's reported-only cell: V's two shocked `ws_wide` world-episodes at 42 producers, beside the calm (V) and shocked (panel) cells. |
| `r0_end` | Rebuild ruling 31.3 (reported, never deciding): the end-of-episode capacity ratio with the denominator held at reset, the mean over producers of their mean over capacity types of min(1, current / max capacity at reset). r (`r_end`) reads max live, so an upgrade lowers it while capacity grows; `r0_end` equals r for a stack that never upgrades. Reported beside r_end and the absolute capacity at reset and at the end (`cap_reset`, `cap_end`, `cap_max_reset`, `cap_max_end`). |
| **working capacity at the end**, `cap_end_ratio`, `end_capacity`, role `gate_run_down_reading` / `reported` | Rebuild ruling 35 (the user's decision, 2026-12-07): the gate's run-down guard is to read a stack's working (current) capacity at the end over the hindsight-baseline member's, in absolute units, at the margin 0.95 (the gate code follows in an add-gate-v3 ruling and an ADR superseding ADR-0072's statistic). Until then 3.2's reported cells carry it as `end_capacity.working_capacity` (role `gate_run_down_reading`: the capped mean over worlds of the per-world ratio `cap_end_ratio`), with r_end's ratio beside it (role `reported`). | рабочая мощность в конце |
| **tranche RB** | The compute allowed to rebuild-learned-stack: 150 vCPU-h. |
| **allowance** | The vCPU-h a run mode's stop must fit, less what its stage has billed; passed at launch (`--allowance-vcpu-h`), recorded with the size, never frozen (rebuild ruling 28: 27 for 1.3's main run, 32 for its 42 mode; ruling 33: 30 and 35). Not a tranche (the change's whole compute) nor a stage's share. |

## 9. Runs and infrastructure

| Term | Definition | Russian in chat |
|---|---|---|
| **research VM** | The small machine that holds the code, the records and the agent sessions. It runs nothing over about 2 minutes. | исследовательская машина |
| **worker** | An ephemeral Hetzner x86 machine for one run, deleted after its results are pulled. | облачная машина |
| **pod** | A rented Runpod machine (GPU runs; CPU runs moved to workers in November 2026). | под |
| **watchdog** | The detached process on the research VM that pulls a run's files and deletes the worker when the run's **exit marker** appears. | сторож |
| **dry run** | A driver run with filters at a short horizon, marked "not a reading". | пробный прогон |
| **run commit** | The 40-hex commit a run's code tree equals, recorded in its files. | коммит запуска |
| **experiment record** | The directory `experiments/EXP-NNNN-<title>/` with `RESULT.md` and the run's files. | запись эксперимента |
| **decision record (ADR)** | A numbered file in `docs/adr/` with one design decision and its reasons. | ADR |
| **change** | An OpenSpec change under `openspec/changes/`: proposal, design, tasks, spec delta. | изменение |
| **director / superviser** | The planning and analysing thread; the implementing and running thread. | директор / супервизор |
| **event store** | The per-cycle record of decisions, flows and state the domain returns, kept as Parquet **datasets** sealed by a **manifest** (ADR-0065). **Event replay** re-runs the domain on recorded decisions. | хранилище событий |
| **root-cause rule** | A failed or underperforming run has its cause diagnosed with evidence before any next strategy is proposed. | правило первопричины |
| **diagnostics registry** | `docs/DIAGNOSTICS.md`: known problems and the check that identifies each. | реестр диагностик |

## 10. Historical terms (arcs closed before the gate; kept for reading old records)

- **Reference bar**: `entity_planner+mpc_search`, the fixed strong policy of arcs 1 to 11. **Mined gap**: reference
  bar − champion on a mined world. **Mined-gap closure**, **harvest**: the share of a mined gap a retrained
  candidate recovered.
- **Game master**, **mining**, **task archive**, **curriculum replay**, **retention**, **preflight**, **novelty**,
  **normalized gap**, **failure classification**, **gap attribution / channel**, **tracks A / B / C**: the
  curriculum pipeline of EXP-0023 to EXP-0036 (HISTORY section 7).
- **Mining noise floor**: the admission rule of that pipeline (a gap of at least 2.0 units and a win fraction of at
  least 0.6). **Win fraction**: the share of paired episodes the reference bar won.
- **Promotion gate**: the checks a candidate had to clear before a human promoted it.
- **Transfer matrix**, **blind split**, **representability probe**, **oracle relabeling**, **augment (vs replace)**,
  **warm start**: evaluation and training tools of the same arcs.
- **Search / `mpc_search`**, **lookahead / rollout**: the per-cycle search over candidate routings by cloning the
  economy and playing it forward.
- **Score model / scorer**, **planner**, **allocator**, **entity view**, **product stream**, **logit / softmax**,
  **masked loss**: the model design of EXP-0010 to EXP-0022 (ARCHITECTURE.md).
- **PPO**, **critic**: the first training method, abandoned for want of a learning signal.
- **Envelope**: the old word for the hindsight baseline. Old data columns keep it.

## 11. Abbreviations

M1 to M6: the milestones (measurement gate, shocks, development audit, ordering ladder, producer learning, joint
learned stack). EXP: experiment. ADR: decision record. TTL: order lifetime. ES: evolution strategies. SE: standard
error. X, Y, q: side-effect parameters. R: replicates. ρ: tightness. C, B2, B_base, B_lp: world ceiling and its
bounds. F_A to F_D, F_R1, F_R, F_RX, F_L: hindsight bounds of EXP-0140 and EXP-0141. Φ: the M6 potential. γ: credit
horizon. S, A, B, T: the role-swap arms of EXP-0054. PoC-A, PoC-B, PoC-C: the three M3 proofs of concept.

## 12. Russian words for the domain language

The English definitions are in CLAUDE.md, *Domain Language*. In chat with the user:

| English | Russian | Not |
|---|---|---|
| producing agent | производитель | фабрика |
| ordering agent | заказывающий агент | брокер, распределитель |
| consumer | потребитель | клиент |
| token | токен | деньги, валюта |
| emission | эмиссия | — |
| investment fund | инвестиционный фонд, фонд | резерв, казна |
| capacity, capacity type | мощность, тип мощности | ресурс |
| inventory | запас | — |
| process sheet | рецепт (технологическая карта in the user's own words) | — |
| product, primal, composite | продукт, первичный, составной | товар |
| input product | входной продукт | сырьё, unless the product is primal |
| degradation, restoration, upgrade | износ, восстановление, расширение мощности | ремонт |
| investment | инвестиция | — |
| order, sub-order, bid | заказ, часть заказа, ставка | заявка (that is an ask) |
| auction | аукцион | рынок |
| cut-off price, entry price | цена отсечения, цена входа | рыночная цена |
| receipts | полученные токены | доход, прибыль |
| TTL, order lifetime | срок жизни заказа | таймаут |
| cycle, episode, horizon | цикл, эпизод, горизонт | ход, раунд (a "round" is the user's word for a cycle in the fund's rule) |
| shock, capacity hit, outage | шок, удар по мощности, простой | авария |
| system death | смерть системы | коллапс |
| derived demand | спрос по цепочке | прогноз |
| placed-demand history | история размещённого спроса | прогноз, спрос по открытым заказам |
| market view | рыночные наблюдения | — |
| world, world space | мир, пространство миров | сценарий |
