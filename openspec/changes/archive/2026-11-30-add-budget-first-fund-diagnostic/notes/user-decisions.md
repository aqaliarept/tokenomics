# User decisions

2026-11-30. The director had explained that a producing agent does not know its budget when it orders. The
user:

> мне кажется это очень странной логикой, что скажешь? нельзя размещать заказ без денег это нарушает обратную
> связь от доли в фонде и возможности влиять на цены на инвест продукты и сырье через фонд

The director agreed (the budget is computed after the asks; order tokens are fixed costs, so the fund's share
never reaches prices upstream) and corrected an earlier statement of its own: the ceiling arm of EXP-0143 says
nothing about a design where budgets move prices. Asked how to proceed, the user chose **"Чтение идёт,
переделку проектирую рядом"**: the confirmation read of the spill rule continues, the director designs the
redesign beside it, and adoption of any rule waits for both.

The director then proposed a mechanism (budget before ordering; the budget spent whole; share by tokens
received) and two stages: a cheap mechanical diagnostic, then the full redesign with a decision record and
rebuilt stacks only if the diagnostic is not worse than the spill rule. The user: **"Да, как предложено"**
(over: share by price instead of by sum; the full redesign at once; discuss the mechanism first).

Director's choices in this plan (not the user's words): the smoothing of receipts (EMA 0.5), the equal floor
(10% of the fund), spreading in proportion to cost, the bar as the deciding stack, EXP-0143's recorded rows as
the references, the reading names.

## 2026-11-30, later: the original requirement

While the plan was being written the user added:

> насколько я помню изначальные требования что фонд распределяется на основе цены отсечения в предыдущем
> раунде. В самом первом раунде когда нет истории делим поровну

Checked against the code: the cut-off price used is the previous round's (each producer holds the price of its
last round with an accepted bid), and the first round is an equal split. Two differences from that requirement:
the split is made after the asks and only among the producers that asked in the cycle, so a budget cannot be
known before ordering; and once any producer has a price, a producer without history gets only the rounding
remainder, not an equal share.

Director's decision (not the user's words): the diagnostic plays two mechanisms instead of one. `spend_cutoff`
restores the requirement as recalled (budgets before ordering for every producer, by the previous round's
cut-off price, equal where there is no history) and adds the whole-budget spending; `spend_receipts` is the
alternative share the user accepted earlier that day. If both qualify and do not differ, stage 2 builds on
`spend_cutoff`.

## 2026-11-30, later: restore the original mechanism

The director traced the history: in the first emulator (2 March 2025) the cycle already had orders before the
fund's split, among the orders placed, by the producer's cut-off price, with an equal split where there is no
history, and an order received its whole share; the port of 13 June 2026 kept that; the redesign of 14 June
2026 added input purchases, the split per producer and the fixed cost that caps an order's tokens. The user:

> Ок, тогда давай восстановим изначальный цикл

Asked how, the user chose **"Ввести и сразу измерить"** (the mechanism as a world rule, this diagnostic with
it as the main candidate, then a decision record for new world sets, the gate re-screened, the stacks rebuilt)
over adopting at once, and **"Отменить"** for add-fund-rule-confirmation's run.

What "restored" means here (director's reading, shown to the user before the question): the share by the
previous round's cut-off price with the equal share where there is no history; the share spent whole as the
orders' tokens; the budget known before ordering; kept from later: the split per producer, and within a
producer in proportion to the orders' costs. That is `spend_cutoff`, now the deciding mechanism;
`spend_receipts` stays as a reported comparison. The default code path is not edited: experiments v27 to v33
stay reproducible, and new world sets would set the rule.

## 2026-11-30, later: the budget in observations

> Разве нам не нужно добавить количество денег в наблюдения? Чтобы произволитель заказывад в пределах
> доступных средств.

Director's answer: yes, for a learned producing agent, and it belongs to adoption, not to this diagnostic.
Here the bar's planner receives the budget directly (D1.3); the learned stack's observations stay as they
are, because a new observation feature changes the input its checkpoints were trained on, so it could not be
played at all. The adoption record must therefore include the budget in the producing agent's observations
(and the stacks rebuilt on it); D7 already names it. Under the restored mechanism the budget is spent whole
whatever is ordered, so the observation serves to choose quantities against the price the budget can pay,
not to prevent overspending.

## 2026-11-30, later: prices per product in observations

> Он должен видеть не просто макс цену и цену отсечения на конкретный продукт

Director's reading (the sentence is elliptical; told to the user as a reading): the agent that splits the
budget should see, for each product it buys, last round's highest accepted price and cut-off price for that
product, not only a supplier's single cut-off price. Today the domain keeps one price per producer
(`ProducerInfo.cut_off_price`: the lowest accepted bid price over all its products, in tokens per capacity
unit); no per-product price and no maximum exist. For adoption, not this diagnostic: a per-product price
statistic folded at the end of a cycle (pure domain), in tokens per product unit, beside the supplier's
overall cut-off (a supplier's capacity is shared across its products, so a product's own cut-off can overstate
the price needed). Before it becomes an observation, the ranges are computed from this read's recorded events
(each bid's tokens, quantity and outcome) to show how wide they are.

> Важная оговорка что цены он должен видеть в рмках как всей экономики так и и для конкретного поставщика

Recorded for the adoption record: the per-product prices (highest accepted, cut-off) at two levels, over the
whole economy (all suppliers declaring the product) and per supplier. Director's notes: the per-supplier,
per-product level sits beside the producer-product telemetry the ordering agent already reads (ADR-0058); an
order's tokens are fixed at the fund step, before its supplier is chosen, so the record must say how the split
and the routing use the two levels (economy level for the split, supplier level for the routing, or a split
made per supplier). The event analysis of the price ranges is made at both levels.

## 2026-11-30, later: what else to add to observations (director's advice, asked by the user)

> Что бы ты еще посоветовал добавить в наблюдения ?

Advice given, for the adoption record, each item tied to a diagnosed loss; none decided by the user yet:

1. Demand derived through the recipe tree, net of the product's stock already downstream. Today
   `domain/producer_view.py` gives a producer the open consumer demand of its own products only
   (`_open_consumer_qty`), which is zero for an intermediate or raw producer. Cause addressed: EXP-0141 (demand
   not visible upstream leads class B in all four cells).
2. The outcome of the producer's own input orders per input product, with the reason of a loss (price,
   capacity, outage), at economy and supplier level. `InputRow` has no such history ("requestor-side
   replenishment EMAs are deferred"). Needed for a budget split: more tokens help only where price lost.
3. Delivery delay per input product (EXP-0142: inputs late; the slow step is the intermediate supplier's
   acceptance).
4. Tokens received last round and the producer's share of the fund (what sets its next budget).

Not to add: shocks ahead of time (ADR-0055), other agents' decisions of the same cycle. Caution stated:
observations do not replace a learning signal (EXP-0138); each signal is first checked on this read's
recorded events, then one decision record and one rebuild cover all of them.

## 2026-11-30, after EXP-0145: adoption

Asked how to proceed with ADR-0068 (the director recommended a confirmation on fresh worlds first), the user chose:

> Внедрять сразу

and, on the records: "Push + archive (Recommended)". ADR-0068 is accepted as of that answer; its point 3 now says
no confirmation precedes adoption and the reserved worlds `m6-fund-v1` serve the independent read of the rebuilt
stack. The adoption is planned in its own change.
