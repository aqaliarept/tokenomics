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
