# User decisions

All from the director thread, 2026-11-30, while add-budget-first-fund-diagnostic was being built. The exchange
is also in that change's `notes/user-decisions.md`.

> Разве нам не нужно добавить количество денег в наблюдения? Чтобы произволитель заказывад в пределах
> доступных средств.

> Он должен видеть не просто макс цену и цену отсечения на конкретный продукт

Director's reading, told to the user and not corrected: per product the agent buys, last round's highest
accepted price and cut-off price, not only a supplier's single cut-off price.

> Важная оговорка что цены он должен видеть в рмках как всей экономики так и и для конкретного поставщика

> Что бы ты еще посоветовал добавить в наблюдения ?

The director advised four more signals (derived demand net of downstream stock; the outcome of the producer's
own input orders with the reason; delivery delay; tokens received and the share of the fund), named shocks
ahead of time and same-cycle decisions as not to add, and said he would first check each signal on recorded
events.

> Отлично, добавляй

Director's reading: the signals are decided. This change builds them as an opt-in market view and feature
version; the check on recorded events is reported and removes nothing. One correction to the advice, told to
the user: the reason "outage" stays hidden (ADR-0055, ADR-0061 D2), so losses to an outage read as `hidden`.
The share of the fund is covered by the budget and its share (design.md D2.1).

## 2026-11-30, later: memory for pricing

The director had added the producer's own last price per product (design.md ruling 7) and asked whether the
user objected.

> Да, агент должен обладать паматью чтобы назначать цены выше если заказ был отклонен раньше

Director's reading: the own-price signal is confirmed, and the agent needs a memory of rejections on price so it
can raise its price. Built as statistics in the market view (design.md ruling 8: the price of the most recent
bid lost on price and of the most recent accepted bid, per product, at both levels, with age), not as a
recurrent network; told to the user so he can object. Open for the adoption record: whether tokens may be added
to an order that is still open (today they cannot).

## 2026-11-30, later: one price over all capacity types

> Объединение всех типов мощностей это сомнительное решение, как думаещь?

Director's answer: questionable as a rule, dormant in practice. A bid's price divides its tokens by the sum of
capacity units over all types, so with several types a bid heavy in an abundant type and light in the scarce one
is ranked below a bid that uses only the scarce type, and the cut-off does not say which type is scarce. Checked
on EXP-0144's 144 recorded world configurations and on `config/phase1.json`: every producer owns exactly one
capacity type and every recipe requires exactly one, so the sum has one term everywhere and no result so far was
touched by it. No change proposed now. For the adoption record: name the limitation; when a world with
multi-type producers enters the world space, the price needs the binding type (or a cut-off per type), a world
rule with its own decision record.

> Нам определенно надо сделать несколько типов мощностей у одного производителя но возможно позже.

Recorded as a roadmap decision of the user's: producers with several capacity types are wanted, timing open
(later). Consequences the director draws, none built now: (1) the market view and feature version `v5` must not
assume one capacity type per producer or per recipe (the entry price is already defined over a recipe's
capacity units; tests include a two-type producer on a hand-built world); (2) the adoption record names the
pooled price as a rule to revisit with that change (price on the binding type, or a cut-off per type);
(3) multi-type producers are a new axis of the world space, with its own change and decision record when the
user schedules it.
