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
