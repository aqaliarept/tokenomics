# User decisions

2026-11-29, when the director named the fund's split as a possible limit of the input flow:

> Да про фонд интересная идея, это сейчас хардкоженное правило и возможно его нужно сделать адаптивным или
> третьим типом агентов

> Еще интересен вопрос что цена отсечения это цена одного товара а производитель производит несколько, тут
> тоже может возникнуть дисбаланс

The director's stated order then: measure first (EXP-0142's fund accounting), then fund-rule variants as
diagnostic arms to size the prize, then the user decides between an adaptive rule and a fund agent (ADR).

2026-11-30, after EXP-0142 (final producers get 86% of the fund and spend a fifth of it; a third to a half of
raw-input orders are never funded): asked what comes next, the user chose **"Сначала диагностика фонда"**
(over the event store first, and over both at once), and **"Push + archive"** for EXP-0142.

Director's decisions in this plan (not the user's words): the diagnostic replays EXP-0139's worlds instead of
drawing fresh ones (speed, the recorded reference rows, comparability with EXP-0142), so its readings are
marked diagnostic and adopt nothing; the deciding line for `lever` is 5% of delivered units; `all_asks` is a
ceiling only.
