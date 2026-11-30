# The user's decisions (verbatim)

2026-11-30, after the director's explanation of EXP-0146's diagnosis (the price per unit falls with the order's
size, an order is all or nothing):

> Логично было бы строить частичную доставку, и метрикой сделать не только количество полностью поствленных заказов
> но и количество единиц. Тогда сплит заказов который был исключен ранее поиобретает смысл.
> Плюс производитель должен иметь обученную политику того какие заказы брать в работу и какие принимать с аукциона
> со штрафом приема заказов и последующи их невыполнениеи

Asked with the tool the same day:

- "Частичная доставка: на каком уровне заказ может быть выполнен частично?" → **"По частям заказа"**: every
  completed part of a split order counts; a producer still makes its part whole. (Not chosen: also inside a part;
  first by part and then inside.)
- "Когда отбирать миры v3?" → **"После частичной доставки"**: the gate's code and timing continue; the pilot and the
  screen wait for the new rule.

Earlier the same day: tokens are for distribution only, never accumulation; the consumer refund stays
(`/srv/research/tokenomics/docs/world-assumptions.md`, section 0).
