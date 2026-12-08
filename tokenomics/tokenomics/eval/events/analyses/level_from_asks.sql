-- The level a stack bought up to, recovered from its recorded asks (EXP-0169's diagnosis, rebuild ruling 66; DIAGNOSTICS
-- 65). A level-buying stack's policy asks max(0, level - position) for each input, the position being the producer's
-- stock of the input plus its outstanding inbound when it decides. The env's decode then fits the producer's asks
-- jointly into its inventory headroom H = limit - held - inbound (ADR-0025): asks summing to more than H are scaled to
-- exactly H. So on a producer-cycle whose recorded asks sum to less than H (`bound` false) each recorded ask is the
-- policy's, and ask + position = max(level, position): the level wherever the ask is positive. Where `bound` is true
-- the policy's asks are only known to sum to at least H.
-- The state at cycle t's decision is read from the end-of-cycle snapshot of t - 1 (nothing between that snapshot and
-- the producing decision moves stock, inbound or the limit); at cycle 1 stock and inbound are 0 and the limit is the
-- world's (the worlds start empty).
-- One row per producer, input it buys (an input of a product it declares) and cycle: the recorded ask (0 when the
-- command lists none), the position, `ask_plus_position`, `positive`, the producer-cycle's headroom, asks total and
-- `bound`, the producer's tier (`replenish_by_tier.sql`'s rule) and its total stock at decision time. Read by
-- tests/test_event_level_from_asks.py against `label_decision`'s levels where the labeller drove.
WITH RECURSIVE depth(episode_id, product, d) AS (
    SELECT DISTINCT s.episode_id, s.product, 0 FROM world_sheets s
    WHERE NOT EXISTS (SELECT 1 FROM world_sheets i WHERE i.episode_id = s.episode_id AND i.product = s.product
                      AND i.kind = 'input')
    UNION ALL
    SELECT s.episode_id, s.product, depth.d + 1 FROM world_sheets s
    JOIN depth ON s.episode_id = depth.episode_id AND s.kind = 'input' AND s.input_product = depth.product
),
level AS (SELECT episode_id, product, max(d) AS lv FROM depth GROUP BY episode_id, product),
top AS (SELECT episode_id, max(lv) AS top FROM level GROUP BY episode_id),
declared AS (
    SELECT w.episode_id, w.producer, u.x AS product
    FROM world_producers w, unnest(from_json(w.produces, '["INTEGER"]')) AS u(x)
),
tier AS (
    SELECT d.episode_id, d.producer,
           CASE WHEN max(l.lv) = 0 THEN 'raw' WHEN max(l.lv) = any_value(t.top) THEN 'final' ELSE 'intermediate' END AS tier
    FROM declared d JOIN level l USING (episode_id, product) JOIN top t USING (episode_id)
    GROUP BY d.episode_id, d.producer
),
buys AS (
    SELECT DISTINCT d.episode_id, d.producer, s.input_product AS input
    FROM declared d JOIN world_sheets s ON s.episode_id = d.episode_id AND s.product = d.product AND s.kind = 'input'
),
asks AS (
    SELECT c.episode_id, c.cycle, c.producer, CAST(a[1] AS INTEGER) AS input, CAST(a[2] AS BIGINT) AS ask
    FROM producer_command c, unnest(from_json(c.replenishments, '[["BIGINT"]]')) AS t(a)
),
inbound AS (
    SELECT s.episode_id, s.cycle, s.producer, CAST(a[1] AS INTEGER) AS input, CAST(a[2] AS BIGINT) AS qty
    FROM producer_state s, unnest(from_json(s.outstanding_inbound, '[["BIGINT"]]')) AS t(a)
),
held AS (SELECT episode_id, cycle, producer, sum(quantity) AS total FROM producer_stock GROUP BY ALL),
inbound_total AS (SELECT episode_id, cycle, producer, sum(qty) AS total FROM inbound GROUP BY ALL),
asked_total AS (SELECT episode_id, cycle, producer, sum(ask) AS total FROM asks GROUP BY ALL),
room AS (
    SELECT c.episode_id, c.cycle, c.producer,
           CASE WHEN c.cycle = 1 THEN w.inventory_limit ELSE ps.inventory_limit END
             - coalesce(h.total, 0) - coalesce(it.total, 0) AS headroom,
           coalesce(atl.total, 0) AS asks_total
    FROM (SELECT DISTINCT episode_id, cycle, producer FROM producer_command) c
    JOIN world_producers w ON w.episode_id = c.episode_id AND w.producer = c.producer
    LEFT JOIN producer_state ps ON ps.episode_id = c.episode_id AND ps.cycle = c.cycle - 1 AND ps.producer = c.producer
    LEFT JOIN held h ON h.episode_id = c.episode_id AND h.cycle = c.cycle - 1 AND h.producer = c.producer
    LEFT JOIN inbound_total it ON it.episode_id = c.episode_id AND it.cycle = c.cycle - 1 AND it.producer = c.producer
    LEFT JOIN asked_total atl ON atl.episode_id = c.episode_id AND atl.cycle = c.cycle AND atl.producer = c.producer
),
dec AS (
    SELECT b.episode_id, c.cycle, b.producer, b.input,
           coalesce(a.ask, 0) AS ask,
           coalesce(st.quantity, 0) + coalesce(ib.qty, 0) AS position,
           coalesce(h.total, 0) AS stock_total, r.headroom, r.asks_total, r.asks_total >= greatest(r.headroom, 0) AS bound
    FROM buys b
    JOIN (SELECT DISTINCT episode_id, cycle, producer FROM producer_command) c
      ON c.episode_id = b.episode_id AND c.producer = b.producer
    LEFT JOIN asks a ON a.episode_id = b.episode_id AND a.cycle = c.cycle AND a.producer = b.producer AND a.input = b.input
    LEFT JOIN producer_stock st ON st.episode_id = b.episode_id AND st.cycle = c.cycle - 1 AND st.producer = b.producer
                               AND st.product = b.input
    LEFT JOIN inbound ib ON ib.episode_id = b.episode_id AND ib.cycle = c.cycle - 1 AND ib.producer = b.producer
                        AND ib.input = b.input
    LEFT JOIN held h ON h.episode_id = b.episode_id AND h.cycle = c.cycle - 1 AND h.producer = b.producer
    JOIN room r ON r.episode_id = b.episode_id AND r.cycle = c.cycle AND r.producer = b.producer
)
SELECT e.arm, e.world, e.episode_seed AS episode, d.episode_id, t.tier, d.producer, d.input, d.cycle, d.ask, d.position,
       d.ask + d.position AS ask_plus_position, d.ask > 0 AS positive, d.headroom, d.asks_total, d.bound, d.stock_total
FROM dec d JOIN episodes e USING (episode_id) JOIN tier t ON t.episode_id = d.episode_id AND t.producer = d.producer
ORDER BY e.world, e.arm, d.producer, d.input, d.cycle;
