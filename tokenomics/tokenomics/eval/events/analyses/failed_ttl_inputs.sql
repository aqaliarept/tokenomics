-- Did the supplier hold the inputs when it accepted an order it then failed to make? (rebuild ruling 74's
-- discriminating check on EXP-0172's read at 42). One row per arm, world-episode, supplier tier, order kind and class,
-- over the bids that were accepted and then failed for the order's lifetime (`bid_outcome` failed / ttl). A bid's input
-- need is its reservation's (`reservation_state.inputs`, the first snapshot that holds it: the end of its acceptance
-- cycle); the supplier's position is read at its acceptance decision, the end-of-cycle snapshot of the cycle before
-- (`level_from_asks.sql`'s convention: stock from `producer_stock`, inbound from `producer_state.outstanding_inbound`).
-- Classes, per bid (every input it needs must pass): `held` (stock covers the need), `inbound` (stock does not, stock +
-- inbound does), `missing` (stock + inbound does not), `no_inputs` (a primal product: nothing needed). `held_all`
-- counts the bids whose supplier's stock at the end of the acceptance cycle (after that cycle's production and
-- deliveries) still covered the summed need of all its reservations of those inputs then held (the bid competes with
-- them): `held` without `held_all` = the supplier accepted more than its stock covered in total. Reading: `missing` and `inbound` dominate -> the supplier accepted orders it held no
-- inputs for (the accept rule, ruling 74's (ii)); `held` dominates -> it held them and still failed (capacity or
-- priority, neither the inputs nor the level).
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
failed AS (
    SELECT episode_id, bid_key, producer, order_kind FROM bid_outcome WHERE outcome = 'failed' AND reason = 'ttl'
),
accepted AS (
    SELECT episode_id, bid_key, min(CAST(cycle AS INTEGER)) AS acc_cycle FROM bid_outcome WHERE outcome = 'accepted'
    GROUP BY ALL
),
res AS (
    SELECT episode_id, bid_key, arg_min(inputs, CAST(cycle AS INTEGER)) AS inputs, arg_min(quantity, CAST(cycle AS INTEGER)) AS quantity
    FROM reservation_state GROUP BY ALL
),
need AS (
    SELECT f.episode_id, f.bid_key, f.producer, f.order_kind, a.acc_cycle, r.quantity,
           CAST(x[1] AS INTEGER) AS input, CAST(x[2] AS BIGINT) AS need
    FROM failed f JOIN accepted a USING (episode_id, bid_key) JOIN res r USING (episode_id, bid_key)
    LEFT JOIN unnest(from_json(r.inputs, '[["BIGINT"]]')) AS u(x) ON true
),
inbound AS (
    SELECT s.episode_id, s.cycle, s.producer, CAST(a[1] AS INTEGER) AS input, CAST(a[2] AS BIGINT) AS qty
    FROM producer_state s, unnest(from_json(s.outstanding_inbound, '[["BIGINT"]]')) AS t(a)
),
all_need AS (
    SELECT r.episode_id, CAST(r.cycle AS INTEGER) AS cycle, r.producer, CAST(x[1] AS INTEGER) AS input,
           sum(CAST(x[2] AS BIGINT)) AS total
    FROM reservation_state r, unnest(from_json(r.inputs, '[["BIGINT"]]')) AS u(x)
    GROUP BY ALL
),
per_input AS (
    SELECT n.*, coalesce(st.quantity, 0) AS stock, coalesce(ib.qty, 0) AS inb, coalesce(al.total, n.need) AS all_total,
           coalesce(se.quantity, 0) AS stock_end
    FROM need n
    LEFT JOIN producer_stock st ON st.episode_id = n.episode_id AND st.cycle = n.acc_cycle - 1
                               AND st.producer = n.producer AND st.product = n.input
    LEFT JOIN inbound ib ON ib.episode_id = n.episode_id AND ib.cycle = n.acc_cycle - 1 AND ib.producer = n.producer
                        AND ib.input = n.input
    LEFT JOIN producer_stock se ON se.episode_id = n.episode_id AND se.cycle = n.acc_cycle
                               AND se.producer = n.producer AND se.product = n.input
    LEFT JOIN all_need al ON al.episode_id = n.episode_id AND al.cycle = n.acc_cycle AND al.producer = n.producer
                         AND al.input = n.input
),
per_bid AS (
    SELECT episode_id, bid_key, producer, order_kind, any_value(quantity) AS quantity,
           CASE WHEN count(input) = 0 THEN 'no_inputs'
                WHEN bool_and(stock >= need) THEN 'held'
                WHEN bool_and(stock + inb >= need) THEN 'inbound'
                ELSE 'missing' END AS class,
           count(input) > 0 AND bool_and(stock_end >= all_total) AS held_all
    FROM per_input GROUP BY ALL
)
SELECT e.arm, e.world, e.episode_seed AS episode, b.episode_id, t.tier AS supplier_tier, b.order_kind, b.class,
       count(*) AS bids, sum(b.quantity) AS units, count(*) FILTER (WHERE b.held_all) AS held_all
FROM per_bid b JOIN episodes e USING (episode_id)
LEFT JOIN tier t ON t.episode_id = b.episode_id AND t.producer = b.producer
GROUP BY e.arm, e.world, e.episode_seed, b.episode_id, t.tier, b.order_kind, b.class
ORDER BY e.world, e.episode_seed, e.arm, supplier_tier, b.order_kind, b.class;
