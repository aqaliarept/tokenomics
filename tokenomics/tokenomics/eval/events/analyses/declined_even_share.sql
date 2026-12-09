-- Could an even share of stock make a declined sub-order? (rebuild ruling 79, the director's addition; `s5`'s V plays,
-- EXP-0176). For every bid rejected `declined` at its supplier's accept turn (consumer and input orders), its input
-- need per input (`bid_routed.inputs`) against the mean stock of that input held at the end of the previous cycle by the
-- producers that declare the bid's product (`producer_stock`; a declarer without a row holds 0). `even_short`: some
-- input's need exceeds that mean (an even share of the tier's stock cannot make one sub-order). Per arm, world-episode,
-- order kind and supplier tier: the declined bids, their units and the bids an even share could not make.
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
dec AS (
    SELECT o.episode_id, o.cycle, o.bid_key, o.producer, o.order_kind, r.product, r.quantity, r.inputs
    FROM bid_outcome o JOIN bid_routed r ON r.episode_id = o.episode_id AND r.bid_key = o.bid_key
    WHERE o.outcome = 'rejected' AND o.reason = 'declined' AND o.order_kind IN ('consumer', 'replenishment')
),
dec_in AS (
    SELECT d.episode_id, d.cycle, d.bid_key, d.product, CAST(json_extract(x, '$[0]') AS INTEGER) AS input_product,
           CAST(json_extract(x, '$[1]') AS BIGINT) AS need
    FROM dec d, unnest(from_json(d.inputs, '["JSON"]')) AS t(x)
),
ndecl AS (SELECT episode_id, product, count(*) AS n FROM declared GROUP BY ALL),
held AS (
    SELECT di.episode_id, di.bid_key, di.input_product, di.need,
           coalesce(sum(s.quantity), 0) / any_value(nd.n) AS mean_stock
    FROM dec_in di JOIN declared dc ON dc.episode_id = di.episode_id AND dc.product = di.product
    JOIN ndecl nd ON nd.episode_id = di.episode_id AND nd.product = di.product
    LEFT JOIN producer_stock s ON s.episode_id = di.episode_id AND s.producer = dc.producer
         AND s.product = di.input_product AND s.cycle = di.cycle - 1
    GROUP BY ALL
),
short AS (SELECT episode_id, bid_key, bool_or(need > mean_stock) AS even_short FROM held GROUP BY ALL)
SELECT e.arm, e.world, e.episode_seed AS episode, d.episode_id, e.job_key, d.order_kind,
       coalesce(t.tier, 'unknown') AS supplier_tier, count(*) AS declined, sum(d.quantity) AS declined_units,
       count(*) FILTER (WHERE coalesce(s.even_short, false)) AS even_short
FROM dec d JOIN episodes e USING (episode_id)
LEFT JOIN short s ON s.episode_id = d.episode_id AND s.bid_key = d.bid_key
LEFT JOIN tier t ON t.episode_id = d.episode_id AND t.producer = d.producer
GROUP BY ALL
ORDER BY e.world, e.episode_seed, e.job_key, d.order_kind, supplier_tier;
