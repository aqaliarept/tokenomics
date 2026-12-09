-- `label_assignment.sql` with each order counted once, at its first routing (rebuild ruling 80, the repair of ruling
-- 79's measure (1): a declined sub-order routed again in a later cycle no longer adds its need again; bids of the
-- order's first routing cycle only, a split order's several bids of that cycle all kept). Otherwise as that query:
-- The final tier's level labels against the orders routed to it (rebuild ruling 79; round C, EXP-0176): one row per
-- labelled final-tier producer decision and input product g (`label_decision`, role `producer`; `label_action.level`
-- = the integer level L the labeller asked the producer to buy g up to, ceil'd), with the input need of g of the bids
-- routed to that producer in the label's window, cycles c .. c + 2 (`bid_routed.inputs`: the bid's quantity x the
-- recipe; the level is the plan's consumption over three cycles from the state it is asked on, ruling 77), and the
-- same need routed to every final-tier producer declaring a product that takes g. Read by `eval/rb_record_read79.py`:
-- per product the summed labels against the routed need, and within a product and cycle the label against the orders
-- each producer received. Needs the driver tables attached (`driver_tables.attach_views`).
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
labels AS (
    SELECT l.episode_id, l.cycle, l.agent AS producer, CAST(k AS INTEGER) AS input_product,
           CAST(json_extract(l.label_action, '$.level."' || k || '"') AS DOUBLE) AS label
    FROM label_decision l, unnest(json_keys(json_extract(l.label_action, '$.level'))) AS u(k)
    WHERE l.role = 'producer'
),
first AS (SELECT episode_id, order_id, min(cycle) AS c0 FROM bid_routed GROUP BY ALL),
need AS (
    SELECT b.episode_id, b.cycle, b.producer, CAST(json_extract(x, '$[0]') AS INTEGER) AS input_product,
           sum(CAST(json_extract(x, '$[1]') AS BIGINT)) AS qty
    FROM bid_routed b JOIN first f ON f.episode_id = b.episode_id AND f.order_id = b.order_id AND f.c0 = b.cycle,
         unnest(from_json(b.inputs, '["JSON"]')) AS t(x)
    GROUP BY ALL
),
got AS (
    SELECT l.episode_id, l.cycle, l.producer, l.input_product, l.label,
           coalesce(sum(n.qty), 0) AS received
    FROM labels l LEFT JOIN need n ON n.episode_id = l.episode_id AND n.producer = l.producer
         AND n.input_product = l.input_product AND n.cycle BETWEEN l.cycle AND l.cycle + 2
    GROUP BY ALL
)
SELECT e.arm, e.world, e.episode_seed AS episode, g.episode_id, e.job_key, g.cycle, g.producer, g.input_product,
       g.label, g.received
FROM got g JOIN episodes e USING (episode_id)
JOIN tier t ON t.episode_id = g.episode_id AND t.producer = g.producer
WHERE t.tier = 'final'
ORDER BY g.episode_id, g.cycle, g.input_product, g.producer;
