-- Input buying by chain tier (rebuild ruling 64; the director's scratch `loop_cause_ruling64.py`): per arm, world and
-- tier, the replenishment orders the tier's producers placed and that resolved within the episode (an order still open
-- at the episode's end is left out, as in the director's script): count, units asked, units delivered and the delivered
-- share (order_resolved.completed_qty), the mean and largest order, the share of producer-cycles with an ask, and the
-- units asked per quarter of the episode (cycles 1-25, 26-50, 51-75, 76-100). A producer's tier is that of the deepest
-- product it declares: `raw` (recipe level 0), `final` (the world's top level), else `intermediate`; a product's
-- level is the longest input path below it (`fund_trace.producer_roles`). Equals a Python reading of the recorded
-- orders (tests/test_event_replenish_by_tier.py).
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
prod_lv AS (
    SELECT w.episode_id, w.producer, max(l.lv) AS lv
    FROM world_producers w, unnest(from_json(w.produces, '["INTEGER"]')) AS u(x)
    JOIN level l ON l.episode_id = w.episode_id AND l.product = u.x
    GROUP BY w.episode_id, w.producer
),
tier AS (
    SELECT p.episode_id, p.producer,
           CASE WHEN p.lv = 0 THEN 'raw' WHEN p.lv = t.top THEN 'final' ELSE 'intermediate' END AS tier
    FROM prod_lv p JOIN top t USING (episode_id)
),
orders AS (
    SELECT o.episode_id, o.cycle, o.owner, o.quantity, r.completed_qty
    FROM order_placed o JOIN order_resolved r ON r.episode_id = o.episode_id AND r.order_id = o.order_id
    WHERE o.kind = 'replenishment'
),
cycles AS (SELECT episode_id, count(DISTINCT cycle) AS n FROM producer_command GROUP BY episode_id),
asked_cycles AS (SELECT DISTINCT episode_id, cycle, owner FROM orders)
SELECT e.arm, e.world, t.tier,
       count(o.quantity) AS orders, coalesce(sum(o.quantity), 0) AS asked, coalesce(sum(o.completed_qty), 0) AS delivered,
       sum(o.completed_qty) / sum(o.quantity) AS delivered_share, avg(o.quantity) AS mean_order, max(o.quantity) AS max_order,
       (SELECT count(*) FROM asked_cycles a JOIN tier tt ON tt.episode_id = a.episode_id AND tt.producer = a.owner
        WHERE a.episode_id = e.episode_id AND tt.tier = t.tier)
           / (any_value(c.n) * count(DISTINCT t.producer)) AS ask_cycle_share,
       coalesce(sum(CASE WHEN o.cycle BETWEEN 1 AND 25 THEN o.quantity END), 0) AS asked_q1,
       coalesce(sum(CASE WHEN o.cycle BETWEEN 26 AND 50 THEN o.quantity END), 0) AS asked_q2,
       coalesce(sum(CASE WHEN o.cycle BETWEEN 51 AND 75 THEN o.quantity END), 0) AS asked_q3,
       coalesce(sum(CASE WHEN o.cycle BETWEEN 76 AND 100 THEN o.quantity END), 0) AS asked_q4
FROM tier t
JOIN episodes e ON e.episode_id = t.episode_id
JOIN cycles c ON c.episode_id = t.episode_id
LEFT JOIN orders o ON o.episode_id = t.episode_id AND o.owner = t.producer
GROUP BY e.episode_id, e.arm, e.world, t.tier
ORDER BY e.world, e.arm, t.tier;
