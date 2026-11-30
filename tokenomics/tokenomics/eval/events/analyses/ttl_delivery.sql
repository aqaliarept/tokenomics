-- add-ttl-under-budget-first D2 / D4: per episode, the order lifetime every order of the episode carried (its world's
-- `order_ttl`; D2 reads it at reset too) and the delivery of input orders (kind `replenishment`): how many were placed,
-- delivered, rejected or still open at the episode's end, and the delay from placement to delivery in cycles.
-- One delivery row per delivered input order; cycles cast before subtracting (USMALLINT). Three disjoint classes sum
-- to input_orders: delivered (a delivery row), not_delivered (no delivery row, resolved, e.g. expired or rejected),
-- open_at_end (no delivery row, not resolved when the episode ended).
WITH lifetimes AS (
    SELECT episode_id, min(ttl) AS ttl_min, max(ttl) AS ttl_max, count(*) AS orders
    FROM order_placed GROUP BY episode_id
), placed AS (
    SELECT episode_id, order_id, CAST(cycle AS INTEGER) AS placed_cycle
    FROM order_placed WHERE kind = 'replenishment'
), delivered AS (
    SELECT episode_id, order_id, min(CAST(cycle AS INTEGER)) AS delivered_cycle
    FROM delivery GROUP BY episode_id, order_id
), resolved AS (
    SELECT episode_id, order_id, outcome FROM order_resolved WHERE kind = 'replenishment'
), inputs AS (
    SELECT p.episode_id,
           count(*) AS input_orders,
           count(d.delivered_cycle) AS delivered,
           count(*) FILTER (WHERE d.delivered_cycle IS NULL AND r.outcome IS NOT NULL) AS not_delivered,
           count(*) FILTER (WHERE d.delivered_cycle IS NULL AND r.outcome IS NULL) AS open_at_end,
           coalesce(sum(d.delivered_cycle - p.placed_cycle), 0) AS delay_sum,
           count(*) FILTER (WHERE d.delivered_cycle - p.placed_cycle = 0) AS delay_0,
           count(*) FILTER (WHERE d.delivered_cycle - p.placed_cycle = 1) AS delay_1,
           count(*) FILTER (WHERE d.delivered_cycle - p.placed_cycle = 2) AS delay_2,
           count(*) FILTER (WHERE d.delivered_cycle - p.placed_cycle >= 3) AS delay_3_plus
    FROM placed p
    LEFT JOIN delivered d ON d.episode_id = p.episode_id AND d.order_id = p.order_id
    LEFT JOIN resolved r ON r.episode_id = p.episode_id AND r.order_id = p.order_id
    GROUP BY p.episode_id
)
SELECT l.episode_id, l.ttl_min, l.ttl_max, l.orders,
       coalesce(i.input_orders, 0) AS input_orders, coalesce(i.delivered, 0) AS delivered,
       coalesce(i.not_delivered, 0) AS not_delivered, coalesce(i.open_at_end, 0) AS open_at_end,
       coalesce(i.delay_sum, 0) AS delay_sum, coalesce(i.delay_0, 0) AS delay_0, coalesce(i.delay_1, 0) AS delay_1,
       coalesce(i.delay_2, 0) AS delay_2, coalesce(i.delay_3_plus, 0) AS delay_3_plus
FROM lifetimes l LEFT JOIN inputs i ON i.episode_id = l.episode_id
ORDER BY l.episode_id;
