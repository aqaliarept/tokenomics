-- Stock and consumer fill (rebuild ruling 64; the director's scratch `loop_cause_ruling64.py`): per arm and world, the
-- mean units of stock a producer holds at the end of a cycle (producer_stock summed over products, over every
-- producer-cycle of producer_state, none = 0), the mean inventory limit, the share of the producer-cycles with a
-- limit (above 0) that hold 95% of it or more, the largest limit; and the consumer orders' units ordered and delivered (order_resolved) with the fill
-- (delivered / ordered), counting consumer orders resolved within the episode only: an order still open at the
-- horizon is left out, unlike the episode's `consumer_fill_rate`. Equals a Python reading of the recorded snapshots and orders
-- (tests/test_event_replenish_by_tier.py). EXP-0164's loop, calm-020: E 17.9 units against the base stack's 46.2,
-- fill 0.46 against 0.85.
WITH stock AS (
    SELECT episode_id, cycle, producer, sum(quantity) AS st FROM producer_stock GROUP BY episode_id, cycle, producer
),
held AS (
    SELECT p.episode_id, avg(coalesce(s.st, 0)) AS mean_stock, avg(p.inventory_limit) AS mean_limit,
           avg(CASE WHEN p.inventory_limit <= 0 THEN NULL WHEN coalesce(s.st, 0) >= 0.95 * p.inventory_limit THEN 1.0
                    ELSE 0.0 END) AS at_limit_share,
           max(p.inventory_limit) AS max_limit
    FROM producer_state p
    LEFT JOIN stock s ON s.episode_id = p.episode_id AND s.cycle = p.cycle AND s.producer = p.producer
    GROUP BY p.episode_id
),
fill AS (
    SELECT episode_id, sum(quantity) AS ordered, sum(completed_qty) AS delivered
    FROM order_resolved WHERE kind = 'consumer' GROUP BY episode_id
)
SELECT e.arm, e.world, h.mean_stock, h.mean_limit, h.at_limit_share, h.max_limit, f.ordered, f.delivered,
       f.delivered / f.ordered AS fill
FROM episodes e
JOIN held h ON h.episode_id = e.episode_id
LEFT JOIN fill f ON f.episode_id = e.episode_id
ORDER BY e.world, e.arm;
