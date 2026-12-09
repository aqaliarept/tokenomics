-- Where the unfilled part of orders is lost (rebuild ruling 74, EXP-0172's read at 42). Per arm, world-episode and
-- order kind (`consumer`, `replenishment` = input orders, `investment`): units placed, delivered (`order_resolved`'s
-- completed quantity, partial delivery included) and unfilled, the unfilled units given to the group of the order's
-- **last failing sub-order** (the latest non-completed bid by cycle and sequence; the market view's rule, ADR-0067):
-- `failed:ttl` (accepted, not made before the order's lifetime ran out), `rejected:displaced` (outbid at the supplier's
-- auction), `rejected:no_fit` (the bundle did not fit the supplier's capacity), `rejected:outage`, `failed:dropped`,
-- and `unrouted` (no failing bid: never routed, or still open at the episode's end). For input orders the buyer's tier
-- is named (`replenish_by_tier.sql`'s rule); consumer orders are bought from the final tier. Unfilled units sum over
-- the groups to placed - delivered.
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
placed AS (
    SELECT episode_id, order_id, kind, owner, quantity FROM order_placed
),
done AS (
    SELECT episode_id, order_id, max(completed_qty) AS delivered FROM order_resolved GROUP BY ALL
),
last_fail AS (
    SELECT episode_id, order_id, arg_max(outcome || ':' || coalesce(reason, ''), CAST(cycle AS BIGINT) * 1000000000 + seq) AS grp
    FROM bid_outcome WHERE outcome IN ('rejected', 'failed') GROUP BY ALL
),
orders AS (
    SELECT p.episode_id, p.kind, CASE WHEN p.kind = 'consumer' THEN 'final' ELSE coalesce(t.tier, 'unknown') END AS buyer_tier,
           p.quantity, coalesce(d.delivered, 0) AS delivered, coalesce(f.grp, 'unrouted') AS grp
    FROM placed p
    LEFT JOIN done d ON d.episode_id = p.episode_id AND d.order_id = p.order_id
    LEFT JOIN last_fail f ON f.episode_id = p.episode_id AND f.order_id = p.order_id
    LEFT JOIN tier t ON t.episode_id = p.episode_id AND t.producer = p.owner
)
SELECT e.arm, e.world, e.episode_seed AS episode, o.episode_id, o.kind, o.buyer_tier,
       count(*) AS orders, sum(o.quantity) AS placed, sum(o.delivered) AS delivered,
       sum(o.quantity - o.delivered) AS unfilled,
       sum(o.quantity - o.delivered) FILTER (WHERE o.grp = 'failed:ttl') AS failed_ttl,
       sum(o.quantity - o.delivered) FILTER (WHERE o.grp = 'rejected:displaced') AS rejected_displaced,
       sum(o.quantity - o.delivered) FILTER (WHERE o.grp = 'rejected:no_fit') AS rejected_no_fit,
       sum(o.quantity - o.delivered) FILTER (WHERE o.grp = 'rejected:outage') AS rejected_outage,
       sum(o.quantity - o.delivered) FILTER (WHERE o.grp = 'failed:dropped') AS failed_dropped,
       sum(o.quantity - o.delivered) FILTER (WHERE o.grp = 'unrouted') AS unrouted,
       sum(o.quantity - o.delivered) FILTER (WHERE o.grp NOT IN ('failed:ttl', 'rejected:displaced', 'rejected:no_fit',
                                                                 'rejected:outage', 'failed:dropped', 'unrouted')) AS other
FROM orders o JOIN episodes e USING (episode_id)
GROUP BY e.arm, e.world, e.episode_seed, o.episode_id, o.kind, o.buyer_tier
ORDER BY e.world, e.episode_seed, e.arm, o.kind, o.buyer_tier;
