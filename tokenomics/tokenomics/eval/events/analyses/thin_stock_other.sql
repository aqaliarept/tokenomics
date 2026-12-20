-- add-gate-v4 ruling 23 / task 9.5 (ported from r190_other.py): the orders placed after cycle 30 by the episodes in
-- `ep`, by arm, kind and the group of the last failing bid: orders short, unfilled units and the delivered units of the
-- short orders (only groups with unfilled units).
WITH placed AS (SELECT o.episode_id, o.order_id, o.kind, o.quantity, o.cycle FROM order_placed o JOIN ep USING (episode_id) WHERE o.cycle > 30),
done AS (SELECT r.episode_id, r.order_id, max(r.completed_qty) AS delivered FROM order_resolved r JOIN ep USING (episode_id) GROUP BY ALL),
last_fail AS (SELECT b.episode_id, b.order_id, arg_max(b.outcome || ':' || coalesce(b.reason, ''), CAST(b.cycle AS BIGINT) * 1000000000 + b.seq) AS grp
              FROM bid_outcome b JOIN ep USING (episode_id) WHERE b.outcome IN ('rejected', 'failed') GROUP BY ALL),
o AS (SELECT p.*, coalesce(d.delivered, 0) AS delivered, coalesce(f.grp, 'unrouted') AS grp FROM placed p
      LEFT JOIN done d USING (episode_id, order_id) LEFT JOIN last_fail f USING (episode_id, order_id))
SELECT e.arm, o.kind, o.grp, count(*) FILTER (WHERE o.quantity > o.delivered) AS orders_short, sum(o.quantity - o.delivered) AS unfilled,
       sum(o.delivered) FILTER (WHERE o.quantity > o.delivered) AS delivered_of_short
FROM o JOIN ep e USING (episode_id) GROUP BY ALL HAVING sum(o.quantity - o.delivered) > 0 ORDER BY 2, 1, 5 DESC
