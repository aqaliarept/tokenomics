-- add-gate-v4 ruling 23 / task 9.5 (ported from the director's scratch r190_lost.py, unchanged in substance): every
-- order placed by the episodes in `ep` (a temp table: episode_id, arm, world, episode_seed), by arm, order kind and
-- placement block (1-30 / 31-65 / 66-100): units placed, unfilled, and the unfilled units by the group of the order's
-- last failing bid (failed:ttl, rejected:displaced, rejected:no_fit, rejected:outage, unrouted, other).
WITH placed AS (SELECT o.episode_id, o.order_id, o.kind, o.quantity, o.cycle FROM order_placed o JOIN ep USING (episode_id)),
done AS (SELECT r.episode_id, r.order_id, max(r.completed_qty) AS delivered FROM order_resolved r JOIN ep USING (episode_id) GROUP BY ALL),
last_fail AS (SELECT b.episode_id, b.order_id, arg_max(b.outcome || ':' || coalesce(b.reason, ''), CAST(b.cycle AS BIGINT) * 1000000000 + b.seq) AS grp
              FROM bid_outcome b JOIN ep USING (episode_id) WHERE b.outcome IN ('rejected', 'failed') GROUP BY ALL),
o AS (SELECT p.*, coalesce(d.delivered, 0) AS delivered, coalesce(f.grp, 'unrouted') AS grp FROM placed p
      LEFT JOIN done d USING (episode_id, order_id) LEFT JOIN last_fail f USING (episode_id, order_id))
SELECT e.arm, o.kind, CASE WHEN o.cycle <= 30 THEN 'a:1-30' WHEN o.cycle <= 65 THEN 'b:31-65' ELSE 'c:66-100' END AS blk,
       count(*) AS orders, sum(o.quantity) AS placed, sum(o.quantity - o.delivered) AS unfilled,
       sum(o.quantity - o.delivered) FILTER (WHERE grp = 'failed:ttl') AS ttl,
       sum(o.quantity - o.delivered) FILTER (WHERE grp = 'rejected:displaced') AS displaced,
       sum(o.quantity - o.delivered) FILTER (WHERE grp = 'rejected:no_fit') AS no_fit,
       sum(o.quantity - o.delivered) FILTER (WHERE grp = 'rejected:outage') AS outage,
       sum(o.quantity - o.delivered) FILTER (WHERE grp = 'unrouted') AS unrouted,
       sum(o.quantity - o.delivered) FILTER (WHERE grp NOT IN ('failed:ttl','rejected:displaced','rejected:no_fit','rejected:outage','unrouted')) AS other
FROM o JOIN ep e USING (episode_id) GROUP BY ALL ORDER BY 2, 1, 3
