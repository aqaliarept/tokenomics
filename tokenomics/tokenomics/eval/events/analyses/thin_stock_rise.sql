-- add-gate-v4 ruling 23 / task 9.5 (ported from r190_rise.py): consumer orders placed after cycle 30 by the episodes
-- in `ep`, by arm, family, regime and how the product's demand of the cycle stands against its mean over the five
-- cycles before (new / more than 2x / 1.25-2x / level or falling): units placed and lost.
WITH placed AS (SELECT o.episode_id, o.order_id, o.product, o.quantity, o.cycle FROM order_placed o JOIN ep USING (episode_id) WHERE o.kind = 'consumer'),
done AS (SELECT r.episode_id, r.order_id, max(r.completed_qty) AS delivered FROM order_resolved r JOIN ep USING (episode_id) GROUP BY ALL),
dem AS (SELECT episode_id, product, cycle, sum(quantity) AS q FROM placed GROUP BY ALL),
prev AS (SELECT a.episode_id, a.product, a.cycle, a.q, coalesce(sum(b.q), 0) / 5.0 AS prev_mean
         FROM dem a LEFT JOIN dem b ON b.episode_id = a.episode_id AND b.product = a.product AND b.cycle BETWEEN a.cycle - 5 AND a.cycle - 1 GROUP BY ALL),
o AS (SELECT p.episode_id, p.cycle, p.quantity, coalesce(d.delivered, 0) AS delivered,
             CASE WHEN v.prev_mean = 0 THEN 'a:new (none in 5 cycles)' WHEN v.q > 2 * v.prev_mean THEN 'b:rise > 2x' WHEN v.q > 1.25 * v.prev_mean THEN 'c:rise 1.25-2x' ELSE 'd:level or falling' END AS bucket
      FROM placed p LEFT JOIN done d USING (episode_id, order_id) JOIN prev v ON v.episode_id = p.episode_id AND v.product = p.product AND v.cycle = p.cycle WHERE p.cycle > 30)
SELECT e.arm, split_part(e.world, '-', 2) AS fam, split_part(e.world, '-', 4) AS regime, o.bucket, sum(o.quantity) AS placed, sum(o.quantity - o.delivered) AS lost
FROM o JOIN ep e USING (episode_id) GROUP BY ALL ORDER BY 2, 3, 1, 4
