-- add-gate-v4 ruling 6 (task 3.6, eval/gate_v4_routing.py): how each arm splits orders over suppliers, per arm,
-- world-episode and order kind: routings (an order routed in a cycle), the share split over more than one supplier,
-- and the mean number of suppliers per routing.
WITH o AS (
  SELECT b.episode_id, b.order_id, b.cycle, b.order_kind, count(DISTINCT b.producer) AS n
  FROM bid_routed b GROUP BY ALL)
SELECT e.arm, e.world, e.episode_seed, o.order_kind, count(*) AS routings,
       avg(CASE WHEN o.n > 1 THEN 1 ELSE 0 END) AS split_share, avg(o.n) AS mean_suppliers
FROM o JOIN episodes e USING (episode_id) WHERE e.arm NOT LIKE 'twin%'
GROUP BY ALL ORDER BY ALL
