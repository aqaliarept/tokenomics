-- add-gate-v4 ruling 5 (task 3.6, eval/gate_v4_routing.py): how the routed load is spread over supplier-cycles, per
-- arm, world-episode and tier (raw / intermediate / final by the recipe depth of the products a producer declares).
-- Ported from the director's scratch overload.py (EXP-0181 / EXP-0182 reading). Load = capacity units of every bid
-- decided at the producer in the cycle (accepted or rejected) over its working capacity; cycles from 10 on.
WITH RECURSIVE depth(episode_id, product, d) AS (
    SELECT DISTINCT s.episode_id, s.product, 0 FROM world_sheets s
    WHERE NOT EXISTS (SELECT 1 FROM world_sheets i WHERE i.episode_id = s.episode_id AND i.product = s.product AND i.kind = 'input')
    UNION ALL
    SELECT s.episode_id, s.product, depth.d + 1 FROM world_sheets s
    JOIN depth ON s.episode_id = depth.episode_id AND s.kind = 'input' AND s.input_product = depth.product
),
level AS (SELECT episode_id, product, max(d) AS lv FROM depth GROUP BY episode_id, product),
top AS (SELECT episode_id, max(lv) AS top FROM level GROUP BY episode_id),
declared AS (SELECT w.episode_id, w.producer, u.x AS product FROM world_producers w, unnest(from_json(w.produces, '["INTEGER"]')) AS u(x)),
tier AS (SELECT d.episode_id, d.producer, CASE WHEN max(l.lv) = 0 THEN 'raw' WHEN max(l.lv) = any_value(t.top) THEN 'final' ELSE 'intermediate' END AS tier
    FROM declared d JOIN level l USING (episode_id, product) JOIN top t USING (episode_id) GROUP BY d.episode_id, d.producer),
ep AS (SELECT episode_id, arm, world, episode_seed FROM episodes WHERE arm NOT LIKE 'twin%')
, asked AS (
  SELECT b.episode_id, b.producer, b.cycle,
         sum(CASE WHEN b.outcome IN ('accepted','rejected') THEN list_sum(list_transform(from_json(b.capacities, '["JSON"]'), x -> CAST(json_extract(x, '$[1]') AS BIGINT))) ELSE 0 END) AS asked,
         sum(CASE WHEN b.outcome = 'rejected' AND b.reason = 'displaced' THEN list_sum(list_transform(from_json(b.capacities, '["JSON"]'), x -> CAST(json_extract(x, '$[1]') AS BIGINT))) ELSE 0 END) AS displaced
  FROM bid_outcome b GROUP BY ALL),
cap AS (SELECT p.episode_id, p.producer, p.cycle, list_sum(list_transform(from_json(p.capacities, '["JSON"]'), x -> CAST(json_extract(x, '$[1]') AS BIGINT))) AS cap FROM producer_state p),
pc AS (
  SELECT ep.arm, ep.world, ep.episode_seed, t.tier, c.cycle, c.producer, c.cap, coalesce(a.asked, 0) AS asked,
         coalesce(a.displaced, 0) AS displaced
  FROM cap c JOIN ep USING (episode_id) JOIN tier t ON t.episode_id = c.episode_id AND t.producer = c.producer
  LEFT JOIN asked a ON a.episode_id = c.episode_id AND a.producer = c.producer AND a.cycle = c.cycle WHERE c.cycle >= 10)
SELECT arm, world, episode_seed, tier, count(*) AS pcs,
       avg(CASE WHEN asked = 0 THEN 1 ELSE 0 END) AS idle_share,
       avg(CASE WHEN asked > cap THEN 1 ELSE 0 END) AS over_share,
       sum(asked) AS asked, sum(cap) AS cap, sum(displaced) AS displaced,
       sum(CASE WHEN asked > cap THEN asked ELSE 0 END) AS asked_on_over
FROM pc GROUP BY ALL ORDER BY ALL
