-- add-champion-iteration-2 D2 (the champion's headroom map, `eval/champion2_map.py`): the producer-cycles whose wanted
-- input asks were cut at placement. For the episodes in `ep` (a temp table: episode_id, arm, world, episode_seed), per
-- arm, the producer's tier (raw / intermediate / final, by recipe depth, as `thin_stock_cap.sql`), the window (cycles
-- 1-W / after W, W from a temp table `wcut` (w), the run's warm-up) and the cause: the producer-cycles with a wanted ask (the student's pre-decode intent,
-- `decision_intent`'s `wanted`), the units wanted, placed (`order_placed`, kind `replenishment`, owner = the producer)
-- and short (wanted - placed). The cause (D2 as settled, 2026-12-26):
-- - `limit`: the inventory limit explains the cut: a limit is set, the wanted units exceed the headroom (limit - held -
--   outstanding inbound, ADR-0025, read from the producer's end-of-cycle snapshot of the cycle before) and the placed
--   units are at most that headroom;
-- - `other`: placed under wanted for another reason;
-- - `full`: placed at least wanted;
-- - `no_state`: no snapshot of the cycle before (cycle 1).
WITH RECURSIVE sheets AS (SELECT s.* FROM world_sheets s JOIN ep USING (episode_id)),
depth(episode_id, product, d) AS (
    SELECT DISTINCT s.episode_id, s.product, 0 FROM sheets s
    WHERE NOT EXISTS (SELECT 1 FROM sheets i WHERE i.episode_id = s.episode_id AND i.product = s.product AND i.kind = 'input')
    UNION ALL
    SELECT s.episode_id, s.product, depth.d + 1 FROM sheets s JOIN depth ON s.episode_id = depth.episode_id AND s.kind = 'input' AND s.input_product = depth.product),
level AS (SELECT episode_id, product, max(d) AS lv FROM depth GROUP BY episode_id, product),
top AS (SELECT episode_id, max(lv) AS top FROM level GROUP BY episode_id),
declared AS (SELECT w.episode_id, w.producer, u.x AS product FROM world_producers w JOIN ep USING (episode_id), unnest(from_json(w.produces, '["INTEGER"]')) AS u(x)),
tier AS (SELECT d.episode_id, d.producer, CASE WHEN max(l.lv) = 0 THEN 'raw' WHEN max(l.lv) = any_value(t.top) THEN 'final' ELSE 'intermediate' END AS tier
    FROM declared d JOIN level l USING (episode_id, product) JOIN top t USING (episode_id) GROUP BY d.episode_id, d.producer),
want AS (SELECT i.episode_id, i.cycle, i.agent AS producer,
                coalesce(list_sum(map_values(json_transform(json_extract(i.intent, '$.wanted'), '"MAP(VARCHAR, BIGINT)"'))), 0) AS wanted
         FROM decision_intent i JOIN ep USING (episode_id) WHERE i.role = 'producer'),
placed AS (SELECT o.episode_id, o.cycle, o.owner AS producer, sum(o.quantity) AS placed FROM order_placed o JOIN ep USING (episode_id)
           WHERE o.kind = 'replenishment' GROUP BY ALL),
held AS (SELECT s.episode_id, s.cycle, s.producer, sum(s.quantity) AS held FROM producer_stock s JOIN ep USING (episode_id) GROUP BY ALL),
state AS (SELECT p.episode_id, p.cycle, p.producer, p.inventory_limit,
                 coalesce(list_sum(list_transform(from_json(p.outstanding_inbound, '[["BIGINT"]]'), x -> x[2])), 0) AS inbound
          FROM producer_state p JOIN ep USING (episode_id)),
pc AS (SELECT w.episode_id, w.cycle, w.producer, w.wanted, coalesce(p.placed, 0) AS placed, s.inventory_limit,
              s.inventory_limit - coalesce(h.held, 0) - s.inbound AS headroom, s.cycle IS NULL AS no_state
       FROM want w LEFT JOIN placed p USING (episode_id, cycle, producer)
       LEFT JOIN state s ON s.episode_id = w.episode_id AND s.producer = w.producer AND s.cycle = w.cycle - 1
       LEFT JOIN held h ON h.episode_id = w.episode_id AND h.producer = w.producer AND h.cycle = w.cycle - 1
       WHERE w.wanted > 0),
cls AS (SELECT *, CASE WHEN placed >= wanted THEN 'full' WHEN no_state THEN 'no_state'
                       WHEN inventory_limit > 0 AND wanted > headroom AND placed <= greatest(headroom, 0) THEN 'limit'
                       ELSE 'other' END AS cause FROM pc)
SELECT e.arm, t.tier, CASE WHEN c.cycle > (SELECT w FROM wcut) THEN 'after_w' ELSE 'warmup' END AS window, c.cause,
       count(*) AS producer_cycles, sum(c.wanted) AS wanted, sum(c.placed) AS placed,
       sum(greatest(c.wanted - c.placed, 0)) AS short
FROM cls c JOIN ep e USING (episode_id) JOIN tier t ON t.episode_id = c.episode_id AND t.producer = c.producer
GROUP BY ALL ORDER BY 1, 2, 3, 4
