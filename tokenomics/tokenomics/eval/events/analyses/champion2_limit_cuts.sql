-- add-champion-iteration-2 D2 (the champion's headroom map, `eval/champion2_map.py`): the producer-cycles whose wanted
-- input asks were cut at placement. For the episodes in `ep` (a temp table: episode_id, arm, world, episode_seed), per
-- arm, the producer's tier (raw / intermediate / final, by recipe depth, as `thin_stock_cap.sql`) and the window
-- (cycles 1-30 / after 30): the producer-cycles with a wanted ask (the student's pre-decode intent, `decision_intent`'s
-- `wanted`: the input units it asked for before the decode's inventory-headroom fit), those where the replenishment
-- units it placed that cycle (`order_placed`, kind `replenishment`, owner = the producer) fell short of the wanted
-- units (`cut`), and the units wanted, placed and cut. A cut at placement is the inventory limit binding on the ask.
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
pc AS (SELECT w.episode_id, w.cycle, w.producer, w.wanted, coalesce(p.placed, 0) AS placed FROM want w
       LEFT JOIN placed p USING (episode_id, cycle, producer) WHERE w.wanted > 0)
SELECT e.arm, t.tier, CASE WHEN pc.cycle > 30 THEN 'after_w' ELSE 'warmup' END AS window,
       count(*) AS asking, count(*) FILTER (WHERE pc.placed < pc.wanted) AS cut,
       sum(pc.wanted) AS wanted, sum(pc.placed) AS placed, sum(greatest(pc.wanted - pc.placed, 0)) AS units_cut
FROM pc JOIN ep e USING (episode_id) JOIN tier t ON t.episode_id = pc.episode_id AND t.producer = pc.producer
GROUP BY ALL ORDER BY 1, 2, 3
