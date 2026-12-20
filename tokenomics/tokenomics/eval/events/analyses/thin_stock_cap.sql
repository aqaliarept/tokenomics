-- add-gate-v4 ruling 23 / task 9.5 (ported from r190_cap.py): per arm, tier (by recipe depth) and cycle 30 / 65 / 99 of
-- the episodes in `ep`: mean capacity, max capacity, inventory limit, requested capacity and input stock per producer.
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
st AS (SELECT s.episode_id, s.cycle, s.producer, sum(s.quantity) AS stock FROM producer_stock s JOIN ep USING (episode_id) WHERE s.cycle IN (30, 65, 99) GROUP BY ALL)
SELECT e.arm, t.tier, p.cycle, avg(CAST(json_extract(p.capacities, '$[0][1]') AS DOUBLE)) AS cap, avg(CAST(json_extract(p.max_capacities, '$[0][1]') AS DOUBLE)) AS maxcap, avg(p.inventory_limit) AS lim, avg(p.requested_capacity) AS asked, avg(coalesce(st.stock, 0)) AS stock
FROM producer_state p JOIN ep e USING (episode_id) JOIN tier t ON t.episode_id = p.episode_id AND t.producer = p.producer
LEFT JOIN st ON st.episode_id = p.episode_id AND st.cycle = p.cycle AND st.producer = p.producer
WHERE p.cycle IN (30, 65, 99) GROUP BY ALL ORDER BY 2, 3, 1
