-- add-champion-iteration-2 D2 (the director's read of EXP-0197, 91136636; EXP-0198, `eval/champion2_behind.py`): on the
-- episodes in `ep` (a temp table: episode_id, arm, world, episode_seed), what runs out first: per arm and producer, the
-- first cycle its current capacity (the sum over its capacity types, `producer_state.capacities`) is 0, the products
-- it declares and its tier (raw / intermediate / final, by recipe depth, as `thin_stock_cap.sql`), and the episode's
-- last cycle. Producers whose capacity never reaches 0 are left out; rows ordered by that first cycle.
WITH RECURSIVE sheets AS (SELECT s.* FROM world_sheets s JOIN ep USING (episode_id)),
depth(episode_id, product, d) AS (
    SELECT DISTINCT s.episode_id, s.product, 0 FROM sheets s
    WHERE NOT EXISTS (SELECT 1 FROM sheets i WHERE i.episode_id = s.episode_id AND i.product = s.product AND i.kind = 'input')
    UNION ALL
    SELECT s.episode_id, s.product, depth.d + 1 FROM sheets s JOIN depth ON s.episode_id = depth.episode_id AND s.kind = 'input' AND s.input_product = depth.product),
level AS (SELECT episode_id, product, max(d) AS lv FROM depth GROUP BY episode_id, product),
top AS (SELECT episode_id, max(lv) AS top FROM level GROUP BY episode_id),
declared AS (SELECT w.episode_id, w.producer, u.x AS product FROM world_producers w JOIN ep USING (episode_id), unnest(from_json(w.produces, '["INTEGER"]')) AS u(x)),
tier AS (SELECT d.episode_id, d.producer, CASE WHEN max(l.lv) = 0 THEN 'raw' WHEN max(l.lv) = any_value(t.top) THEN 'final' ELSE 'intermediate' END AS tier,
                string_agg(CAST(d.product AS VARCHAR), ',' ORDER BY d.product) AS produces
    FROM declared d JOIN level l USING (episode_id, product) JOIN top t USING (episode_id) GROUP BY d.episode_id, d.producer),
cap AS (SELECT p.episode_id, p.cycle, p.producer,
               coalesce(list_sum(list_transform(from_json(p.capacities, '[["VARCHAR"]]'), x -> CAST(x[2] AS BIGINT))), 0) AS cap
        FROM producer_state p JOIN ep USING (episode_id)),
first_zero AS (SELECT episode_id, producer, min(cycle) AS first_zero FROM cap WHERE cap = 0 GROUP BY ALL),
last AS (SELECT episode_id, max(cycle) AS last_cycle FROM cap GROUP BY ALL)
SELECT e.arm, f.producer, t.tier, t.produces, f.first_zero, l.last_cycle
FROM first_zero f JOIN ep e USING (episode_id) JOIN tier t USING (episode_id, producer) JOIN last l USING (episode_id)
ORDER BY e.arm, f.first_zero, f.producer
