-- The learned accept head's parallel stock input against the stock-net rule, by supplier tier (rebuild ruling 77, the
-- superviser's settlement of its composition question; EXP-0175): per arm, world-episode and tier, from the driver table
-- `accept_parallel` (one row per accept turn the rule played): the default-accepted composite bids, the rule's declines,
-- the parallel input's declines and the bids on which the two differ. `differ / composites` per tier is the share read
-- against the 0.05 line before round C is frozen. Needs the driver tables attached (`driver_tables.attach_views`).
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
)
SELECT e.arm, e.world, e.episode_seed AS episode, a.episode_id, t.tier,
       count(*) AS turns, sum(a.composites) AS composites, sum(a.rule) AS rule, sum(a.parallel) AS parallel,
       sum(a.differ) AS differ
FROM accept_parallel a JOIN episodes e USING (episode_id)
JOIN tier t ON t.episode_id = a.episode_id AND t.producer = a.producer
GROUP BY e.arm, e.world, e.episode_seed, a.episode_id, t.tier
ORDER BY e.world, e.episode_seed, e.arm, t.tier;
