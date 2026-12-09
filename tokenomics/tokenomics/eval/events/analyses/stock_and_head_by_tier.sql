-- Stock held and the accept head's declines by supplier tier (rebuild ruling 78, the orderer-swap check EXP-0177):
-- per arm, world-episode and tier, the producer-cycles (`producer_state`), the mean units of stock a producer holds at
-- the end of a cycle (`producer_stock`, every product summed; a producer-cycle without a stock row holds 0), and, where
-- a student's accept head played (`accept_head`), its default-accepted composite bids and its declines. Read beside
-- each arm's units: does a gain come with lower stock, or from sending orders to whoever holds stock? Needs the driver
-- tables attached (`driver_tables.attach_views`).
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
),
pc AS (SELECT episode_id, producer, count(*) AS cycles FROM producer_state GROUP BY ALL),
held AS (SELECT episode_id, producer, sum(quantity) AS units FROM producer_stock GROUP BY ALL),
head AS (SELECT episode_id, producer, sum(composites) AS composites, sum(declined) AS declined FROM accept_head
         GROUP BY ALL)
SELECT e.arm, e.world, e.episode_seed AS episode, pc.episode_id, e.job_key, t.tier,
       sum(pc.cycles) AS producer_cycles, sum(coalesce(h.units, 0)) / sum(pc.cycles) AS stock_mean,
       sum(coalesce(a.composites, 0)) AS head_composites, sum(coalesce(a.declined, 0)) AS head_declined
FROM pc JOIN episodes e USING (episode_id)
JOIN tier t ON t.episode_id = pc.episode_id AND t.producer = pc.producer
LEFT JOIN held h ON h.episode_id = pc.episode_id AND h.producer = pc.producer
LEFT JOIN head a ON a.episode_id = pc.episode_id AND a.producer = pc.producer
GROUP BY ALL
ORDER BY e.world, e.episode_seed, e.job_key, t.tier;
