-- Director's query for add-gate-v4 ruling 4 (EXP-0181, 42 producers, the candidate): bids at raw-tier producers by
-- order kind and outcome, per world. To be committed under eval/events/analyses/ with the diagnostic's code.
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
    FROM declared d JOIN level l USING (episode_id, product) JOIN top t USING (episode_id) GROUP BY d.episode_id, d.producer)
SELECT e.arm, e.world, t.tier, b.order_kind, b.outcome || ':' || coalesce(b.reason,'') AS result, count(*) AS bids
FROM bid_outcome b JOIN tier t ON t.episode_id=b.episode_id AND t.producer=b.producer JOIN episodes e ON e.episode_id=b.episode_id
WHERE b.outcome IN ('accepted','rejected')
GROUP BY ALL ORDER BY 1,2,3,4,5
