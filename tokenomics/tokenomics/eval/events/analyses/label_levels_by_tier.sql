-- The labeller's level labels by driver and tier (rebuild ruling 74's question on EXP-0172's round A): did the states a
-- driver reached teach the low level? Per arm (the rollout's driver), world family (`ws_loaded` / `ws_wide`, from the
-- world's name) and labelled producer's tier, over the labelled producer decisions (`label_decision`, role
-- `producer`; its `label_action.level` = the integer level the labeller asked each input up to, ceil'd L): `labels`
-- the (decision, input) labels, `level_mean` their mean, `positive_share` the share above zero and `positive_mean`
-- the mean of those (comparable with `level_cut_by_tier.sql`'s `level_mean`, the mean ask + position on unbound
-- positive asks of a stack's own plays). Needs the driver table `label_decision` attached
-- (`driver_tables.attach_views`).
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
labels AS (
    SELECT ld.episode_id, ld.agent AS producer, CAST(je.value AS DOUBLE) AS lv
    FROM label_decision ld, json_each(json_extract(ld.label_action, '$.level')) AS je
    WHERE ld.role = 'producer'
)
SELECT e.arm, CASE WHEN e.world LIKE '%ws_wide%' THEN 'ws_wide' ELSE 'ws_loaded' END AS family, t.tier,
       count(DISTINCT l.episode_id) AS episodes, count(*) AS labels, avg(l.lv) AS level_mean,
       avg(CASE WHEN l.lv > 0 THEN 1.0 ELSE 0.0 END) AS positive_share, avg(l.lv) FILTER (WHERE l.lv > 0) AS positive_mean
FROM labels l JOIN episodes e USING (episode_id)
JOIN tier t ON t.episode_id = l.episode_id AND t.producer = l.producer
GROUP BY e.arm, family, t.tier
ORDER BY family, t.tier, e.arm;
