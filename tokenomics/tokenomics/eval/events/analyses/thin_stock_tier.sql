-- add-gate-v4 ruling 23 / task 9.5 (ported from r190_tier.py): the input (replenishment) orders placed after cycle 30
-- by the episodes in `ep`, by arm, family, regime and the buyer's tier (raw / intermediate / final, by recipe depth):
-- units ordered, unfilled, unfilled declined / displaced, units first delivered in the placement cycle / the next.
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
placed AS (SELECT o.episode_id, o.order_id, o.owner, o.quantity, o.cycle FROM order_placed o JOIN ep USING (episode_id) WHERE o.kind = 'replenishment' AND o.cycle > 30),
done AS (SELECT r.episode_id, r.order_id, max(r.completed_qty) AS delivered, max(r.cycle) AS rc FROM order_resolved r JOIN ep USING (episode_id) GROUP BY ALL),
last_fail AS (SELECT b.episode_id, b.order_id, arg_max(b.outcome || ':' || coalesce(b.reason, ''), CAST(b.cycle AS BIGINT) * 1000000000 + b.seq) AS grp
              FROM bid_outcome b JOIN ep USING (episode_id) WHERE b.outcome IN ('rejected', 'failed') GROUP BY ALL),
dl AS (SELECT d.episode_id, d.order_id, min(d.cycle) AS first_cycle FROM delivery d JOIN ep USING (episode_id) GROUP BY ALL)
SELECT e.arm, split_part(e.world, '-', 2) AS fam, split_part(e.world, '-', 4) AS regime, t.tier AS buyer, sum(p.quantity) AS placed,
       sum(p.quantity - coalesce(d.delivered, 0)) AS unfilled,
       sum(p.quantity - coalesce(d.delivered, 0)) FILTER (WHERE f.grp = 'rejected:declined') AS declined,
       sum(p.quantity - coalesce(d.delivered, 0)) FILTER (WHERE f.grp = 'rejected:displaced') AS displaced,
       sum(p.quantity) FILTER (WHERE dl.first_cycle = p.cycle) AS same_cycle, sum(p.quantity) FILTER (WHERE dl.first_cycle = p.cycle + 1) AS next_cycle
FROM placed p JOIN ep e USING (episode_id) JOIN tier t ON t.episode_id = p.episode_id AND t.producer = p.owner
LEFT JOIN done d USING (episode_id, order_id) LEFT JOIN last_fail f USING (episode_id, order_id) LEFT JOIN dl USING (episode_id, order_id)
GROUP BY ALL ORDER BY 2, 3, 4, 1
