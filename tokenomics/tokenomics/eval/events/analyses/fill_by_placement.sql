-- rebuild-learned-stack ruling 84 (add-gate-v4 ruling 8; eval/rb_start_check.py): consumer units by the cycle their
-- order was placed, per episode. Ported from the director's scratch /srv/research/scratch/pv183/percycle.py (and
-- v_blocks.py, which reads its blocks: placed in 1 to 5, 6 to 15, 16 to 30, 31 on). An order's units are its
-- completed quantity at its last resolution (partly delivered orders count their delivered share). `job_key` tells
-- the arms of one dataset apart (the amendment's play path writes the same `arm` for every arm).
WITH ep AS (SELECT episode_id, job_key, arm, world, episode_seed FROM episodes WHERE arm NOT LIKE 'twin%'),
co AS (SELECT o.episode_id, o.order_id, o.cycle AS placed, o.quantity FROM order_placed o WHERE o.kind = 'consumer'),
done AS (SELECT r.episode_id, r.order_id, max(r.completed_qty) AS quantity FROM order_resolved r GROUP BY ALL)
SELECT ep.episode_id, ep.job_key, ep.arm, ep.world, ep.episode_seed, co.placed, sum(co.quantity) AS ordered,
       sum(coalesce(d.quantity, 0)) AS units
FROM co JOIN ep USING (episode_id) LEFT JOIN done d ON co.episode_id = d.episode_id AND co.order_id = d.order_id
GROUP BY ALL ORDER BY ALL
