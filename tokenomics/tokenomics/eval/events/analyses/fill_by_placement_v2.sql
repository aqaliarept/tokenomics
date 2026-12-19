-- add-gate-v4 D9 (task 6.1): consumer units by the cycle their order was placed, per episode, counting the parts of
-- orders still open at the horizon. `fill_by_placement.sql` (rebuild rulings 84 / 85; hashed whole by the frozen
-- pre-registrations of EXP-0184 and EXP-0185, whose recompute re-runs it, so it stays as it is) counts an order's units
-- at its resolution only, and was 0.17% low for s6 at 42 in EXP-0184. Here an order never resolved contributes, under
-- partial delivery (`partialDelivery` = `by_part` in the stored world, ADR-0069), the units its parts delivered by the
-- end: `completed_qty` of its last `order_state` snapshot; under all-or-nothing an open order has delivered nothing.
-- Equal, per episode, to the env's delivered units (`consumer_fulfilled_units`) and, for the orders placed after a
-- set's warm-up W, to the gate row's `aw_units` (the run checks it where events are recorded).
WITH ep AS (SELECT e.episode_id, e.job_key, e.arm, e.world, e.episode_seed,
                   coalesce(json_extract_string(w.config, '$.partialDelivery'), '') = 'by_part' AS by_part
            FROM episodes e JOIN world_config w USING (config_digest) WHERE e.arm NOT LIKE 'twin%'),
co AS (SELECT o.episode_id, o.order_id, o.cycle AS placed, o.quantity FROM order_placed o WHERE o.kind = 'consumer'),
done AS (SELECT r.episode_id, r.order_id, max(r.completed_qty) AS quantity FROM order_resolved r GROUP BY ALL),
open_ AS (SELECT s.episode_id, s.order_id, arg_max(s.completed_qty, s.cycle) AS quantity FROM order_state s
          WHERE s.kind = 'consumer' GROUP BY ALL)
SELECT ep.episode_id, ep.job_key, ep.arm, ep.world, ep.episode_seed, co.placed, sum(co.quantity) AS ordered,
       sum(coalesce(d.quantity, CASE WHEN ep.by_part THEN o.quantity END, 0)) AS units
FROM co JOIN ep USING (episode_id)
LEFT JOIN done d ON co.episode_id = d.episode_id AND co.order_id = d.order_id
LEFT JOIN open_ o ON co.episode_id = o.episode_id AND co.order_id = o.order_id
GROUP BY ALL ORDER BY ALL
