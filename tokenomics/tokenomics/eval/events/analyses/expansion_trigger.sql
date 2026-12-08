-- What a stack's inventory expansions follow (EXP-0169's diagnosis, rebuild ruling 67's additions; DIAGNOSTICS 65).
-- Per producer-cycle: whether the producer placed an inventory expansion (`producer_command.do_inventory_expansion`,
-- the decoded toggle: off while one is running), and whether its asks were `bound` (they filled its inventory headroom
-- H = limit - held - inbound at the decision, so decode cut or exactly met them; `level_from_asks.sql`'s rule, ADR-0025).
-- Where the labeller drove a recorded round-0 decision (`label_decision`, acted_by = 'teacher'), its wanted asks before
-- decode are known: `wanted_over_headroom` = their sum - H. Needs the driver table `label_decision` attached (a dataset
-- without it: every `wanted_*` is null only if the view exists; attach `driver_tables.attach_views`).
-- One row per arm: producer-cycles, expansions, bound producer-cycles, P(expand | bound) and P(bound | expand) in the
-- same cycle, P(bound in t-3 .. t-1 | expand at t) (after a cut), P(bound in t+1 .. t+3 | expand at t) (ahead of one),
-- P(expand in t+1 .. t+3 | bound at t), and over the labeller-driven expansions the mean wanted asks over headroom and
-- the share with wanted asks above it.
WITH asks AS (
    SELECT c.episode_id, c.cycle, c.producer, sum(CAST(a[2] AS BIGINT)) AS total
    FROM producer_command c, unnest(from_json(c.replenishments, '[["BIGINT"]]')) AS t(a)
    GROUP BY ALL
),
inbound AS (
    SELECT s.episode_id, s.cycle, s.producer, sum(CAST(a[2] AS BIGINT)) AS total
    FROM producer_state s, unnest(from_json(s.outstanding_inbound, '[["BIGINT"]]')) AS t(a)
    GROUP BY ALL
),
held AS (SELECT episode_id, cycle, producer, sum(quantity) AS total FROM producer_stock GROUP BY ALL),
wanted AS (
    SELECT episode_id, cycle, agent AS producer,
           coalesce(list_sum(map_values(from_json(json_extract(driver_action, '$.asks'), '"MAP(VARCHAR, BIGINT)"'))), 0)
               AS total
    FROM label_decision WHERE role = 'producer' AND acted_by = 'teacher'
),
pc AS (
    SELECT c.episode_id, c.cycle, c.producer, c.do_inventory_expansion AS expand,
           CASE WHEN c.cycle = 1 THEN w.inventory_limit ELSE ps.inventory_limit END
             - coalesce(h.total, 0) - coalesce(ib.total, 0) AS headroom,
           coalesce(a.total, 0) AS asks_total, wd.total AS wanted_total
    FROM producer_command c
    JOIN world_producers w ON w.episode_id = c.episode_id AND w.producer = c.producer
    LEFT JOIN producer_state ps ON ps.episode_id = c.episode_id AND ps.cycle = c.cycle - 1 AND ps.producer = c.producer
    LEFT JOIN held h ON h.episode_id = c.episode_id AND h.cycle = c.cycle - 1 AND h.producer = c.producer
    LEFT JOIN inbound ib ON ib.episode_id = c.episode_id AND ib.cycle = c.cycle - 1 AND ib.producer = c.producer
    LEFT JOIN asks a ON a.episode_id = c.episode_id AND a.cycle = c.cycle AND a.producer = c.producer
    LEFT JOIN wanted wd ON wd.episode_id = c.episode_id AND wd.cycle = c.cycle AND wd.producer = c.producer
    WHERE w.inventory_limit > 0
),
flags AS (
    SELECT *, asks_total >= greatest(headroom, 0) AND asks_total > 0 AS bound,
           coalesce(max((asks_total >= greatest(headroom, 0) AND asks_total > 0)::INT) OVER (
               PARTITION BY episode_id, producer ORDER BY cycle ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING), 0) AS bound_before,
           coalesce(max((asks_total >= greatest(headroom, 0) AND asks_total > 0)::INT) OVER (
               PARTITION BY episode_id, producer ORDER BY cycle ROWS BETWEEN 1 FOLLOWING AND 3 FOLLOWING), 0) AS bound_after,
           coalesce(max(expand::INT) OVER (
               PARTITION BY episode_id, producer ORDER BY cycle ROWS BETWEEN 1 FOLLOWING AND 3 FOLLOWING), 0) AS expand_after
    FROM pc
)
SELECT e.arm, count(*) AS producer_cycles, sum(f.expand::INT) AS expansions, sum(f.bound::INT) AS bound_cycles,
       sum((f.expand AND f.bound)::INT) / nullif(sum(f.bound::INT), 0) AS p_expand_given_bound,
       sum((f.expand AND f.bound)::INT) / nullif(sum(f.expand::INT), 0) AS p_bound_given_expand,
       sum(CASE WHEN f.expand THEN f.bound_before END) / nullif(sum(f.expand::INT), 0) AS p_bound_before_given_expand,
       sum(CASE WHEN f.expand THEN f.bound_after END) / nullif(sum(f.expand::INT), 0) AS p_bound_after_given_expand,
       sum(CASE WHEN f.bound THEN f.expand_after END) / nullif(sum(f.bound::INT), 0) AS p_expand_after_given_bound,
       count(CASE WHEN f.expand AND f.wanted_total IS NOT NULL THEN 1 END) AS expansions_with_wanted,
       avg(CASE WHEN f.expand THEN f.wanted_total - f.headroom END) AS wanted_over_headroom_at_expand,
       avg(CASE WHEN f.expand AND f.wanted_total IS NOT NULL THEN (f.wanted_total > f.headroom)::INT END)
           AS share_wanted_above_headroom_at_expand,
       avg(CASE WHEN NOT f.expand THEN f.wanted_total - f.headroom END) AS wanted_over_headroom_otherwise
FROM flags f JOIN episodes e USING (episode_id)
GROUP BY e.arm
ORDER BY e.arm;
