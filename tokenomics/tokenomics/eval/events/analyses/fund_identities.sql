-- Fund identities per episode (add-fund-rule-confirmation design.md D4.5, director's ruling 6), from the recorded
-- grants: one row per episode with its fund rule (unset = cutoff) and a count per identity; the driver
-- (train/m6_fund_confirm.py, IDENTITY_BOTH / IDENTITY_RULE) decides which counts are misses under which rule, as
-- EXP-0143 (eval/fund_rule_trace.py) counted them:
--   both rules       stage2_over_budget (a producer's stage-2 grants above its stage-1 budget), over_fund (a cycle's
--                    grants above the fund), above_target (an order granted above its target); and the record's own
--                    consistency: no_budget (a producer granted without a stage-1 budget row), split_mismatch
--                    (stage2 + extra <> granted), negative;
--   cutoff           extra_any (any extra grant);
--   cutoff_spill     extra_not_below (an extra grant to an order stage 2 left at or above its target, or untargeted).
-- Reads only episodes, fund_budget and fund_grant.
WITH ep AS (SELECT episode_id, coalesce(fund_rule, 'cutoff') AS rule FROM episodes),
gp AS (
    SELECT episode_id, cycle, producer, sum(stage2) AS stage2
    FROM fund_grant GROUP BY episode_id, cycle, producer
),
prod_miss AS (
    SELECT gp.episode_id,
           count(*) FILTER (WHERE b.budget IS NULL) AS no_budget,
           count(*) FILTER (WHERE b.budget IS NOT NULL AND gp.stage2 > b.budget) AS stage2_over_budget
    FROM gp LEFT JOIN fund_budget b
      ON b.episode_id = gp.episode_id AND b.cycle = gp.cycle AND b.producer = gp.producer
    GROUP BY gp.episode_id
),
fc AS (SELECT episode_id, cycle, max(fund) AS fund FROM fund_budget GROUP BY episode_id, cycle),
gc AS (SELECT episode_id, cycle, sum(granted) AS granted FROM fund_grant GROUP BY episode_id, cycle),
cyc_miss AS (
    SELECT gc.episode_id, count(*) AS cycles,
           count(*) FILTER (WHERE fc.fund IS NULL OR gc.granted > fc.fund) AS over_fund
    FROM gc LEFT JOIN fc ON fc.episode_id = gc.episode_id AND fc.cycle = gc.cycle
    GROUP BY gc.episode_id
),
ord_miss AS (
    SELECT episode_id, count(*) AS asks,
           count(*) FILTER (WHERE stage2 + extra <> granted) AS split_mismatch,
           count(*) FILTER (WHERE stage2 < 0 OR extra < 0 OR granted < 0) AS negative,
           count(*) FILTER (WHERE asked IS NOT NULL AND granted > asked) AS above_target,
           count(*) FILTER (WHERE extra > 0 AND (asked IS NULL OR stage2 >= asked)) AS extra_not_below,
           count(*) FILTER (WHERE extra <> 0) AS extra_any
    FROM fund_grant GROUP BY episode_id
)
SELECT ep.episode_id, ep.rule,
       coalesce(o.asks, 0) AS asks, coalesce(c.cycles, 0) AS cycles,
       coalesce(p.no_budget, 0) AS no_budget, coalesce(p.stage2_over_budget, 0) AS stage2_over_budget,
       coalesce(o.split_mismatch, 0) AS split_mismatch, coalesce(o.negative, 0) AS negative,
       coalesce(c.over_fund, 0) AS over_fund, coalesce(o.above_target, 0) AS above_target,
       coalesce(o.extra_not_below, 0) AS extra_not_below, coalesce(o.extra_any, 0) AS extra_any
FROM ep
LEFT JOIN ord_miss o ON o.episode_id = ep.episode_id
LEFT JOIN cyc_miss c ON c.episode_id = ep.episode_id
LEFT JOIN prod_miss p ON p.episode_id = ep.episode_id
ORDER BY ep.episode_id;
