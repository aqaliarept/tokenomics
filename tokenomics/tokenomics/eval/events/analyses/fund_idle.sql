-- The idle fund (rebuild ruling 63; ADR-0076's "share of the fund never spent"): per arm, the share of the producers'
-- fund budgets granted to no ask, 1 - sum(granted) / sum(budget) over every recorded episode, cycle and producer
-- (fund_budget; fund_grant summed per producer-cycle over every stage). Under a budget-first mechanism a positive budget
-- is spread whole over the producer's asks, so the idle part is the budget of producer-cycles without an ask. Equals the
-- same sums over `burnt_vs_granted.sql`'s rows (tests/test_event_burnt_bids.py). EXP-0166 at 12 producers (V calm and the
-- shocked panel): the stage-B teacher 4.8%, the present teacher 10.1%, R's members 6.4 to 8.5%.
WITH grants AS (
    SELECT episode_id, cycle, producer, sum(granted) AS granted FROM fund_grant
    GROUP BY episode_id, cycle, producer
)
SELECT e.arm, count(DISTINCT b.episode_id) AS episodes, sum(b.budget) AS budget,
       sum(coalesce(g.granted, 0)) AS granted,
       1 - sum(coalesce(g.granted, 0)) / sum(b.budget) AS idle_share
FROM fund_budget b
JOIN episodes e ON e.episode_id = b.episode_id
LEFT JOIN grants g ON g.episode_id = b.episode_id AND g.cycle = b.cycle AND g.producer = b.producer
GROUP BY e.arm
ORDER BY e.arm;
