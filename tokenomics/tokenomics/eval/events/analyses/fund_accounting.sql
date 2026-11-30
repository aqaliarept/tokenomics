-- Fund accounting from the store (add-event-store D8, prototype task 0.2): per episode and producer role, the
-- stage-1 budget, the tokens asked and granted, the asked-not-granted (unmet) and the budget left unspent, as
-- eval/fund_trace.FundObserver sums them (budget / asked / granted / unmet / unspent, global and by role).
-- Reads only fund_budget, fund_grant, world_producers and world_sheets. role 'ALL' = every producer.
--
-- Producer role = recipe depth of what it declares (chain_timing.recipe_levels): `raw` depth 0, `final` the
-- deepest depth of the world, `intermediate` in between. An unbounded target (asked NULL) asks for what it was
-- granted (FundObserver's "want = got").
WITH RECURSIVE
products AS (SELECT DISTINCT episode_id, product FROM world_sheets),
edges AS (SELECT episode_id, product, input_product AS input FROM world_sheets WHERE kind = 'input'),
leaves AS (
    SELECT p.episode_id, p.product FROM products p
    WHERE NOT EXISTS (SELECT 1 FROM edges e WHERE e.episode_id = p.episode_id AND e.product = p.product)
),
walk(episode_id, product, d) AS (
    SELECT episode_id, product, 0 FROM leaves
    UNION ALL
    SELECT e.episode_id, e.product, w.d + 1
    FROM edges e JOIN walk w ON w.episode_id = e.episode_id AND w.product = e.input
    WHERE w.d < 32
),
depth AS (SELECT episode_id, product, max(d) AS d FROM walk GROUP BY episode_id, product),
top AS (SELECT episode_id, max(d) AS top FROM depth GROUP BY episode_id),
declared AS (
    SELECT episode_id, producer, unnest(CAST(produces AS INTEGER[])) AS product FROM world_producers
),
role AS (
    SELECT dc.episode_id, dc.producer,
           CASE WHEN max(coalesce(d.d, 0)) = 0 THEN 'raw'
                WHEN max(coalesce(d.d, 0)) = any_value(t.top) THEN 'final'
                ELSE 'intermediate' END AS role
    FROM declared dc
    LEFT JOIN depth d ON d.episode_id = dc.episode_id AND d.product = dc.product
    JOIN top t ON t.episode_id = dc.episode_id
    GROUP BY dc.episode_id, dc.producer
),
grants AS (
    SELECT episode_id, cycle, producer,
           sum(coalesce(asked, granted)) AS asked, sum(granted) AS granted
    FROM fund_grant GROUP BY episode_id, cycle, producer
),
per_cycle AS (
    SELECT b.episode_id, b.cycle, b.producer, r.role, b.budget,
           g.asked, g.granted,
           greatest(0, g.asked - g.granted) AS unmet,
           greatest(0, b.budget - g.granted) AS unspent
    FROM fund_budget b
    JOIN grants g USING (episode_id, cycle, producer)
    JOIN role r ON r.episode_id = b.episode_id AND r.producer = b.producer
),
by_role AS (
    SELECT episode_id, role, sum(budget) AS budget, sum(asked) AS asked, sum(granted) AS granted,
           sum(unmet) AS unmet, sum(unspent) AS unspent
    FROM per_cycle GROUP BY episode_id, role
),
total AS (
    SELECT episode_id, 'ALL' AS role, sum(budget) AS budget, sum(asked) AS asked, sum(granted) AS granted,
           sum(unmet) AS unmet, sum(unspent) AS unspent
    FROM per_cycle GROUP BY episode_id
)
SELECT * FROM by_role UNION ALL SELECT * FROM total ORDER BY episode_id, role;
