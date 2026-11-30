-- Fund tables per episode and asking producer's role (add-fund-rule-confirmation design.md D6; reported, never
-- deciding): the stage-1 budget, the tokens asked (an untargeted ask asks for what it was granted), granted, of which
-- stage 2 and extra (the rule's), asked but not granted after stage 2 (unmet2) and after the rule (unmet), and the input
-- (replenishment) and investment orders asked and never funded over the episode. Role 'ALL' adds per episode the fund
-- summed over the cycles with an ask, those cycles, the cycles where stage 2 left an ask unmet (cycles_unmet2) and the
-- cycles where the rule's pool did not cover them either (cycles_pool_short). Role by recipe depth as
-- fund_accounting.sql. Reads only fund_budget, fund_grant and the world views (world_producers, world_sheets).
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
asks AS (
    SELECT g.episode_id, g.cycle, g.producer, g.order_id, g.kind, g.granted, g.stage2, g.extra,
           coalesce(g.asked, g.granted) AS want,
           CASE WHEN g.asked IS NULL THEN 0 ELSE greatest(0, g.asked - g.stage2) END AS unmet2,
           CASE WHEN g.asked IS NULL THEN 0 ELSE greatest(0, g.asked - g.granted) END AS unmet,
           coalesce(r.role, 'unknown') AS role
    FROM fund_grant g LEFT JOIN role r ON r.episode_id = g.episode_id AND r.producer = g.producer
),
orders AS (
    SELECT episode_id, role, order_id, any_value(kind) AS kind, max(granted) AS best
    FROM asks GROUP BY episode_id, role, order_id
),
ord_role AS (
    SELECT episode_id, role,
           count(*) FILTER (WHERE kind = 'replenishment') AS input_orders,
           count(*) FILTER (WHERE kind = 'replenishment' AND best = 0) AS input_never_funded,
           count(*) FILTER (WHERE kind = 'investment') AS investment_orders,
           count(*) FILTER (WHERE kind = 'investment' AND best = 0) AS investment_never_funded
    FROM orders GROUP BY episode_id, role
),
budgets AS (
    SELECT b.episode_id, coalesce(r.role, 'unknown') AS role, sum(b.budget) AS budget
    FROM fund_budget b LEFT JOIN role r ON r.episode_id = b.episode_id AND r.producer = b.producer
    GROUP BY b.episode_id, coalesce(r.role, 'unknown')
),
by_role AS (
    SELECT a.episode_id, a.role, sum(a.want) AS asked, sum(a.granted) AS granted, sum(a.stage2) AS stage2,
           sum(a.extra) AS extra, sum(a.unmet2) AS unmet2, sum(a.unmet) AS unmet
    FROM asks a GROUP BY a.episode_id, a.role
),
cyc AS (SELECT episode_id, cycle, sum(unmet2) AS unmet2, sum(unmet) AS unmet FROM asks GROUP BY episode_id, cycle),
fundc AS (SELECT episode_id, cycle, max(fund) AS fund FROM fund_budget GROUP BY episode_id, cycle),
ep AS (
    SELECT f.episode_id, sum(f.fund) AS fund, count(*) AS cycles_with_asks,
           count(*) FILTER (WHERE c.unmet2 > 0) AS cycles_unmet2,
           count(*) FILTER (WHERE c.unmet2 > 0 AND c.unmet > 0) AS cycles_pool_short
    FROM fundc f LEFT JOIN cyc c ON c.episode_id = f.episode_id AND c.cycle = f.cycle
    GROUP BY f.episode_id
),
rows_role AS (
    SELECT r.episode_id, r.role, coalesce(b.budget, 0) AS budget, r.asked, r.granted, r.stage2, r.extra, r.unmet2,
           r.unmet, coalesce(o.input_orders, 0) AS input_orders, coalesce(o.input_never_funded, 0) AS input_never_funded,
           coalesce(o.investment_orders, 0) AS investment_orders,
           coalesce(o.investment_never_funded, 0) AS investment_never_funded,
           NULL::BIGINT AS fund, NULL::BIGINT AS cycles_with_asks, NULL::BIGINT AS cycles_unmet2,
           NULL::BIGINT AS cycles_pool_short
    FROM by_role r
    LEFT JOIN budgets b ON b.episode_id = r.episode_id AND b.role = r.role
    LEFT JOIN ord_role o ON o.episode_id = r.episode_id AND o.role = r.role
),
rows_all AS (
    SELECT x.episode_id, 'ALL' AS role, sum(x.budget) AS budget, sum(x.asked) AS asked, sum(x.granted) AS granted,
           sum(x.stage2) AS stage2, sum(x.extra) AS extra, sum(x.unmet2) AS unmet2, sum(x.unmet) AS unmet,
           sum(x.input_orders) AS input_orders, sum(x.input_never_funded) AS input_never_funded,
           sum(x.investment_orders) AS investment_orders, sum(x.investment_never_funded) AS investment_never_funded,
           any_value(e.fund) AS fund, any_value(e.cycles_with_asks) AS cycles_with_asks,
           any_value(e.cycles_unmet2) AS cycles_unmet2, any_value(e.cycles_pool_short) AS cycles_pool_short
    FROM rows_role x LEFT JOIN ep e ON e.episode_id = x.episode_id
    GROUP BY x.episode_id
)
SELECT * FROM rows_role UNION ALL SELECT * FROM rows_all ORDER BY episode_id, role;
