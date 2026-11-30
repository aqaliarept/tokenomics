-- The budget-first read's reported tables per episode (add-budget-first-fund-diagnostic design.md D6; never deciding),
-- in long form: one row per (episode_id, metric, role, part) with a value; the driver sums them over a cell's episodes.
-- Role = the producer's chain level by recipe depth, as fund_tables.sql: raw / intermediate / final.
--   budget            sum of budgets; part = 'b<k>' the block of cycles 10k+1 .. 10k+10 (shares by level over time)
--   budget_unspent    budgets of producers without an ask that cycle (unspent for want of orders)
--   asked / granted   tokens asked (an untargeted ask asks what it was granted) and granted; part = order kind
--   received          tokens received for accepted bids (producer_state.funds, summed over cycles)
--   accepted_bids     accepted bids at a supplier of that role; part = the order kind
--   accepted_price    summed price of those bids (mean = accepted_price / accepted_bids)
--   displaced_bids    bids displaced at a supplier of that role (fit the auction-start budget, not what higher bids
--                     left); part = '<order kind>:<buyer role>' (consumer orders: buyer 'consumer')
--   restoration_displaced  restoration bids displaced by a dearer bid; part = the supplier role
--   producer_cycles   budget rows (one per producer and fund cycle)
--   over_budget_cycles producer-cycles whose asks at cost (the funding targets; an untargeted ask at its grant) exceed
--                     the budget; over_budget_excess their summed excess (ruling 6: expected 0 for the bar)
--   untargeted_asks   asks without a funding target, and every ask of a producer-cycle whose targets are all 0
--                     (rulings 3 / review 5: they share the budget equally; expected 0)
--   all_priced_at_zero  role 'ALL': fund cycles where producers had a price history and every price was 0 (ruling 4:
--                     expected 0; spend_cutoff then splits 1 / N)
--   floor_cycles      producer-cycles at the floor: the receipts part of the share (0.90 r / sum r) below the floor
--                     part (0.10 / N); producer_cycles gives the share; floor_longest: the longest such run of one
--                     producer (cycles), floor_producers: producers ever at it
-- Reads world_sheets / world_producers, fund_budget, fund_grant, producer_state, bid_routed, bid_outcome, order_placed.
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
budget AS (
    SELECT b.episode_id, 'budget' AS metric, coalesce(r.role, 'unknown') AS role,
           'b' || CAST((b.cycle - 1) // 10 AS VARCHAR) AS part, CAST(sum(b.budget) AS DOUBLE) AS value
    FROM fund_budget b LEFT JOIN role r ON r.episode_id = b.episode_id AND r.producer = b.producer
    GROUP BY 1, 3, 4
),
unspent AS (
    SELECT b.episode_id, 'budget_unspent' AS metric, coalesce(r.role, 'unknown') AS role, '' AS part,
           CAST(sum(b.budget) AS DOUBLE) AS value
    FROM fund_budget b LEFT JOIN role r ON r.episode_id = b.episode_id AND r.producer = b.producer
    WHERE b.n_asks = 0 GROUP BY 1, 3
),
asks AS (
    SELECT g.episode_id, m.metric, coalesce(r.role, 'unknown') AS role, g.kind AS part,
           CAST(sum(CASE WHEN m.metric = 'asked' THEN coalesce(g.asked, g.granted) ELSE g.granted END) AS DOUBLE)
               AS value
    FROM fund_grant g LEFT JOIN role r ON r.episode_id = g.episode_id AND r.producer = g.producer
    CROSS JOIN (VALUES ('asked'), ('granted')) AS m(metric)
    GROUP BY 1, 2, 3, 4
),
received AS (
    SELECT s.episode_id, 'received' AS metric, coalesce(r.role, 'unknown') AS role, '' AS part,
           CAST(sum(s.funds) AS DOUBLE) AS value
    FROM producer_state s LEFT JOIN role r ON r.episode_id = s.episode_id AND r.producer = s.producer
    GROUP BY 1, 3
),
acc AS (
    SELECT o.episode_id, coalesce(r.role, 'unknown') AS role, o.order_kind, rt.price
    FROM bid_outcome o
    JOIN bid_routed rt ON rt.episode_id = o.episode_id AND rt.bid_key = o.bid_key
    LEFT JOIN role r ON r.episode_id = o.episode_id AND r.producer = o.producer
    WHERE o.outcome = 'accepted'
),
accepted AS (
    SELECT episode_id, 'accepted_bids' AS metric, role, order_kind AS part, CAST(count(*) AS DOUBLE) AS value
    FROM acc GROUP BY 1, 3, 4
    UNION ALL
    SELECT episode_id, 'accepted_price', role, order_kind, sum(CAST(price AS DOUBLE)) FROM acc GROUP BY 1, 3, 4
),
disp AS (
    SELECT o.episode_id, coalesce(rs.role, 'unknown') AS supplier, o.order_kind,
           CASE WHEN o.order_kind = 'consumer' THEN 'consumer' ELSE coalesce(rb.role, 'unknown') END AS buyer,
           p.detail
    FROM bid_outcome o
    LEFT JOIN order_placed p ON p.episode_id = o.episode_id AND p.order_id = o.order_id
    LEFT JOIN role rs ON rs.episode_id = o.episode_id AND rs.producer = o.producer
    LEFT JOIN role rb ON rb.episode_id = o.episode_id AND rb.producer = p.owner
    WHERE o.outcome = 'rejected' AND o.reason = 'displaced'
),
displaced AS (
    SELECT episode_id, 'displaced_bids' AS metric, supplier AS role, order_kind || ':' || buyer AS part,
           CAST(count(*) AS DOUBLE) AS value
    FROM disp GROUP BY 1, 3, 4
    UNION ALL
    SELECT episode_id, 'restoration_displaced', supplier, '', CAST(count(*) AS DOUBLE)
    FROM disp WHERE detail = 'restoration' GROUP BY 1, 3
),
-- receipts at each budget's start (the average of the previous played cycles' funds, as the identities query); a
-- producer-cycle is at the floor when its receipts part of the share, 0.90 r / sum r, is below the floor part 0.10 / N
-- (its budget is within twice the floor); none while sum r = 0 (the equal split)
nprod AS (SELECT episode_id, count(*) AS n FROM world_producers GROUP BY episode_id),
prev AS (
    SELECT episode_id, CAST(cycle AS INTEGER) + 1 AS cycle, producer,
           sum(CAST(funds AS DOUBLE) * pow(2.0, CAST(cycle AS DOUBLE)))
               OVER (PARTITION BY episode_id, producer ORDER BY cycle ROWS UNBOUNDED PRECEDING)
               * pow(2.0, -(CAST(cycle AS DOUBLE) + 1.0)) AS r
    FROM producer_state
),
rin AS (
    SELECT b.episode_id, b.producer, b.cycle, coalesce(r.role, 'unknown') AS role, coalesce(p.r, 0.0) AS r, n.n
    FROM fund_budget b JOIN nprod n USING (episode_id)
    LEFT JOIN prev p ON p.episode_id = b.episode_id AND p.cycle = b.cycle AND p.producer = b.producer
    LEFT JOIN role r ON r.episode_id = b.episode_id AND r.producer = b.producer
),
fl AS (
    SELECT i.episode_id, i.producer, i.cycle, i.role,
           (t.total > 0 AND 0.90 * i.r / t.total < 0.10 / i.n) AS at_floor
    FROM rin i JOIN (SELECT episode_id, cycle, sum(r) AS total FROM rin GROUP BY 1, 2) t USING (episode_id, cycle)
),
runs AS (
    SELECT episode_id, producer, role, cycle - row_number() OVER (PARTITION BY episode_id, producer ORDER BY cycle) AS grp
    FROM fl WHERE at_floor
),
floor_ AS (
    SELECT episode_id, 'floor_cycles' AS metric, role, '' AS part, CAST(count(*) AS DOUBLE) AS value
    FROM fl WHERE at_floor GROUP BY 1, 3
    UNION ALL
    SELECT episode_id, 'floor_producers', role, '', CAST(count(DISTINCT producer) AS DOUBLE)
    FROM fl WHERE at_floor GROUP BY 1, 3
    UNION ALL
    SELECT episode_id, 'floor_longest', role, '', CAST(max(n) AS DOUBLE)
    FROM (SELECT episode_id, producer, role, grp, count(*) AS n FROM runs GROUP BY 1, 2, 3, 4) GROUP BY 1, 3
),
pcy AS (
    SELECT b.episode_id, coalesce(r.role, 'unknown') AS role, b.budget,
           coalesce(a.want, 0) AS want, coalesce(a.untargeted, 0) AS untargeted
    FROM fund_budget b
    LEFT JOIN (SELECT episode_id, cycle, producer, sum(coalesce(asked, granted)) AS want,
                      count(*) FILTER (WHERE asked IS NULL)
                      + CASE WHEN count(*) FILTER (WHERE asked > 0) = 0 THEN count(*) FILTER (WHERE asked IS NOT NULL)
                             ELSE 0 END AS untargeted
               FROM fund_grant GROUP BY 1, 2, 3) a
      ON a.episode_id = b.episode_id AND a.cycle = b.cycle AND a.producer = b.producer
    LEFT JOIN role r ON r.episode_id = b.episode_id AND r.producer = b.producer
),
over_ AS (
    SELECT episode_id, 'producer_cycles' AS metric, role, '' AS part, CAST(count(*) AS DOUBLE) AS value
    FROM pcy GROUP BY 1, 3
    UNION ALL
    SELECT episode_id, 'over_budget_cycles', role, '', CAST(count(*) FILTER (WHERE want > budget) AS DOUBLE)
    FROM pcy GROUP BY 1, 3
    UNION ALL
    SELECT episode_id, 'over_budget_excess', role, '', CAST(sum(greatest(0, want - budget)) AS DOUBLE)
    FROM pcy GROUP BY 1, 3
    UNION ALL
    SELECT episode_id, 'untargeted_asks', role, '', CAST(sum(untargeted) AS DOUBLE) FROM pcy GROUP BY 1, 3
),
zprice AS (
    SELECT b.episode_id, b.cycle,
           count(s.cut_off_price) FILTER (WHERE NOT isnan(s.cut_off_price)) AS h,
           coalesce(sum(s.cut_off_price) FILTER (WHERE NOT isnan(s.cut_off_price)), 0) AS total
    FROM fund_budget b
    LEFT JOIN producer_state s
      ON s.episode_id = b.episode_id AND CAST(s.cycle AS INTEGER) + 1 = b.cycle AND s.producer = b.producer
    GROUP BY 1, 2
),
zero_ AS (
    SELECT episode_id, 'all_priced_at_zero' AS metric, 'ALL' AS role, '' AS part,
           CAST(count(*) FILTER (WHERE h > 0 AND total <= 0) AS DOUBLE) AS value
    FROM zprice GROUP BY 1
)
SELECT * FROM budget
UNION ALL SELECT * FROM unspent
UNION ALL SELECT * FROM asks
UNION ALL SELECT * FROM received
UNION ALL SELECT * FROM accepted
UNION ALL SELECT * FROM displaced
UNION ALL SELECT * FROM floor_
UNION ALL SELECT * FROM over_
UNION ALL SELECT * FROM zero_
ORDER BY episode_id, metric, role, part;
