-- Burnt against granted (rebuild-learned-stack, enrichment (a); the events-first rule): per episode, cycle and producer,
-- the producer's fund budget (fund_budget), the tokens its asks were granted (fund_grant, every stage), and the tokens
-- its own orders burnt in the cycle (bid_outcome.tokens_burnt of the bids that cleared, joined to the order's owner
-- through order_placed). A token counts in the cycle it is burnt, whatever cycle granted it (domain/budget_used.py's
-- `burnt` accounting). Equals eval/rb_fund_signal_read.FundProbe's budget and granted and the burn of
-- domain/budget_used.burnt_by_buyer, cell by cell (tests/test_event_burnt_bids.py).
WITH budgets AS (
    SELECT episode_id, cycle, producer, budget FROM fund_budget
),
grants AS (
    SELECT episode_id, cycle, producer, sum(granted) AS granted, count(*) AS asks FROM fund_grant
    GROUP BY episode_id, cycle, producer
),
owners AS (
    SELECT DISTINCT episode_id, order_id, owner FROM order_placed
),
burns AS (
    SELECT b.episode_id, b.cycle, o.owner AS producer, sum(b.tokens_burnt) AS burnt
    FROM bid_outcome b JOIN owners o ON o.episode_id = b.episode_id AND o.order_id = b.order_id
    WHERE b.tokens_burnt > 0
    GROUP BY b.episode_id, b.cycle, o.owner
)
SELECT u.episode_id, u.cycle, u.producer, u.budget, coalesce(g.granted, 0) AS granted, coalesce(g.asks, 0) AS asks,
       coalesce(x.burnt, 0) AS burnt
FROM budgets u
LEFT JOIN grants g ON g.episode_id = u.episode_id AND g.cycle = u.cycle AND g.producer = u.producer
LEFT JOIN burns x ON x.episode_id = u.episode_id AND x.cycle = u.cycle AND x.producer = u.producer
ORDER BY u.episode_id, u.cycle, u.producer;
