-- How much of the routed quantity is an order routed again (rebuild ruling 79's read, a caveat on its measure 1): a
-- declined sub-order's quantity stays unresolved and is routed again the next cycle while its order lives, so the input
-- need routed to a tier over a window counts such an order once per cycle it is routed. Per arm, job key and order kind
-- (composite bids only: those with inputs): the routed quantity and the part routed in a later cycle than the order's
-- first routing.
WITH b AS (
    SELECT r.episode_id, r.order_id, r.cycle, r.quantity, r.order_kind FROM bid_routed r WHERE r.inputs <> '[]'
),
first AS (SELECT episode_id, order_id, min(cycle) AS c0 FROM b GROUP BY ALL)
SELECT e.arm, e.job_key, b.order_kind, sum(b.quantity) AS routed_qty,
       sum(b.quantity) FILTER (WHERE b.cycle > f.c0) AS rerouted_qty
FROM b JOIN first f USING (episode_id, order_id) JOIN episodes e USING (episode_id)
GROUP BY ALL
ORDER BY e.job_key, b.order_kind;
