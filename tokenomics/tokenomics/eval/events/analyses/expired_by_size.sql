-- Consumer bid units accepted and expired by bid size, per episode (add-partial-delivery D5, reported; DIAGNOSTICS 45):
-- the size of a bid is its routed quantity; a bid expired when it failed with reason `ttl` after acceptance. One row per
-- (episode_id, size_bin) with accepted_units and expired_units. Reads bid_routed and bid_outcome.
WITH b AS (
    SELECT episode_id, bid_key, quantity,
           CASE WHEN quantity <= 2 THEN '01-02' WHEN quantity <= 5 THEN '03-05' WHEN quantity <= 11 THEN '06-11'
                ELSE '12+' END AS size_bin
    FROM bid_routed WHERE order_kind = 'consumer'
)
SELECT b.episode_id, b.size_bin,
       sum(CASE WHEN o.outcome = 'accepted' THEN b.quantity ELSE 0 END) AS accepted_units,
       sum(CASE WHEN o.outcome = 'failed' AND o.reason = 'ttl' THEN b.quantity ELSE 0 END) AS expired_units
FROM b JOIN bid_outcome o USING (episode_id, bid_key)
GROUP BY ALL ORDER BY b.episode_id, b.size_bin
