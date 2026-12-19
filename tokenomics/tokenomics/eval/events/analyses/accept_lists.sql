-- add-gate-v4 D11 (the corner read): the longest lists any producer held at its accept turn, per recorded episode
-- (bids, carried reservations, pending claims; `turn_decision` holds the whole list the domain offered, past the
-- slots included). Episodes played without producer turns have no rows here.
SELECT episode_id,
       max(len(bid_keys)) AS bids,
       max(len(reservation_keys)) AS reservations,
       max(len(pending_keys)) AS pending
FROM turn_decision
GROUP BY episode_id
ORDER BY episode_id
