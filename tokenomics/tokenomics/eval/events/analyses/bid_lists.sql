-- Bid lists against the accept slots (rebuild-learned-stack, enrichment (c); the events-first rule): per episode, the
-- largest bid list a producer held when its production started (the cycle's routed bids, bid_routed), the bids past
-- the accept turn's bid slots, and the carried reservations and pending claims past theirs (the previous cycle's
-- reservation_state; the plain auction and producer turns alike), summed over producer-cycles. The slots are the world's `acceptSlots` (ADR-0075), else 64 / 48 / 48.
-- Equals eval/rb_teacher_read.Probe's max_bid_list / bids_past_slots / claims_past_slots per episode
-- (tests/test_event_burnt_bids.py).
WITH slots AS (
    SELECT e.episode_id,
           coalesce(CAST(json_extract(w.config, '$.acceptSlots[0]') AS INTEGER), 64) AS k_bid,
           coalesce(CAST(json_extract(w.config, '$.acceptSlots[1]') AS INTEGER), 48) AS k_res,
           coalesce(CAST(json_extract(w.config, '$.acceptSlots[2]') AS INTEGER), 48) AS k_pend
    FROM episodes e JOIN world_config w ON w.config_digest = e.config_digest
),
lists AS (
    SELECT episode_id, cycle, producer, count(*) AS n FROM bid_routed GROUP BY episode_id, cycle, producer
),
held AS (  -- the claims a producer carries into cycle c's production = its end-of-cycle c - 1 snapshot (both paths)
    SELECT r.episode_id, r.cycle + 1 AS cycle, r.producer,
           sum(CASE WHEN r.kind = 'reserved' THEN 1 ELSE 0 END) AS n_res,
           sum(CASE WHEN r.kind = 'pending' THEN 1 ELSE 0 END) AS n_pend
    FROM reservation_state r JOIN episodes e ON e.episode_id = r.episode_id
    WHERE r.cycle < e.cycles
    GROUP BY r.episode_id, r.cycle, r.producer
),
claims AS (
    SELECT h.episode_id, sum(greatest(0, h.n_res - s.k_res) + greatest(0, h.n_pend - s.k_pend)) AS past
    FROM held h JOIN slots s ON s.episode_id = h.episode_id
    GROUP BY h.episode_id
)
SELECT s.episode_id, coalesce(max(l.n), 0) AS max_bid_list,
       coalesce(sum(greatest(0, l.n - s.k_bid)), 0) AS bids_past_slots,
       coalesce(any_value(c.past), 0) AS claims_past_slots
FROM slots s
LEFT JOIN lists l ON l.episode_id = s.episode_id
LEFT JOIN claims c ON c.episode_id = s.episode_id
GROUP BY s.episode_id
ORDER BY s.episode_id;
