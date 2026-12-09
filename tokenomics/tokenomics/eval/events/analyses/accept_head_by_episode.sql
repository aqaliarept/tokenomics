-- A student's accept head in its plays (rebuild ruling 77, round C's reads): per episode, from the driver table
-- `accept_head` (one row per accept turn the head played), the default-accepted composite bids and the head's declines
-- among them. Needs the driver tables attached (`driver_tables.attach_views`).
SELECT a.episode_id, e.job_key, count(*) AS turns, sum(a.composites) AS composites, sum(a.declined) AS declined
FROM accept_head a JOIN episodes e USING (episode_id)
GROUP BY a.episode_id, e.job_key
ORDER BY e.job_key;
