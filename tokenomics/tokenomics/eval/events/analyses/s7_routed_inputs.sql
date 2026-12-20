-- rebuild-learned-stack 5.6 (ruling 88): every bid routed to a producer, its cycle and input units (JSON), read by
-- `train/rb_s7_run.py` to re-derive each training record's `peak14` (the largest routed need of an input over the 14
-- cycles before the decision) from the event record.
SELECT episode_id, producer, cycle, inputs FROM bid_routed ORDER BY episode_id, cycle, seq
