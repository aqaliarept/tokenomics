-- Driver tables added in schema version 5 (rebuild ruling 77, round C), beside the earlier schema files (a frozen
-- pre-registration may hash those; later tables go here).
-- accept_offplan: on every accept turn of a labelled cycle in a round driven with the labeller beside it, the
--   producer's bids, those the labeller's routing reached (`routed`: the labeller routed that order this cycle), those
--   beyond what it would send this producer (`off_plan`: the bid's quantity above the labeller's routed units to the
--   producer, `rb_teacher_offplan`'s test), the composite ones among those, and the bids of orders it did not route.
-- accept_head: on every accept turn a student's accept head played, the default-accepted composite bids and the
--   head's declines among them.
CREATE TABLE accept_offplan (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, bids INTEGER, routed INTEGER, off_plan INTEGER, off_plan_composite INTEGER, unrouted INTEGER);
CREATE TABLE accept_head (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, composites INTEGER, declined INTEGER);
