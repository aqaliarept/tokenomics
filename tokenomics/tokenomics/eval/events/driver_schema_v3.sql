-- Driver tables added in schema version 3 (rebuild ruling 75), beside `driver_schema.sql` (whose bytes a frozen
-- pre-registration hashes whole, rb_prereg_dagger_level_amend_v1: it is never edited; later tables go here).
-- accept_rule: on every accept turn a diagnostic accept rule played (EXP-0174's stock-net rule), the producer's bids,
--   the default's accepted bids, the bids the rule declined and their units.
CREATE TABLE accept_rule (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, bids INTEGER, default_accepted INTEGER, declined INTEGER, declined_units BIGINT);
