-- Driver tables (rebuild-learned-stack, enrichments (b) and (d); the events-first rule): rows a driver writes beside an
-- episode's recorded tables, about decisions the domain never sees. Beside the pinned schema.sql (fingerprinted whole by
-- pre-registrations with data); the same key columns and Parquet layout, listed in the dataset's manifest.
-- label_decision: on every recorded state where a labeller labels, the driver's action and the labeller's (JSON lists:
--   a producer's 3 toggles and replenish quantities; an orderer's units per eligible producer per order), and who acted.
-- plan_investment: when a planner drives, each investment it considered per producer-cycle: the wanted fraction of one
--   unit its plan held and whether it placed the order.
-- decision_intent (schema version 2, rebuild ruling 68): on every recorded decision a learned student made, its intent
--   before decode (JSON: a producer's wanted asks before the headroom fit, after the 64x cap, its level L-hat
--   per input, the probability per toggle, the toggles fired and the toggle decode's state), so what the policy wanted
--   is never inferred from what decode let through.
-- accept_rule (schema version 3, rebuild ruling 75): on every accept turn a diagnostic accept rule played (EXP-0174's
--   stock-net rule), the producer's bids, the default's accepted bids, the bids the rule declined and their units.
CREATE TABLE label_decision (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, agent VARCHAR, role VARCHAR, driver_action VARCHAR, label_action VARCHAR, acted_by VARCHAR);
CREATE TABLE plan_investment (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, kind VARCHAR, wanted DOUBLE, placed BOOLEAN);
CREATE TABLE decision_intent (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, agent VARCHAR, role VARCHAR, intent VARCHAR);
CREATE TABLE accept_rule (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, bids INTEGER, default_accepted INTEGER, declined INTEGER, declined_units BIGINT);
