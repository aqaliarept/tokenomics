-- Driver tables (rebuild-learned-stack, enrichments (b) and (d); the events-first rule): rows a driver writes beside an
-- episode's recorded tables, about decisions the domain never sees. Beside the pinned schema.sql (fingerprinted whole by
-- pre-registrations with data); the same key columns and Parquet layout, listed in the dataset's manifest.
-- label_decision: on every recorded state where a labeller labels, the driver's action and the labeller's (JSON lists:
--   a producer's 3 toggles and replenish quantities; an orderer's units per eligible producer per order), and who acted.
-- plan_investment: when a planner drives, each investment it considered per producer-cycle: the wanted fraction of one
--   unit its plan held and whether it placed the order.
CREATE TABLE label_decision (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, agent VARCHAR, role VARCHAR, driver_action VARCHAR, label_action VARCHAR, acted_by VARCHAR);
CREATE TABLE plan_investment (episode_id UBIGINT, cycle USMALLINT, seq UINTEGER, producer VARCHAR, kind VARCHAR, wanted DOUBLE, placed BOOLEAN);
